from __future__ import annotations

import argparse
import random
import time

import pandas as pd
import torch
import torch.nn.functional as F

from common.utils import (append_jsonl, cuda_sync, env_info, load_json, load_yaml, repo_path, save_json, set_seed)
from task3_specdec.models import (add_lora, chat_ids, eos_ids, generate_batch, load_model, load_tokenizer, lora_state,
                                  train_pool)
from task3_specdec.pool import load_pool, pool_dir

#steps 3 and 4 -> one distillation run (method, seed) from the original 0.5b student, frozen fp16 backbones, lora
#(r 8, alpha 16, no dropout) on q / k / v / o in fp32, AdamW (lr 3e-4, wd 0.01), fp16 autocast + dynamic grad scaling
#(unscaled before clipping at 1.0). objective (both methods) -> mean over supervised response prefixes h of
#KL(p_teacher(. | h) || q_student(. | h)) over the full vocabulary, the teacher's soft distribution as the target.
#  prompts  -> each category (math / short) walks its own seeded permutation of the pool (same for both methods at a
#              seed) and starts over when exhausted; the next presentation comes from the category whose
#              teacher-scored tokens are furthest behind its quota (30,000 math, 10,000 short)
#  off      -> the presentation's response is that prompt's frozen teacher-pool response (reused when prompts repeat)
#  on       -> a fresh response sampled from the student at its current weights (no gradient through sampling)
#  tokens   -> a response that would pass its category quota is cut to the permitted prefix (recorded). every
#              optimizer update holds exactly 256 teacher-scored tokens (the last one the remaining 64): a response
#              that straddles a boundary is split, its later tokens scored with a fresh forward after the update.
#              each update's loss is its summed token kl divided by its own token count


def update_sizes(total, per):
    return [min(per, total - s) for s in range(0, total, per)]


def schedule_state(pool, seed):
    rng = random.Random(f'PA4-task3-schedule-{seed}')
    perm = {}
    for cat in ('math', 'short'):
        ids = [p['id'] for p in pool if p['category'] == cat]
        rng.shuffle(ids)
        perm[cat] = ids
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--method', choices=['off_policy', 'on_policy'], required=True)
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run_id = f'{args.method}_s{args.seed}'
    out = repo_path(cfg['results_dir']) / 'distill' / run_id
    if (out / 'summary.json').exists():
        print(f'[{run_id}] already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / 'presentations.jsonl').unlink(missing_ok=True)
    adapters = repo_path(cfg['outputs_dir']) / 'adapters'
    adapters.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    dev = torch.device('cuda')

    quota = dict(cfg['limit_quota'] or cfg['quota'])
    total = sum(quota.values())
    sizes = update_sizes(total, cfg['update_tokens'])
    pool = train_pool(cfg)
    by_id = {p['id']: p for p in pool}
    perm = schedule_state(pool, args.seed)
    teacher_pool = load_pool(cfg) if args.method == 'off_policy' else None

    tok = load_tokenizer(cfg)
    teacher = load_model(cfg, 'target')
    student = load_model(cfg, 'draft')
    eos = set(eos_ids(tok, teacher))
    n_student = sum(p.numel() for p in student.parameters())
    params = add_lora(student, cfg, args.seed) #same seed -> same lora initialisation for both methods
    n_adapter = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'], betas=tuple(cfg['adam_betas']))
    scaler = torch.amp.GradScaler('cuda')

    scored = {'math': 0, 'short': 0}
    count = {'math': 0, 'short': 0}
    t_cost = {'rollout_s': 0.0, 'teacher_scoring_s': 0.0, 'student_fwd_bwd_s': 0.0, 'optimizer_s': 0.0}
    upd, in_upd, upd_loss, upd_rows = 0, 0, 0.0, []
    upd_cat = {'math': 0, 'short': 0}
    torch.cuda.reset_peak_memory_stats()
    cuda_sync()
    t_start = time.perf_counter()
    k, n_trunc = 0, 0 #presentation index, responses cut at a quota
    while any(scored[c] < quota[c] for c in quota):
        cat = min((c for c in quota if scored[c] < quota[c]), key=lambda c: (scored[c] / quota[c], c != 'math'))
        pid = perm[cat][count[cat] % len(perm[cat])]
        count[cat] += 1
        prompt = chat_ids(tok, by_id[pid]['text'])
        Lp = len(prompt)
        #---- the response ----
        if teacher_pool is not None:
            rec = teacher_pool[pid]
            resp, why, rseed = rec['response_ids'], rec['termination'], rec['rollout_seed']
        else:
            rseed = args.seed * 1_000_003 + k
            student.eval()
            cuda_sync()
            t = time.perf_counter()
            resp, why = generate_batch(student, tok, [prompt], cfg['caps'][cat], rseed, eos)[0]
            cuda_sync()
            t_cost['rollout_s'] += time.perf_counter() - t
        n = len(resp)
        n_score = min(n, quota[cat] - scored[cat])
        #---- teacher distribution at every scored prefix (prompt + resp[:t], t = 0 .. n_score - 1) ----
        cuda_sync()
        t = time.perf_counter()
        with torch.no_grad():
            logits = teacher(input_ids=torch.tensor([prompt + resp[:n_score - 1]], device=dev), logits_to_keep=n_score).logits[0]
            logp_t = torch.log_softmax(logits.float(), dim=-1) #[n_score, V]
        cuda_sync()
        t_cost['teacher_scoring_s'] += time.perf_counter() - t
        #---- student updates over exactly-sized token buckets ----
        pos, segs = 0, []
        student.train()
        while pos < n_score:
            seg = min(sizes[upd] - in_upd, n_score - pos)
            cuda_sync()
            t = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.float16):
                s_logits = student(input_ids=torch.tensor([prompt + resp[:pos + seg - 1]], device=dev), logits_to_keep=seg).logits[0]
            logq = torch.log_softmax(s_logits.float(), dim=-1)
            lt = logp_t[pos:pos + seg]
            kl_sum = (lt.exp() * (lt - logq)).sum() #sum over the segment's prefixes of KL(p_T || q)
            scaler.scale(kl_sum / sizes[upd]).backward()
            cuda_sync()
            t_cost['student_fwd_bwd_s'] += time.perf_counter() - t
            upd_loss += float(kl_sum)
            in_upd += seg
            upd_cat[cat] += seg
            segs.append([upd, pos, seg])
            pos += seg
            if in_upd == sizes[upd]:
                t = time.perf_counter()
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg['clip']))
                scale_before = scaler.get_scale()
                scaler.step(opt) #skipped by the scaler when the unscaled gradients are not finite
                scaler.update()
                skipped = scaler.get_scale() < scale_before
                opt.zero_grad(set_to_none=True)
                cuda_sync()
                t_cost['optimizer_s'] += time.perf_counter() - t
                upd_rows.append({'update': upd + 1, 'tokens': in_upd, 'math_tokens': upd_cat['math'], 'short_tokens': upd_cat['short'],
                                 'kl_per_token': upd_loss / in_upd, 'grad_norm_unscaled': gnorm, 'loss_scale': scale_before,
                                 'skipped': bool(skipped or not torch.isfinite(torch.tensor(gnorm))), 'lr': cfg['lr'],
                                 'elapsed_s': time.perf_counter() - t_start})
                upd, in_upd, upd_loss, upd_cat = upd + 1, 0, 0.0, {'math': 0, 'short': 0}
        scored[cat] += n_score
        n_trunc += int(n_score < n)
        append_jsonl(out / 'presentations.jsonl', {
            'k': k, 'source_id': pid, 'category': cat, 'rollout_seed': rseed, 'response_ids': resp, 'termination': why,
            'n_response_tokens': n, 'n_teacher_scored': n_score, 'truncated_by_quota': n_score < n, 'segments': segs,
            'producer': 'teacher pool' if teacher_pool is not None else f'student {run_id} before update {upd + 1}'})
        k += 1
        if k % 50 == 0:
            print(f'[{run_id}] {k} presentations, scored {scored}, updates {upd}', flush=True)
    cuda_sync()
    wall = time.perf_counter() - t_start
    assert upd == len(sizes) and scored == quota
    torch.save(lora_state(student), adapters / f'{run_id}.pt')
    pd.DataFrame(upd_rows).to_csv(out / 'updates.csv', index=False)
    pool_cost = None
    if teacher_pool is not None:
        shards = [load_json(p) for p in sorted(pool_dir(cfg).glob('shard*_done.json'))]
        pool_cost = {'generation_s_sum_over_shards': sum(s['generation_s'] for s in shards), 'responses': sum(s['responses'] for s in shards),
                     'tokens': sum(s['tokens'] for s in shards)}
    save_json(out / 'summary.json', {
        'method': args.method, 'seed': args.seed, 'quota': quota, 'scored': scored, 'presentations': k,
        'updates': upd, 'update_sizes_first_last': [sizes[0], sizes[-1]], 'skipped_updates': sum(r['skipped'] for r in upd_rows),
        'truncated_presentations': n_trunc, 'student_params': n_student, 'adapter_params': n_adapter,
        'times_s': {**t_cost, 'wall': wall}, 'teacher_pool_cost': pool_cost,
        'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20, 'final_kl_per_token': upd_rows[-1]['kl_per_token'],
        'env': env_info()})
    print(f'[{run_id}] done: {k} presentations, {upd} updates, {wall:.0f} s', flush=True)


if __name__ == '__main__':
    main()
