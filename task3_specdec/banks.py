from __future__ import annotations

import argparse
import gzip
import json
import random
import time

import torch

from common.utils import cuda_sync, env_info, load_yaml, repo_path, save_json
from task3_specdec.merge import merged_draft
from task3_specdec.models import (PURE_SAMPLING, STAFF_SAMPLING, chat_ids, eos_ids, generate_batch, load_model,
                                  load_tokenizer, test_set)
from task3_specdec.sampler import HFStepper, speculative

#prefix banks on the 120 held-out prompts, all in the staff bank format (prompt_id, domain, bank, position, prompt,
#response_prefix_token_ids, source_length, source_generation_seed) and with the staff's position rule -> for each
#prompt and bank, random.Random(f'PA4-banks-v1:6304:{prompt_id}:{bank}') picks 8 positions in 1-16, 8 in 17-32,
#16 in 33-64 and 16 in 65-192 among those the response reaches; a record at position t holds the response's first
#t - 1 tokens. responses: 192-token cap, temperature 1, top-p 1, stop at eos.
#  reference            -> the staff script's teacher / original_draft banks, rebuilt here because the supplied
#                          datasets/scripts/setup_data.py --prefix-banks passes generator= to generate(), which
#                          transformers 4.57.1 rejects. same prompts, cap and position rule; two sampling variants:
#                          'staff' (temperature 1, top-p 1, top-k 0 as the script sets them, the checkpoints'
#                          repetition_penalty 1.1 left on) -> banks teacher, original_draft; 'pure' (every default off,
#                          plain temperature-1 softmax) -> banks teacher_pure, original_draft_pure
#  spec                 -> exact_spec_original_gamma4: our exact sampler, target + original draft, gamma 4, batch 1
#  student <run>        -> each trained student's own rollouts (merged checkpoint, producing run recorded)


def bank_dir(cfg):
    return repo_path(cfg['results_dir']) / 'banks'


def positions(pid, bank, length, bins):
    rng = random.Random(f'PA4-banks-v1:6304:{pid}:{bank}')
    out = []
    for lo, hi, n in bins:
        cand = list(range(lo, min(hi, length) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


def write_bank(cfg, bank, prompts, seqs, extra=None):
    #seqs: prompt id -> (response ids, seed)
    rows = []
    for p in prompts:
        seq, seed = seqs[p['id']]
        for pos in positions(p['id'], bank, len(seq), cfg['bank_bins']):
            rows.append({'prompt_id': p['id'], 'domain': p['domain'], 'bank': bank, 'position': pos, 'prompt': p['text'],
                         'response_prefix_token_ids': seq[:pos - 1], 'source_length': len(seq),
                         'source_generation_seed': seed, **(extra or {})})
    path = bank_dir(cfg) / f'{bank}.jsonl.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return len(rows)


def spec_bank(cfg, tok, prompts):
    target, draft = load_model(cfg, 'target'), load_model(cfg, 'draft')
    eos = set(eos_ids(tok, target))
    seqs, stats = {}, []
    t0 = time.perf_counter()
    for j, p in enumerate(prompts):
        seed = 6304 + 10007 * j + 7
        gen = torch.Generator(device='cuda').manual_seed(seed)
        new, st = speculative(HFStepper(target), HFStepper(draft), chat_ids(tok, p['text']), 4, cfg['bank_cap'], eos, gen)
        seqs[p['id']] = (new, seed)
        stats.append({'id': p['id'], 'n_new': st['n_new'], 'eos': st['eos'], 'accepted': st['accepted'], 'examined': st['examined']})
    n = write_bank(cfg, 'exact_spec_original_gamma4', prompts, seqs, {'producer': 'exact speculative, target + original draft, gamma 4'})
    return {'records': n, 'seconds': time.perf_counter() - t0, 'per_prompt': stats}


def batch_bank(cfg, tok, prompts, model, bank, seed_base, producer, sampling=None):
    eos = set(eos_ids(tok, model))
    seqs = {}
    t0 = time.perf_counter()
    for b in range(0, len(prompts), cfg['bank_batch']):
        batch = prompts[b:b + cfg['bank_batch']]
        seed = seed_base + b
        res = generate_batch(model, tok, [chat_ids(tok, p['text']) for p in batch], cfg['bank_cap'], seed, eos, sampling=sampling)
        for p, (ids, _) in zip(batch, res):
            seqs[p['id']] = (ids, seed)
    n = write_bank(cfg, bank, prompts, seqs, {'producer': producer})
    return {'records': n, 'seconds': time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--kind', choices=['reference', 'spec', 'students'], required=True)
    ap.add_argument('--runs', nargs='*', default=[])
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    tok = load_tokenizer(cfg)
    prompts = test_set(cfg)
    prompts = prompts[:cfg['limit_test']] if cfg['limit_test'] else prompts
    meta = {}
    if args.kind == 'reference':
        for which, tag in (('target', 'teacher'), ('draft', 'original_draft')):
            model = load_model(cfg, which)
            for variant in cfg['bank_variants']:
                bank = tag if variant == 'staff' else f'{tag}_pure'
                if (bank_dir(cfg) / f'{bank}.jsonl.gz').exists():
                    continue
                seed_base = 6304 * 1000 + (0 if which == 'target' else 123) + (0 if variant == 'staff' else 500)
                meta[bank] = batch_bank(cfg, tok, prompts, model, bank, seed_base,
                                        f'{which}, {variant} sampling settings', STAFF_SAMPLING if variant == 'staff' else PURE_SAMPLING)
            del model
            torch.cuda.empty_cache()
    elif args.kind == 'spec':
        if not (bank_dir(cfg) / 'exact_spec_original_gamma4.jsonl.gz').exists():
            meta['exact_spec_original_gamma4'] = spec_bank(cfg, tok, prompts)
    else:
        for run_id in args.runs:
            bank = f'student_{run_id}'
            if (bank_dir(cfg) / f'{bank}.jsonl.gz').exists():
                continue
            model = merged_draft(cfg, run_id)
            seed_base = 6304 * 1000 + 17 * (1 + ['off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305'].index(run_id))
            meta[bank] = batch_bank(cfg, tok, prompts, model, bank, seed_base, f'merged student {run_id} (final checkpoint)')
            del model
            torch.cuda.empty_cache()
    if meta:
        save_json(bank_dir(cfg) / f'meta_{args.kind}.json', {**meta, 'env': env_info()})
    print(f'[banks] {args.kind} done')


if __name__ == '__main__':
    main()
