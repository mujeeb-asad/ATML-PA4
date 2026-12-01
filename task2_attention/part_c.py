from __future__ import annotations

import argparse
import math
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from common.utils import (append_jsonl, cuda_sync, env_info, load_yaml, read_jsonl, read_jsonl_gz, repo_path, save_json,
                          set_seed, source_revisions)
from task2_attention.kvcache import (GROUP, Policy, bytes_fp16, bytes_hybrid, bytes_quant, channels, clone_cache,
                                     clone_prefix, eviction_keep, hybrid_keep, mask_bytes, quantize_block, select_positions)

#part c (c1 to c5 quality side) -> qwen2.5-1.5b-instruct in fp16 with sdpa, greedy decoding, the 180 staff prompts.
#per prompt, one shared flow for every cache policy:
#  1. the chat-templated prompt is split at 'QUESTION_BEGIN' into the pre-question context (L_ctx tokens) and the
#     question suffix (the question plus the template tail that opens the assistant turn)
#  2. one fp16 prefill of the whole prompt. hooks keep the suffix's query projections, which (rotated to their
#     positions) score the context keys in fp32 -> the question-aware importance (sum over layers, heads, suffix queries)
#  3. per policy: copy the first L_ctx cached positions, compress them (this is where the int4 budget is measured),
#     feed the suffix on top (logical rotary positions continue at L_ctx, the physical cache just grows), then
#     (a) the next-token distribution -> post-prefill kl from the fp16 reference, (b) teacher-forced gold code ->
#     reference-answer nll and per-position kl, (c) free-running greedy generation -> exact match
#retention is one global position set shared by every layer and head (stored as one bitmask), so "evidence retained"
#is well defined per prompt. the fp16 reference also runs the c1 checks against an ordinary full forward / generate

DEV = 'cuda' if torch.cuda.is_available() else 'cpu' #cpu only for local mechanics tests
METHODS = ['fp16', 'evict_sink_recent', 'evict_question', 'int4_token', 'int4_channel', 'hybrid']
CODE_RE = re.compile(r'(?<!\d)\d{5}(?!\d)')


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_mb():
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None


def clear():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load(cfg):
    rev = source_revisions()[cfg['kv_revision_key']]
    tok = AutoTokenizer.from_pretrained(cfg['kv_model'], revision=rev)
    model = AutoModelForCausalLM.from_pretrained(cfg['kv_model'], revision=rev, torch_dtype=torch.float16,
                                                 attn_implementation='sdpa').to(DEV).eval()
    return tok, model, rev


def build(tok, case):
    #templated prompt, its ids, the context / suffix split and the evidence token positions (evaluation only)
    text = tok.apply_chat_template([{'role': 'user', 'content': case['user_text']}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    base = text.index(case['user_text'])
    q_char = base + case['user_text'].index('QUESTION_BEGIN')
    L_ctx = next(i for i, (s, e) in enumerate(offs) if e > q_char) #first token reaching into the question goes to the suffix
    ev_s, ev_e = base + case['evidence_char_start'], base + case['evidence_char_end']
    evidence = [i for i, (s, e) in enumerate(offs[:L_ctx]) if s < ev_e and e > ev_s]
    gold = tok(case['code'], add_special_tokens=False)['input_ids']
    return {'ids': ids, 'L_ctx': L_ctx, 'L_total': len(ids), 'evidence': evidence, 'gold': gold, 'text': text}


@torch.no_grad()
def prefill_with_queries(model, ids, L_ctx):
    #fp16 prefill of the full prompt; returns the cache and, per layer, the suffix positions' query projections
    store, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(
            lambda m, inp, out, i=i: store.__setitem__(i, out[:, L_ctx:].detach())))
    try:
        out = model(input_ids=torch.tensor([ids], device=DEV), use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return out.past_key_values, store, out.logits[0, -1].float()


@torch.no_grad()
def question_scores(model, cache, qstore, L_ctx, L_total):
    #masked fp32 attention of the suffix queries over the cached (already rotated) keys -> importance of each context
    #position = attention probability summed over layers, query heads and suffix queries
    c = model.config
    H, Hkv, hd = c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads
    S = L_total - L_ctx
    pos = torch.arange(L_ctx, L_total, device=DEV)[None]
    cos, sin = model.model.rotary_emb(qstore[0], pos)
    score = torch.zeros(L_ctx, device=DEV)
    allowed = torch.arange(L_total, device=DEV)[None, :] <= pos[0][:, None] #suffix query s sees keys <= L_ctx + s
    for i, layer in enumerate(cache.layers):
        q = qstore[i].view(1, S, H, hd).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = repeat_kv(layer.keys[:, :, :L_total], H // Hkv)
        s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(hd)
        p = torch.softmax(s.masked_fill(~allowed, float('-inf')), dim=-1)
        score += p[0, :, :, :L_ctx].sum(dim=(0, 1))
    return score


def keep_set(L, n_keep, cfg, score=None):
    #always the sink tokens and the most recent tokens of the context, then fill: question-aware -> highest score,
    #otherwise -> most recent remaining
    sinks = set(range(min(cfg['kv_sinks'], L)))
    recent = set(range(max(0, L - cfg['kv_recent']), L))
    base = sinks | recent
    rest = [j for j in range(L) if j not in base]
    extra = max(0, n_keep - len(base))
    if score is None:
        chosen = rest[len(rest) - extra:] if extra else []
    else:
        order = sorted(rest, key=lambda j: (-float(score[j]), j))
        chosen = order[:extra]
    return sorted(base | set(chosen))


@torch.no_grad()
def compress(method, cache, L, C, cfg, score):
    #turn the copied fp16 context cache into this method's stored form. returns the policy object and diagnostics
    info, budget = {}, bytes_quant(L, 4, C) #case-specific budget = the int4 channel-wise reference size (formula;
    #the int4_channel policy also measures it from its packed buffers)
    if method == 'fp16':
        pol = Policy('fp16', C)
    elif method.startswith('evict'):
        n_keep = eviction_keep(L, C, budget)
        keep = keep_set(L, n_keep, cfg, score if method == 'evict_question' else None)
        select_positions(cache, keep)
        pol = Policy('evict', C)
        pol.ctx_physical, pol.ctx_bytes_fixed = len(keep), bytes_fp16(len(keep), C) + mask_bytes(L)
        info.update({'n_fp16_positions': len(keep), 'kept': keep})
    elif method.startswith('int4'):
        pol = Policy('int', C, 4, method.split('_')[1])
        orig = [(l.keys[:, :, :L].clone(), l.values[:, :, :L].clone()) for l in cache.layers]
        pol.absorb(cache) #every complete 64-token block of the context, the trailing L mod 64 stay fp16
        #bytes measured from the packed buffers must equal the manual's M_4(L) (both layouts store the same amount)
        assert pol.stored_bytes(cache) == budget, (pol.stored_bytes(cache), budget)
        info['recon'] = recon_errors(cache, orig, L)
    else: #hybrid
        m = hybrid_keep(L, C, budget, cfg['kv_hybrid_bits'], min(L, cfg['kv_sinks'] + cfg['kv_recent']))
        keep = keep_set(L, m, cfg, score)
        low = [j for j in range(L) if j not in set(keep)]
        n_q = (len(low) // GROUP) * GROUP #complete low-precision groups; the last len(low) mod 64 low positions stay fp16
        orig = [(l.keys[:, :, :L].clone(), l.values[:, :, :L].clone()) for l in cache.layers]
        measured = 0
        if n_q:
            idx = torch.tensor(low[:n_q], device=DEV)
            for layer in cache.layers:
                k, v, nb, _ = quantize_block(layer.keys.index_select(2, idx), layer.values.index_select(2, idx),
                                             cfg['kv_hybrid_bits'], 'channel')
                layer.keys[:, :, idx], layer.values[:, :, idx] = k, v
                measured += nb
        pol = Policy('hybrid', C)
        pol.ctx_physical = L
        pol.ctx_bytes_fixed = measured + bytes_fp16(L - n_q, C) + mask_bytes(L)
        assert pol.ctx_bytes_fixed == bytes_hybrid(m, L, C, cfg['kv_hybrid_bits'])
        info.update({'n_fp16_positions': len(keep) + (len(low) - n_q), 'n_selected_fp16': len(keep),
                     'n_low_precision': n_q, 'n_low_remainder_fp16': len(low) - n_q, 'kept': keep,
                     'recon': recon_errors(cache, orig, L)})
    pol.ctx_len = L
    info['budget_bytes'] = budget
    info['ctx_bytes'] = pol.stored_bytes(cache)
    info['ctx_fraction_of_fp16'] = info['ctx_bytes'] / bytes_fp16(L, C)
    info['within_budget'] = info['ctx_bytes'] <= budget
    return pol, info


def recon_errors(cache, orig, L):
    #relative frobenius error of the stored keys and values over the whole context, all layers
    ek = sum(float((l.keys[:, :, :L].float() - k.float()).pow(2).sum()) for l, (k, _) in zip(cache.layers, orig))
    rk = sum(float(k.float().pow(2).sum()) for k, _ in orig)
    ev = sum(float((l.values[:, :, :L].float() - v.float()).pow(2).sum()) for l, (_, v) in zip(cache.layers, orig))
    rv = sum(float(v.float().pow(2).sum()) for _, v in orig)
    return {'k_rel_fro': math.sqrt(ek / rk), 'v_rel_fro': math.sqrt(ev / rv)}


@torch.no_grad()
def step(model, cache, pol, ids, pos0):
    #feed tokens at logical positions pos0 .. on top of the cache, then apply the policy's residual rule
    n = len(ids)
    out = model(input_ids=torch.tensor([ids], device=DEV), past_key_values=cache, use_cache=True,
                position_ids=torch.arange(pos0, pos0 + n, device=DEV)[None])
    pol.absorb(cache)
    return out.logits[0].float()


def kl(p_logits, q_logits):
    #kl(p || q) between the softmax distributions of two logit vectors (fp16 reference first)
    lp, lq = F.log_softmax(p_logits, -1), F.log_softmax(q_logits, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


@torch.no_grad()
def run_method(model, tok, method, cache_full, prompt, C, cfg, score, ref, eos):
    L, Lt = prompt['L_ctx'], prompt['L_total']
    reset_peak()
    cuda_sync()
    t = time.perf_counter()
    cache = clone_prefix(cache_full, L)
    pol, info = compress(method, cache, L, C, cfg, score)
    cuda_sync()
    rec = {'method': method, 'compress_s': time.perf_counter() - t}
    t = time.perf_counter()
    logits_suffix = step(model, cache, pol, prompt['ids'][L:], L) #the suffix on the compressed context
    cuda_sync()
    rec['suffix_prefill_s'] = time.perf_counter() - t
    post = logits_suffix[-1]
    #teacher forcing on a copy -> nll of the gold code tokens and the distributions along them
    tf_cache, tf_pol = clone_cache(cache), _copy_policy(pol)
    tf_logits = step(model, tf_cache, tf_pol, prompt['gold'], Lt) if len(prompt['gold']) > 1 else post[None]
    tf_dist = torch.cat([post[None], tf_logits[:-1]]) if len(prompt['gold']) > 1 else post[None] #predicts gold[0 ..]
    gold = torch.tensor(prompt['gold'], device=DEV)
    nll = -F.log_softmax(tf_dist, -1).gather(-1, gold[:, None]).squeeze(-1)
    del tf_cache
    #free-running greedy generation
    t = time.perf_counter()
    gen, nxt, pos = [], int(post.argmax()), Lt
    for _ in range(cfg['kv_max_new_tokens']):
        gen.append(nxt)
        if nxt in eos:
            break
        nxt = int(step(model, cache, pol, [nxt], pos)[-1].argmax())
        pos += 1
    cuda_sync()
    rec['decode_s'] = time.perf_counter() - t
    text = tok.decode(gen, skip_special_tokens=True)
    found = CODE_RE.search(text)
    rec.update({'generated_ids': gen, 'output': text, 'extracted': found.group(0) if found else None,
                'n_generated': len(gen), 'all_logits_finite': bool(torch.isfinite(logits_suffix).all() and torch.isfinite(tf_dist).all()),
                'gold_nll_sum': float(nll.sum()), 'gold_nll_mean': float(nll.mean()), 'gold_nll_first': float(nll[0]),
                'end_bytes': pol.stored_bytes(cache), 'peak_allocated_mb': peak_mb()})
    rec['decode_component_bytes'] = rec['end_bytes'] - info['ctx_bytes']
    rec['total_live_bytes'] = rec['end_bytes']
    if ref is not None: #divergence from the fp16 reference on the same prompt
        rec['kl_post_prefill'] = kl(ref['post'], post)
        rec['kl_teacher_forced_mean'] = kl(ref['tf_dist'], tf_dist)
    kept = info.pop('kept', None)
    if kept is not None:
        ks = set(kept)
        rec['evidence_retained'] = sum(j in ks for j in prompt['evidence']) / max(1, len(prompt['evidence']))
    for k, v in info.items():
        if k == 'recon':
            rec.update({f'recon_{a}': b for a, b in v.items()})
        else:
            rec[k] = v
    return rec, {'post': post, 'tf_dist': tf_dist, 'gen': gen}, kept


def _copy_policy(pol):
    new = Policy(pol.kind, pol.C, pol.bits, pol.layout)
    new.__dict__.update(pol.__dict__)
    return new


@torch.no_grad()
def c1_checks(model, prompt, ref_out, eos, cfg):
    #full forward of prompt + gold vs the split path (context prefill -> suffix -> teacher forcing), and ordinary
    #generate() vs our greedy loop on the untouched cache
    ids = prompt['ids'] + prompt['gold']
    n = len(prompt['gold'])
    full = model(input_ids=torch.tensor([ids], device=DEV), logits_to_keep=n + 1).logits[0, :n].float()
    split = ref_out['tf_dist']
    g = model.generate(torch.tensor([prompt['ids']], device=DEV), max_new_tokens=cfg['kv_max_new_tokens'],
                       do_sample=False, eos_token_id=list(eos), pad_token_id=list(eos)[0])[0, prompt['L_total']:].tolist()
    ours = ref_out['gen']
    return {'c1_full_vs_split_max_abs_logit': float((full - split).abs().max()), 'c1_full_vs_split_kl': kl(full, split),
            'c1_generate_identical': g == ours[:len(g)] and len(g) == len(ours), 'c1_generate_ids': g,
            'c1_full_logits_finite': bool(torch.isfinite(full).all())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'kv'
    out.mkdir(parents=True, exist_ok=True)
    per_prompt = out / 'per_prompt.jsonl'
    done = {(r['id'], r['method']) for r in read_jsonl(per_prompt)} if per_prompt.exists() else set()
    set_seed(cfg['seed'])
    tok, model, rev = load(cfg)
    C = channels(model.config)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id]) | {tok.eos_token_id}
    cases = read_jsonl_gz(repo_path(cfg['kv_cases']))
    limit = args.limit or cfg.get('kv_limit')
    cases = cases[:limit] if limit else cases
    mask_ids = set(cfg['kv_mask_save_ids'] or [])
    for ci, case in enumerate(cases):
        if all((case['id'], m) in done for m in METHODS):
            continue
        prompt = build(tok, case)
        reset_peak()
        cuda_sync()
        t = time.perf_counter()
        cache_full, qstore, _ = prefill_with_queries(model, prompt['ids'], prompt['L_ctx'])
        cuda_sync()
        prefill_s, prefill_peak = time.perf_counter() - t, peak_mb()
        t = time.perf_counter()
        score = question_scores(model, cache_full, qstore, prompt['L_ctx'], prompt['L_total'])
        cuda_sync()
        scoring_s = time.perf_counter() - t
        del qstore
        meta = {'id': case['id'], 'target_tokens': case['target_tokens'], 'position': case['position'],
                'distractors': case['distractors'], 'code': case['code'], 'L_ctx': prompt['L_ctx'],
                'L_suffix': prompt['L_total'] - prompt['L_ctx'], 'L_total': prompt['L_total'],
                'n_evidence_tokens': len(prompt['evidence']), 'context_prefill_s': prefill_s,
                'context_prefill_peak_mb': prefill_peak, 'question_scoring_s': scoring_s}
        ref = None
        for method in METHODS:
            rec, outs, kept = run_method(model, tok, method, cache_full, prompt, C, cfg, score, ref, eos)
            if method == 'fp16':
                ref = outs
                rec.update(c1_checks(model, prompt, outs, eos, cfg))
            rec['correct'] = rec['extracted'] == case['code']
            append_jsonl(per_prompt, {**meta, **rec})
            if case['id'] in mask_ids and kept is not None:
                #aligned selection record -> kept positions, evidence positions, and the generation
                append_jsonl(out / 'selection_masks.jsonl', {'id': case['id'], 'method': method, 'L_ctx': prompt['L_ctx'],
                                                             'kept': kept, 'evidence': prompt['evidence'], 'output': rec['output']})
        del cache_full
        clear()
        print(f'[part_c] {ci + 1}/{len(cases)} {case["id"]} L_ctx={prompt["L_ctx"]}', flush=True)
    save_json(out / 'run_meta.json', {'model': cfg['kv_model'], 'revision': rev, 'channels_2nl_hkv_dh': C,
                                      'methods': METHODS, 'env': env_info(), 'eos_ids': sorted(eos)})
    print('[part_c] done')


if __name__ == '__main__':
    main()
