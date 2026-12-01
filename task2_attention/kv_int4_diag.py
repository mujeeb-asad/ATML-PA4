from __future__ import annotations

import argparse
import math
from collections import defaultdict

import pandas as pd
import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from common.utils import env_info, load_yaml, read_jsonl_gz, repo_path, save_json, set_seed
from task2_attention.kvcache import GROUP, Policy, channels, clone_prefix, quant_groups, quantize_block
from task2_attention.part_c import (CODE_RE, DEV, build, kl, load, prefill_with_queries, run_method, step)

#post-hoc diagnostic of the int4 token-wise collapse in part c (0 / 180 exact match). not a reported condition and
#not part of any budget comparison; written after the part c results were seen, to tell an implementation error apart
#from a property of the method. on a fixed subset (the first n cases of every cell, in file order):
#  1. reproduction    int4_token and int4_channel through the unchanged part c path (run_method)
#  2. controls        the same context, only one tensor or one setting changed at a time ->
#                       k token-wise int4 with v fp16 / v token-wise int4 with k fp16 (which tensor breaks it)
#                       k token-wise int8 (a grouping or packing bug would still break at 8 bits)
#                       k token-wise int4 in groups of 16 or 32 features (smaller groups -> fewer outliers per group)
#                       k channel-wise int4 with v fp16 (the kivi key layout alone)
#                       k token-wise int4 after removing each channel's mean over the context (offset account)
#                       k token-wise int4 with each head's 4 largest channels kept in fp16 (outlier account)
#  3. key statistics  per layer and kv head: largest channel magnitude over the median channel magnitude; relative
#                     error of the ordinary channels (all but the 4 largest of each head) under each key layout;
#                     distinct int4 codes used per token-wise group
#  4. attention       the suffix queries' attention over the context with reconstructed keys vs fp16 keys ->
#                     total variation per (layer, head, query) and the attention mass on the evidence tokens
#writes results/task2_attention/kv/int4_diagnostic/


def quant_keys(x, bits, along, g):
    #x [B, H, n, D] fp16, n a multiple of 64 -> reconstruction. along 'token' -> groups of 64 tokens per channel
    #(the channel layout); 'feature' -> groups of g consecutive features per token (the token layout when g = 64)
    B, H, n, D = x.shape
    if along == 'token':
        gv = x.reshape(B, H, n // GROUP, GROUP, D).transpose(-1, -2)
        rec = quant_groups(gv, bits)[3]
        return rec.transpose(-1, -2).reshape(B, H, n, D)
    if along == 'feature_centered':
        #per-(head, channel) mean over the n context tokens removed before token-wise quantization and added back
        #(one fp16 vector per head and layer) -> tests whether the near-constant per-channel offset is what breaks it
        mu = x.float().mean(2, keepdim=True)
        rec = quant_groups((x.float() - mu).reshape(B, H, n, D // g, g), bits)[3].reshape(B, H, n, D)
        return (rec + mu).to(x.dtype)
    if along == 'feature_keep4':
        #the 4 largest-magnitude channels of each head kept in fp16; inside the token-wise groups they are replaced by
        #the token's mean over the other channels, so they no longer set the group range -> tests the outlier account
        top = x.float().abs().amax(2).topk(4, dim=-1).indices #[B, H, 4]
        m = torch.zeros(B, H, 1, D, dtype=torch.bool, device=x.device)
        m.scatter_(-1, top[:, :, None, :], True)
        fill = x.float().masked_fill(m, 0).sum(-1, keepdim=True) / (D - 4)
        xr = torch.where(m, fill, x.float())
        rec = quant_groups(xr.reshape(B, H, n, D // g, g), bits)[3].reshape(B, H, n, D)
        return torch.where(m, x.float(), rec).to(x.dtype)
    rec = quant_groups(x.reshape(B, H, n, D // g, g), bits)[3]
    return rec.reshape(B, H, n, D)


def apply_variant(cache, L, kspec, vspec):
    #quantize the complete 64-token blocks of the context in every layer; None leaves that tensor in fp16
    n = (L // GROUP) * GROUP
    for layer in cache.layers:
        if kspec:
            layer.keys[:, :, :n] = quant_keys(layer.keys[:, :, :n], *kspec)
        if vspec:
            layer.values[:, :, :n] = quant_keys(layer.values[:, :, :n], *vspec)


VARIANTS = {
    'k_token_int4__v_fp16': (('4', 'feature', 64), None),
    'k_fp16__v_token_int4': (None, ('4', 'feature', 64)),
    'k_token_int8__v_token_int4': (('8', 'feature', 64), ('4', 'feature', 64)),
    'k_token_int4_g32__v_token_int4': (('4', 'feature', 32), ('4', 'feature', 64)),
    'k_token_int4_g16__v_token_int4': (('4', 'feature', 16), ('4', 'feature', 64)),
    'k_channel_int4__v_fp16': (('4', 'token', 64), None),
    'k_token_int4_centered__v_token_int4': (('4', 'feature_centered', 64), ('4', 'feature', 64)),
    'k_token_int4_keep4fp16__v_token_int4': (('4', 'feature_keep4', 64), ('4', 'feature', 64)),
}


def spec(s):
    return None if s is None else (int(s[0]), s[1], s[2])


@torch.no_grad()
def greedy(model, tok, cache, prompt, eos, max_new):
    #suffix on the edited cache, then greedy decoding; new tokens stay fp16 (dummy fp16 policy)
    pol = Policy('fp16', 0)
    L, Lt = prompt['L_ctx'], prompt['L_total']
    post = step(model, cache, pol, prompt['ids'][L:], L)[-1]
    gen, nxt, pos = [], int(post.argmax()), Lt
    for _ in range(max_new):
        gen.append(nxt)
        if nxt in eos:
            break
        nxt = int(step(model, cache, pol, [nxt], pos)[-1].argmax())
        pos += 1
    text = tok.decode(gen, skip_special_tokens=True)
    found = CODE_RE.search(text)
    return post, text, found.group(0) if found else None


@torch.no_grad()
def attention_fidelity(model, ref_cache, cache, qstore, prompt):
    #suffix-query attention over the context (fp32, masked as in question_scores) with fp16 vs edited keys
    c = model.config
    H, Hkv, hd = c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads
    L, Lt = prompt['L_ctx'], prompt['L_total']
    S = Lt - L
    pos = torch.arange(L, Lt, device=DEV)[None]
    cos, sin = model.model.rotary_emb(qstore[0], pos)
    ev = torch.tensor(prompt['evidence'], device=DEV, dtype=torch.long)
    tv, mass_ref, mass_new, lerr = [], [], [], []
    for i, (lr, ln) in enumerate(zip(ref_cache.layers, cache.layers)):
        q = qstore[i].view(1, S, H, hd).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        ps, ss = [], []
        for keys in (lr.keys[:, :, :L], ln.keys[:, :, :L]): #context keys only -> attention restricted to the context
            k = repeat_kv(keys, H // Hkv)
            ss.append((q.float() @ k.float().transpose(-2, -1)) / math.sqrt(hd))
            ps.append(torch.softmax(ss[-1], dim=-1))
        #score error against the spread of the scores over keys (what the softmax responds to), per (head, query)
        lerr.append(float(((ss[1] - ss[0]).std(-1) / ss[0].std(-1)).mean()))
        tv.append(float(0.5 * (ps[0] - ps[1]).abs().sum(-1).mean()))
        mass_ref.append(float(ps[0][..., ev].sum(-1).mean()))
        mass_new.append(float(ps[1][..., ev].sum(-1).mean()))
    return {'attn_tv_mean': sum(tv) / len(tv), 'attn_tv_max_layer': max(tv),
            'evidence_mass_fp16': sum(mass_ref) / len(mass_ref), 'evidence_mass_edited': sum(mass_new) / len(mass_new),
            'score_err_over_spread': sum(lerr) / len(lerr)}


@torch.no_grad()
def key_stats(cache, L, top=4):
    #per layer / kv head over the quantized context tokens -> outlier ratio and ordinary-channel errors per layout
    n = (L // GROUP) * GROUP
    rows = []
    for li, layer in enumerate(cache.layers):
        K = layer.keys[:, :, :n]
        rec_tok = quant_keys(K, 4, 'feature', 64).float()
        rec_ch = quant_keys(K, 4, 'token', 64).float()
        Kf = K.float()
        codes = quant_groups(K.reshape(*K.shape[:3], K.shape[-1] // 64, 64), 4)[0].long() #[1, Hkv, n, 2, 64]
        #distinct codes per token-wise group -> which of the 16 levels occur among its 64 entries
        used = (codes[..., None] == torch.arange(16, device=codes.device)).any(-2).sum(-1).float() #[1, Hkv, n, 2]
        for h in range(K.shape[1]):
            mag = Kf[0, h].abs().amax(0) #per-channel max |k| over tokens
            order = mag.argsort(descending=True)
            ordinary = order[top:]
            x = Kf[0, h][:, ordinary]
            kh = Kf[0, h]
            mu = kh.mean(0, keepdim=True) #per-channel mean over tokens (the near-constant part)
            resid = (kh - mu).norm()
            def rel(r):
                return float((r[0, h][:, ordinary] - x).norm() / x.norm())
            distinct = used[0, h].flatten().cpu()
            rows.append({'layer': li, 'kv_head': h, 'max_over_median_channel': float(mag.max() / mag.median()),
                         'top_channels': [int(c) for c in order[:top]],
                         'ordinary_rel_err_token_int4': rel(rec_tok), 'ordinary_rel_err_channel_int4': rel(rec_ch),
                         'all_rel_err_token_int4': float((rec_tok[0, h] - Kf[0, h]).norm() / Kf[0, h].norm()),
                         'all_rel_err_channel_int4': float((rec_ch[0, h] - Kf[0, h]).norm() / Kf[0, h].norm()),
                         'median_distinct_codes_token_int4': float(distinct.median()),
                         #share of the key energy in the per-channel mean, and errors relative to the token-varying part
                         'channel_mean_energy_share': float((mu.norm() ** 2 * kh.shape[0]) / kh.norm() ** 2),
                         'err_over_varying_token_int4': float((rec_tok[0, h] - kh).norm() / resid),
                         'err_over_varying_channel_int4': float((rec_ch[0, h] - kh).norm() / resid)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    ap.add_argument('--per-cell', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None, help='smoke only: first n of the selected prompts')
    ap.add_argument('--out', default='int4_diagnostic', help='output folder under results/task2_attention/kv/')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'kv' / args.out
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    tok, model, rev = load(cfg)
    C = channels(model.config)
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id]) | {tok.eos_token_id}
    cases, seen = [], defaultdict(int)
    for case in read_jsonl_gz(repo_path(cfg['kv_cases'])): #first n cases of every cell, file order
        cell = (case['target_tokens'], case['position'], case['distractors'])
        if seen[cell] < args.per_cell:
            cases.append(case)
            seen[cell] += 1
    cases = cases[:args.limit] if args.limit else cases
    rows, stats = [], []
    for ci, case in enumerate(cases):
        prompt = build(tok, case)
        L = prompt['L_ctx']
        cache_full, qstore, _ = prefill_with_queries(model, prompt['ids'], L)
        base = {'id': case['id'], 'target_tokens': case['target_tokens'], 'position': case['position'],
                'distractors': case['distractors'], 'L_ctx': L}
        #1. reproduction through the unchanged part c path
        ref = None
        for method in ('fp16', 'int4_token', 'int4_channel'):
            rec, outs, _ = run_method(model, tok, method, cache_full, prompt, C, cfg, None, ref, eos)
            ref = outs if method == 'fp16' else ref
            rows.append({**base, 'variant': f'part_c:{method}', 'correct': rec['extracted'] == case['code'],
                         'output': rec['output'], 'kl_post_prefill': rec.get('kl_post_prefill'),
                         'recon_k_rel_fro': rec.get('recon_k_rel_fro'), 'recon_v_rel_fro': rec.get('recon_v_rel_fro')})
            if method != 'fp16': #attention fidelity of the part c reconstruction itself
                c = clone_prefix(cache_full, L)
                n = (L // GROUP) * GROUP
                for layer in c.layers:
                    k, v, _, _ = quantize_block(layer.keys[:, :, :n], layer.values[:, :, :n], 4, method.split('_')[1])
                    layer.keys[:, :, :n], layer.values[:, :, :n] = k, v
                rows[-1].update(attention_fidelity(model, cache_full, c, qstore, prompt))
                del c
        #2. controls on the same context
        for name, (ks, vs) in VARIANTS.items():
            c = clone_prefix(cache_full, L)
            apply_variant(c, L, spec(ks), spec(vs))
            fid = attention_fidelity(model, cache_full, c, qstore, prompt)
            post, text, found = greedy(model, tok, c, prompt, eos, cfg['kv_max_new_tokens'])
            rows.append({**base, 'variant': name, 'correct': found == case['code'], 'output': text,
                         'kl_post_prefill': kl(ref['post'], post), **fid})
            del c
        #3. key statistics on the fp16 context cache
        stats += [{**base, **r} for r in key_stats(cache_full, L)]
        del cache_full, qstore
        torch.cuda.empty_cache()
        print(f'[int4 diag] {ci + 1}/{len(cases)} {case["id"]}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'per_prompt.csv', index=False)
    num = ['correct', 'kl_post_prefill', 'attn_tv_mean', 'score_err_over_spread', 'evidence_mass_fp16', 'evidence_mass_edited',
           'recon_k_rel_fro']
    df.groupby('variant')[[c for c in num if c in df]].mean().reset_index().to_csv(out / 'summary.csv', index=False)
    st = pd.DataFrame(stats)
    st.to_csv(out / 'key_stats.csv', index=False)
    agg = st.groupby('layer')[['max_over_median_channel', 'ordinary_rel_err_token_int4', 'ordinary_rel_err_channel_int4',
                               'all_rel_err_token_int4', 'all_rel_err_channel_int4', 'median_distinct_codes_token_int4',
                               'channel_mean_energy_share', 'err_over_varying_token_int4', 'err_over_varying_channel_int4']].mean()
    agg.reset_index().to_csv(out / 'key_stats_by_layer.csv', index=False)
    save_json(out / 'meta.json', {'prompts': [c['id'] for c in cases], 'per_cell': args.per_cell, 'revision': rev,
                                  'variants': {k: [spec(a), spec(b)] for k, (a, b) in VARIANTS.items()}, 'env': env_info()})
    print('[int4 diag] done')


if __name__ == '__main__':
    main()
