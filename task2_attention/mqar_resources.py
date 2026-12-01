from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from common.utils import cuda_sync, env_info, load_yaml, repo_path, save_json, set_seed
from task2_attention.mqar import dilated_mask, head_masks, linear_attention, window_mask

#part b resource costs, kept apart from learnability ->
#  theory.csv  per method at T = 256: candidate key/value positions per query (mean and at the last query), attended
#              (query, key) pairs per head, and per-layer decode state (kv cache or recurrent state) in fp32 and fp16
#  sweep.csv   forward-only operator latency and peak memory at T in {256, 1024, 4096, 8192} on fixed random q, k, v
#              (same B, H, d for every method). window and local/dilated run as a dense boolean mask through sdpa,
#              linear as materialised prefix sums; both choices are reported with the bytes they materialise

METHODS = ['dense', 'window', 'local_dilated', 'linear']


def theory(m):
    T, H, dh, D, W = m['T'], m['heads'], m['d_model'] // m['heads'], m['d_model'], m['window']
    rows = []
    reach = {
        'dense': torch.ones(T, T, dtype=torch.bool).tril(),
        'window': window_mask(T, W, 'cpu'),
        'dilated head': dilated_mask(T, m['dilation'], m['dilated_positions'], 'cpu'),
    }
    for name in METHODS:
        if name == 'local_dilated':
            per_head = [reach['window']] * m['local_heads'] + [reach['dilated head']] * (H - m['local_heads'])
        elif name == 'linear':
            per_head = [reach['dense']] * H #every earlier position contributes, through a fixed-size state
        else:
            per_head = [reach[name]] * H
        counts = torch.stack([h.sum(-1) for h in per_head]).float() #[H, T] positions per query
        pairs = int(sum(h.sum() for h in per_head))
        if name == 'linear':
            state = H * (dh * dh + dh) #S_t (dh x dh) and z_t (dh) per head
            state_desc = 'S (dh x dh) + z (dh) per head'
        elif name == 'dense':
            state = 2 * T * D #keys and values of every cached position
            state_desc = 'k and v for all T positions'
        elif name == 'window':
            state = 2 * min(T, W) * D
            state_desc = f'k and v for the last {W} positions'
        else:
            span = m['dilation'] * (m['dilated_positions'] - 1) + 1 #furthest offset a dilated head can still need
            state = 2 * dh * (m['local_heads'] * min(T, W) + (H - m['local_heads']) * min(T, span))
            state_desc = f'k, v for the last {W} positions (local heads) and last {span} (dilated heads)'
        rows.append({'method': name, 'T': T, 'mean_positions_per_query': float(counts.mean()),
                     'positions_last_query_per_head': counts[:, -1].tolist(), 'pairs_all_heads_per_layer': pairs,
                     'pairs_per_head_mean': pairs / H, 'state_elements_per_layer': state, 'state_desc': state_desc,
                     'state_bytes_per_layer_fp32': 4 * state, 'state_bytes_per_layer_fp16': 2 * state,
                     'state_bytes_model_fp32': 4 * state * m['layers']})
    return pd.DataFrame(rows)


def op(name, q, k, v, m):
    T = q.shape[-2]
    if name == 'dense':
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if name == 'linear':
        return linear_attention(q, k, v, m['eps'])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=head_masks(name, T, m, q.device))


@torch.no_grad()
def sweep(cfg):
    m, s = cfg['mqar'], cfg['sweep']
    H, dh = m['heads'], m['d_model'] // m['heads']
    rows = []
    for T in s['lengths']:
        g = torch.Generator(device='cuda').manual_seed(cfg['seed'])
        q, k, v = (torch.randn(s['batch'], H, T, dh, generator=g, device='cuda') for _ in range(3))
        for name in METHODS:
            materialised = {'dense': 'none (fused causal sdpa)',
                            'window': f'boolean mask [H, T, T] = {H * T * T} bytes',
                            'local_dilated': f'boolean mask [H, T, T] = {H * T * T} bytes',
                            'linear': f'prefix tensor [B, H, T, d, d] fp32 = {4 * s["batch"] * H * T * dh * dh} bytes'}[name]
            row = {'T': T, 'method': name, 'batch': s['batch'], 'heads': H, 'head_dim': dh, 'dtype': 'float32',
                   'materialises': materialised}
            try:
                for _ in range(s['warmup']):
                    op(name, q, k, v, m)
                cuda_sync()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                times = []
                for _ in range(s['reps']):
                    cuda_sync()
                    t0 = time.perf_counter()
                    op(name, q, k, v, m)
                    cuda_sync()
                    times.append((time.perf_counter() - t0) * 1000)
                t = torch.tensor(times)
                row.update({'status': 'ok', 'mean_ms': float(t.mean()), 'std_ms': float(t.std()), 'reps': s['reps'],
                            'peak_extra_mb': (torch.cuda.max_memory_allocated() - base) / 2 ** 20})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row['status'] = 'out of memory'
            rows.append(row)
        del q, k, v
        torch.cuda.empty_cache()
        print(f'[mqar_resources] sweep T={T} done', flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'mqar'
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    theory(cfg['mqar']).to_csv(out / 'theory.csv', index=False)
    if not (out / 'sweep.csv').exists():
        sweep(cfg).to_csv(out / 'sweep.csv', index=False)
        save_json(out / 'sweep_env.json', env_info())
    print('[mqar_resources] done')


if __name__ == '__main__':
    main()
