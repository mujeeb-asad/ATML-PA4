from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from common.utils import cuda_sync, env_info, load_yaml, repo_path, save_json, set_seed
from task2_attention.kvcache import bytes_fp16, bytes_quant, channels, dequantize_block, quantize_block
from task2_attention.part_c import load

#c5 systems benchmark, separate from the quality runs -> for batch 1 and 8 and contexts 2,048 and 4,096, a real
#kv cache (prefill of fixed random token ids) is encoded to the int4 channel-wise-key / token-wise-value packed form
#and decoded back, every layer. timed (3 warm-up + reps, cuda-synchronised, ms):
#  pack          quantize + bit-pack the whole cache
#  unpack        unpack + dequantize the whole cache back to fp16
#  decode_fp16   one decode step (one new token per sequence) on the fp16 cache
#  decode_unpack unpack + dequantize the whole cache, then the same decode step (a cache that is stored packed and
#                dequantized before ordinary sdpa)
#plus serialized bytes (from the buffers) vs the fp16 size, and allocated gpu memory around each path


def timed(fn, warmup, reps, setup=None):
    for _ in range(warmup):
        if setup:
            setup()
        fn()
    times = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(reps):
        if setup:
            setup()
        cuda_sync()
        t0 = time.perf_counter()
        fn()
        cuda_sync()
        times.append((time.perf_counter() - t0) * 1000)
    t = torch.tensor(times)
    return {'mean_ms': float(t.mean()), 'std_ms': float(t.std()), 'median_ms': float(t.median()), 'reps': reps,
            'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'kv'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'bench.csv').exists():
        print('[kv_bench] already done')
        return
    set_seed(cfg['seed'])
    tok, model, rev = load(cfg)
    C = channels(model.config)
    rows = []
    for B in cfg['kv_bench_batches']:
        for L in cfg['kv_bench_lengths']:
            g = torch.Generator().manual_seed(cfg['seed'])
            ids = torch.randint(1000, 100000, (B, L), generator=g).cuda()
            res = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cache = res.past_key_values
            orig = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
            nxt = res.logits[:, -1:].argmax(-1)
            pos = torch.full((B, 1), L, device='cuda')
            store = {}

            def pack_all():
                store['buf'] = [quantize_block(k, v, 4, 'channel', keep_buffers=True)[3] for k, v in orig]

            def unpack_all():
                store['rec'] = [dequantize_block(b, 4, 'channel', k.shape) for b, (k, _) in zip(store['buf'], orig)]

            def reset_cache():
                for layer, (k, v) in zip(cache.layers, orig):
                    layer.keys, layer.values = k, v #back to exactly L positions before every step

            def decode_step():
                model(input_ids=nxt, past_key_values=cache, use_cache=True, position_ids=pos)

            def decode_unpack():
                unpack_all()
                for layer, (k, v) in zip(cache.layers, store['rec']):
                    layer.keys, layer.values = k, v
                model(input_ids=nxt, past_key_values=cache, use_cache=True, position_ids=pos)

            pack_all()
            serial = sum(sum(p.numel() + s.numel() * 2 + o.numel() * 2 for p, s, o, _ in buf) for buf in store['buf'])
            assert serial == B * bytes_quant(L, 4, C) #L is a multiple of 64 here, so no fp16 residual
            base = {'batch': B, 'context': L, 'serialized_bytes': serial, 'fp16_bytes': B * bytes_fp16(L, C),
                    'fp16_cache_allocated_mb': sum(k.numel() * 2 + v.numel() * 2 for k, v in orig) / 2 ** 20}
            for name, fn, setup in (('pack', pack_all, None), ('unpack', unpack_all, None),
                                    ('decode_fp16', decode_step, reset_cache), ('decode_unpack', decode_unpack, reset_cache)):
                rows.append({**base, 'path': name, **timed(fn, cfg['kv_bench_warmup'], cfg['kv_bench_reps'], setup)})
            print(f'[kv_bench] B={B} L={L} done', flush=True)
            del cache, orig, store, res
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / 'bench.csv', index=False)
    save_json(out / 'bench_meta.json', {'revision': rev, 'env': env_info(), 'layout': 'int4 channel-wise k / token-wise v',
                                        'group': 64, 'unit': 'ms'})
    print('[kv_bench] done')


if __name__ == '__main__':
    main()
