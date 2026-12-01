from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from common.utils import cuda_sync, env_info, load_yaml, repo_path, save_json, set_seed
from task2_attention.ops import (SDPA_BACKENDS, dense_attention, dispatched_backend, forced, sdpa_attention,
                                 tiled_attention)

#part a (a1 to a3) on identical synthetic q, k, v (B = 2, H = 4, d = 64, normal(0, 1), seed 6304) ->
#  accuracy.csv   output / gradient error of every implementation x dtype x length against the dense fp32 reference
#  tiles.csv      tiled output / gradient error across tile sizes and dtypes
#  causality.csv  perturbing keys and values after position t must leave outputs at positions <= t unchanged
#  edge_cases.csv extreme score scales and rows whose every key is masked
#  backends.csv   which sdpa backends run for each dtype (dispatched by default, and each one forced)
#  timing.csv     forward-only and forward+backward latency (ms, 3 warm-up + 10 reps), peak allocated / reserved memory
#out-of-memory and unsupported conditions are recorded as rows, never dropped

IMPLS = {'dense': dense_attention, 'tiled': None, 'sdpa': sdpa_attention} #tiled gets its tile size at call time
DTYPES = {'float32': torch.float32, 'float16': torch.float16}


def make_inputs(cfg, L, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    shape = (cfg['a_batch'], cfg['a_heads'], L, cfg['a_head_dim'])
    q, k, v, do = (torch.randn(shape, generator=g, device='cuda') for _ in range(4))
    return q, k, v, do


def run_impl(name, q, k, v, tile=None, key_mask=None, backend=None):
    if name == 'tiled':
        return tiled_attention(q, k, v, tile, tile, key_mask)
    if name == 'sdpa' and backend:
        with forced(backend):
            return sdpa_attention(q, k, v, key_mask)
    return IMPLS[name](q, k, v, key_mask) if name != 'sdpa' else sdpa_attention(q, k, v, key_mask)


def forward_backward(name, q, k, v, do, dtype, tile=None, key_mask=None, backend=None):
    #inputs cast to dtype, output and input gradients returned in fp32 for comparison. the upstream gradient do is
    #the same fixed tensor for every implementation
    qd, kd, vd = (x.detach().to(dtype).requires_grad_(True) for x in (q, k, v))
    out = run_impl(name, qd, kd, vd, tile, key_mask, backend)
    out.backward(do.to(dtype))
    return out.detach().float(), [x.grad.float() for x in (qd, kd, vd)]


def err(a, ref):
    d = (a - ref)
    return {'max_abs': float(d.abs().max()), 'mean_abs': float(d.abs().mean()),
            'rel_fro': float(d.norm() / ref.norm().clamp(min=1e-30)), 'nonfinite': int((~torch.isfinite(a)).sum())}


def oom_guard(fn):
    try:
        return fn(), None
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, 'out of memory'
    except RuntimeError as e:
        torch.cuda.empty_cache()
        return None, f'unsupported: {str(e).splitlines()[0][:160]}'


def accuracy(cfg):
    rows = []
    for L in cfg['a_lengths']:
        q, k, v, do = make_inputs(cfg, L, cfg['seed'])
        ref, why = oom_guard(lambda: forward_backward('dense', q, k, v, do, torch.float32))
        for dname, dtype in DTYPES.items():
            for impl in ('dense', 'tiled', 'sdpa'):
                row = {'L': L, 'dtype': dname, 'impl': impl, 'tile': cfg['a_tile'] if impl == 'tiled' else None}
                if ref is None:
                    rows.append({**row, 'status': f'no fp32 dense reference ({why})'})
                    continue
                res, why2 = oom_guard(lambda: forward_backward(impl, q, k, v, do, dtype, cfg['a_tile']))
                if res is None:
                    rows.append({**row, 'status': why2})
                    continue
                out, grads = res
                row['status'] = 'ok'
                row.update({f'out_{k2}': v2 for k2, v2 in err(out, ref[0]).items()})
                for gname, g, gref in zip(('dq', 'dk', 'dv'), grads, ref[1]):
                    row.update({f'{gname}_{k2}': v2 for k2, v2 in err(g, gref).items()})
                rows.append(row)
                del res
        del ref
        torch.cuda.empty_cache()
        print(f'[part_a] accuracy L={L} done', flush=True)
    return pd.DataFrame(rows)


def tiles(cfg):
    rows = []
    L = cfg['a_tile_check_length']
    q, k, v, do = make_inputs(cfg, L, cfg['seed'])
    ref = forward_backward('dense', q, k, v, do, torch.float32)
    for dname, dtype in DTYPES.items():
        for t in cfg['a_tile_check']:
            out, grads = forward_backward('tiled', q, k, v, do, dtype, t)
            row = {'L': L, 'dtype': dname, 'tile': t, **{f'out_{a}': b for a, b in err(out, ref[0]).items()}}
            for gname, g, gref in zip(('dq', 'dk', 'dv'), grads, ref[1]):
                row[f'{gname}_rel_fro'] = err(g, gref)['rel_fro']
            #storage of one forward pass, analytic -> live score tile vs the dense score matrix, both in elements
            row['tile_score_elements'] = cfg['a_batch'] * cfg['a_heads'] * t * t
            row['dense_score_elements'] = cfg['a_batch'] * cfg['a_heads'] * L * L
            rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def causality(cfg):
    #change every key and value strictly after position t, outputs at positions <= t must not move at all
    rows = []
    L = cfg['a_tile_check_length']
    t = L // 2
    q, k, v, _ = make_inputs(cfg, L, cfg['seed'])
    k2, v2 = k.clone(), v.clone()
    g = torch.Generator(device='cuda').manual_seed(cfg['seed'] + 1)
    k2[:, :, t + 1:] = torch.randn(k2[:, :, t + 1:].shape, generator=g, device='cuda') * 5
    v2[:, :, t + 1:] = torch.randn(v2[:, :, t + 1:].shape, generator=g, device='cuda') * 5
    for dname, dtype in DTYPES.items():
        for impl in ('dense', 'tiled', 'sdpa'):
            a = run_impl(impl, q.to(dtype), k.to(dtype), v.to(dtype), cfg['a_tile']).float()
            b = run_impl(impl, q.to(dtype), k2.to(dtype), v2.to(dtype), cfg['a_tile']).float()
            rows.append({'L': L, 't': t, 'dtype': dname, 'impl': impl,
                         'max_change_at_or_before_t': float((a[:, :, :t + 1] - b[:, :, :t + 1]).abs().max()),
                         'max_change_after_t': float((a[:, :, t + 1:] - b[:, :, t + 1:]).abs().max())})
    return pd.DataFrame(rows)


def edge_cases(cfg):
    rows = []
    L = cfg['a_edge_length']
    for scale in cfg['a_edge_score_scales']:
        #extreme scores -> q and k scaled up, so q.k / sqrt(d) reaches magnitudes where an unstabilised softmax
        #overflows and fp16 products may overflow too
        q, k, v, do = make_inputs(cfg, L, cfg['seed'])
        q, k = q * scale, k * scale
        ref = forward_backward('dense', q, k, v, do, torch.float32)
        for dname, dtype in DTYPES.items():
            for impl in ('dense', 'tiled', 'sdpa'):
                res, why = oom_guard(lambda: forward_backward(impl, q, k, v, do, dtype, cfg['a_tile']))
                row = {'case': f'score scale x{scale}', 'dtype': dname, 'impl': impl,
                       'max_abs_score': float((q @ k.transpose(-2, -1)).abs().max() / cfg['a_head_dim'] ** 0.5)}
                if res is None:
                    rows.append({**row, 'status': why})
                    continue
                out, grads = res
                rows.append({**row, 'status': 'ok', **{f'out_{a}': b for a, b in err(out, ref[0]).items()},
                             'dq_rel_fro': err(grads[0], ref[1][0])['rel_fro'], 'grad_nonfinite': sum(int((~torch.isfinite(x)).sum()) for x in grads)})
    #all-masked rows -> the first n_masked keys of batch element 0 are masked, so its first n_masked query rows have no
    #allowed key. dense / tiled return 0 there by convention; sdpa's output on those rows is recorded as it is
    n_masked = cfg['a_edge_masked_keys']
    q, k, v, do = make_inputs(cfg, L, cfg['seed'])
    key_mask = torch.ones(cfg['a_batch'], L, dtype=torch.bool, device='cuda')
    key_mask[0, :n_masked] = False
    ref = forward_backward('dense', q, k, v, do, torch.float32, key_mask=key_mask)
    for dname, dtype in DTYPES.items():
        for impl in ('dense', 'tiled', 'sdpa'):
            res, why = oom_guard(lambda: forward_backward(impl, q, k, v, do, dtype, cfg['a_tile'], key_mask))
            row = {'case': f'{n_masked} all-masked rows (batch 0)', 'dtype': dname, 'impl': impl}
            if res is None:
                rows.append({**row, 'status': why})
                continue
            out, grads = res
            masked_rows = out[0, :, :n_masked]
            rest_ref, rest = ref[0].clone(), out.clone()
            rest_ref[0, :, :n_masked] = 0
            rest[0, :, :n_masked] = 0
            rows.append({**row, 'status': 'ok', 'masked_rows_nonfinite': int((~torch.isfinite(masked_rows)).sum()),
                         'masked_rows_max_abs': float(masked_rows.nan_to_num(0).abs().max()),
                         'other_rows_rel_fro': err(rest, rest_ref)['rel_fro'],
                         'grad_nonfinite': sum(int((~torch.isfinite(x)).sum()) for x in grads)})
    return pd.DataFrame(rows)


def backends(cfg):
    rows = []
    L = cfg['a_lengths'][0]
    q, k, v, _ = make_inputs(cfg, L, cfg['seed'])
    for dname, dtype in DTYPES.items():
        qd, kd, vd = q.to(dtype), k.to(dtype), v.to(dtype)
        family, kernels = dispatched_backend(lambda: sdpa_attention(qd, kd, vd))
        rows.append({'dtype': dname, 'request': 'default (dispatched)', 'status': 'ok', 'backend': family,
                     'kernels': '; '.join(kernels)})
        for b in SDPA_BACKENDS:
            def call():
                with forced(b):
                    return sdpa_attention(qd, kd, vd)
            res, why = oom_guard(call)
            rows.append({'dtype': dname, 'request': f'forced {b}', 'status': 'ok' if res is not None else why,
                         'backend': b if res is not None else None})
    return pd.DataFrame(rows)


def timed(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    cuda_sync()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        cuda_sync()
        t0 = time.perf_counter()
        fn()
        cuda_sync()
        times.append((time.perf_counter() - t0) * 1000)
    t = torch.tensor(times)
    return {'mean_ms': float(t.mean()), 'std_ms': float(t.std()), 'median_ms': float(t.median()), 'reps': reps,
            'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20,
            'peak_reserved_mb': torch.cuda.max_memory_reserved() / 2 ** 20}


def timing(cfg, backend_table):
    rows = []
    variants = [('dense', None), ('tiled', None), ('sdpa', None)]
    variants += [('sdpa', b) for b in SDPA_BACKENDS]
    for L in cfg['a_lengths']:
        q, k, v, do = make_inputs(cfg, L, cfg['seed'])
        for dname, dtype in DTYPES.items():
            for impl, backend in variants:
                if backend is not None:
                    ok = backend_table[(backend_table.dtype == dname) & (backend_table.request == f'forced {backend}')].status.iloc[0]
                    if ok != 'ok':
                        rows.append({'L': L, 'dtype': dname, 'impl': f'sdpa[{backend}]', 'mode': 'both', 'status': ok})
                        continue
                name = impl if backend is None else f'sdpa[{backend}]'
                qd, kd, vd, dod = (x.to(dtype) for x in (q, k, v, do))
                qg, kg, vg = (x.clone().requires_grad_(True) for x in (qd, kd, vd))

                def fwd():
                    with torch.no_grad():
                        run_impl(impl, qd, kd, vd, cfg['a_tile'], None, backend)

                def fwd_bwd():
                    out = run_impl(impl, qg, kg, vg, cfg['a_tile'], None, backend)
                    out.backward(dod)
                    qg.grad = kg.grad = vg.grad = None

                for mode, fn in (('forward', fwd), ('forward+backward', fwd_bwd)):
                    torch.cuda.empty_cache()
                    base_alloc = torch.cuda.memory_allocated() / 2 ** 20
                    res, why = oom_guard(lambda: timed(fn, cfg['a_warmup'], cfg['a_reps']))
                    row = {'L': L, 'dtype': dname, 'impl': name, 'mode': mode, 'status': 'ok' if res else why,
                           'inputs_allocated_mb': base_alloc}
                    rows.append({**row, **(res or {})})
                del qd, kd, vd, dod, qg, kg, vg
        torch.cuda.empty_cache()
        print(f'[part_a] timing L={L} done', flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'part_a'
    if (out / 'done.json').exists():
        print('[part_a] already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    t0 = time.perf_counter()
    b = backends(cfg)
    b.to_csv(out / 'backends.csv', index=False)
    print(b.to_string(), flush=True)
    causality(cfg).to_csv(out / 'causality.csv', index=False)
    edge_cases(cfg).to_csv(out / 'edge_cases.csv', index=False)
    tiles(cfg).to_csv(out / 'tiles.csv', index=False)
    accuracy(cfg).to_csv(out / 'accuracy.csv', index=False)
    timing(cfg, b).to_csv(out / 'timing.csv', index=False)
    save_json(out / 'done.json', {'seconds': time.perf_counter() - t0, 'env': env_info(),
                                  'shape': {'B': cfg['a_batch'], 'H': cfg['a_heads'], 'd': cfg['a_head_dim']},
                                  'tile_for_timing': cfg['a_tile'], 'warmup': cfg['a_warmup'], 'reps': cfg['a_reps']})
    print('[part_a] done')


if __name__ == '__main__':
    main()
