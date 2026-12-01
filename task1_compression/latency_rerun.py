from __future__ import annotations

import argparse
import platform

import torch

from common.utils import cuda_sync, env_info, load_json, load_yaml, repo_path, save_json, set_seed, wall_timer
from task1_compression.data import token_block
from task1_compression.evaluate import latency
from task1_compression.model import eligible, load_model, restore, snapshot
from task1_compression.run_condition import compress

#batch-1 latency of every condition, re-measured one after another in a single container (same l4, same host).
#the final conditions ran in parallel containers, and the 64-token decode (batch 1, one small forward per token) is
#bound by how fast the host cpu launches kernels, so it differed by host (about 1.35 s vs 2.1 s) for models whose gpu
#work is identical. prefill and peak memory are gpu-bound and agreed. each condition is rebuilt as in run_condition
#(a fresh copy of the unchanged fp16 weights, the same compression), then timed with the same protocol. the base model
#is timed again at the end, as a check that the host stayed steady over the run.
#summary.json keeps the parallel-run numbers as latency_separate_hosts, 'latency' becomes the same-host measurement


def host_cpu():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    meta_path = res / 'latency_same_host.json'
    if meta_path.exists():
        print('[latency] already done')
        return
    conds = cfg['conditions']
    assert all((res / 'conditions' / c / 'summary.json').exists() for c in conds), 'run every condition first'
    set_seed(cfg['seed'])
    model = load_model(cfg)
    snap = snapshot(model)
    units = eligible(model, cfg)
    calib, _ = token_block(cfg, 'calibration')
    cpu, rows = host_cpu(), {}
    for c in list(conds) + ['base']:
        key = c if c not in rows else 'base_repeat'
        restore(model, snap)
        cuda_sync()
        t = wall_timer()
        if conds[c]['method'] != 'none':
            compress(model, cfg, c, conds[c], calib, units, res)
        cuda_sync()
        compression_s = t()
        torch.cuda.empty_cache()
        rows[key] = {'latency': latency(model, cfg), 'compression_s': compression_s if conds[c]['method'] != 'none' else 0.0}
        d = rows[key]['latency'][f'decode_{cfg["decode_tokens"]}']
        print(f'[latency] {key}: prefill 512 {rows[key]["latency"]["prefill_512"]["mean_ms"]:.1f} ms, '
              f'decode {d["mean_ms"]:.0f} ms ({d["std_ms"]:.0f})', flush=True)
    for c in conds:
        path = res / 'conditions' / c / 'summary.json'
        s = load_json(path)
        s.setdefault('latency_separate_hosts', s['latency'])
        s['latency'] = rows[c]['latency']
        s['latency_protocol'] = 'all 18 conditions timed one after another in one l4 container (latency_rerun.py)'
        save_json(path, s)
    save_json(meta_path, {'host_cpu': cpu, 'order': list(rows), 'rows': rows, 'env': env_info()})
    print('[latency] done on', cpu)


if __name__ == '__main__':
    main()
