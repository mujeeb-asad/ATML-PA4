from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from common.utils import load_yaml, repo_path, save_json

#task 3 on a two-gpu machine (kaggle t4 x2). every stage is two job queues, one per gpu, each a separate process that
#sees only its own card (CUDA_VISIBLE_DEVICES), so both t4s work at once. the split keeps the matched comparisons on
#one card where it matters: each draft's speculative runs and their paired target-only runs share a card and a
#process, and every distillation run trains on one card. stages wait for each other (later stages read earlier output)
#  setup    gpu0: real-model checks, teacher-pool half 0, the reference prefix banks (staff settings and pure)
#           gpu1: teacher-pool half 1, toy chi-square validation, exact-speculative bank
#  distill  gpu0: off / on policy seed 6304, merge both, their own-rollout banks
#           gpu1: the same for seed 6305
#  eval     gpu0: distribution metrics on every bank, speculative timing for original + both seed-6304 students
#           gpu1: standalone accuracy of all six models, speculative timing for both seed-6305 students, the
#                 unmerged-adapter timing
#  analysis cpu tables

PY = sys.executable
RUNS = ['off_policy_s6304', 'on_policy_s6304', 'off_policy_s6305', 'on_policy_s6305']


def stages(cfg_path, cfg, smoke):
    c = f'--config {cfg_path}'
    gpu0_setup = [f'{PY} -m task3_specdec.checks {c}', f'{PY} -m task3_specdec.pool {c} --shard 0 --nshards 2',
                  f'{PY} -m task3_specdec.banks {c} --kind reference']
    d = lambda m, s: f'{PY} -m task3_specdec.distill {c} --method {m} --seed {s}'
    return {
        'setup': [gpu0_setup,
                  [f'{PY} -m task3_specdec.pool {c} --shard 1 --nshards 2', f'{PY} -m task3_specdec.toy {c}',
                   f'{PY} -m task3_specdec.banks {c} --kind spec']],
        'distill': [[d('off_policy', 6304), d('on_policy', 6304), f'{PY} -m task3_specdec.merge {c} --runs off_policy_s6304 on_policy_s6304',
                     f'{PY} -m task3_specdec.banks {c} --kind students --runs off_policy_s6304 on_policy_s6304'],
                    [d('off_policy', 6305), d('on_policy', 6305), f'{PY} -m task3_specdec.merge {c} --runs off_policy_s6305 on_policy_s6305',
                     f'{PY} -m task3_specdec.banks {c} --kind students --runs off_policy_s6305 on_policy_s6305']],
        'eval': [[f'{PY} -m task3_specdec.dist_metrics {c}',
                  f'{PY} -m task3_specdec.spec_eval {c} --worker 0 --drafts original off_policy_s6304 on_policy_s6304'],
                 [f'{PY} -m task3_specdec.accuracy {c} --models target draft {" ".join(RUNS)}',
                  f'{PY} -m task3_specdec.spec_eval {c} --worker 1 --drafts off_policy_s6305 on_policy_s6305 --unmerged off_policy_s6304']],
        'analysis': [[f'{PY} -m task3_specdec.analysis {c}'], []],
    }


def worker(gpu, cmds, log, status):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTHONUNBUFFERED': '1'}
    with open(log, 'a') as lf:
        for cmd in cmds:
            t0 = time.perf_counter()
            print(f'[gpu{gpu}] >> {cmd}', flush=True)
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                lf.write(line)
                if not line.startswith(('Loading', '\r')) and 'it/s]' not in line:
                    print(f'[gpu{gpu}] {line}', end='', flush=True)
            p.wait()
            status.append({'gpu': gpu, 'cmd': cmd, 'returncode': p.returncode, 'seconds': time.perf_counter() - t0})
            if p.returncode != 0:
                print(f'[gpu{gpu}] FAILED ({p.returncode}): {cmd}', flush=True)
                return


def smoke_config(cfg_path):
    cfg = load_yaml(cfg_path)
    cfg.update({'limit_test': 4, 'limit_quota': {'math': 512, 'short': 256}, 'reps': 1, 'throughput_prompts': 2,
                'unmerged_prompts': 2, 'cost_lengths': [128], 'cost_reps': 3, 'check_prompts': 2, 'bootstrap_resamples': 200,
                'results_dir': f'smoke/{cfg["results_dir"]}', 'outputs_dir': f'smoke/{cfg["outputs_dir"]}',
                'toy': {**cfg['toy'], 'samples': 20000}})
    cfg.pop('base_config', None)
    p = repo_path('smoke/task3.yaml')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(p), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--stages', nargs='+', default=['setup', 'distill', 'eval', 'analysis'])
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    cfg_path, cfg = smoke_config(args.config) if args.smoke else (args.config, load_yaml(args.config))
    logs = repo_path(cfg['results_dir']) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    plan = stages(cfg_path, cfg, args.smoke)
    all_status = []
    for stage in args.stages:
        t0 = time.perf_counter()
        status, threads = [], []
        for gpu, cmds in enumerate(plan[stage]):
            if cmds:
                th = threading.Thread(target=worker, args=(gpu, cmds, logs / f'{stage}_gpu{gpu}.log', status))
                th.start()
                threads.append(th)
        for th in threads:
            th.join()
        all_status.append({'stage': stage, 'seconds': time.perf_counter() - t0, 'jobs': status})
        save_json(logs / 'launch_status.json', all_status)
        n_jobs = sum(len(c) for c in plan[stage])
        if any(s['returncode'] != 0 for s in status) or len(status) != n_jobs:
            print(f'[launch] stage {stage} failed, stopping', flush=True)
            sys.exit(1)
        print(f'[launch] stage {stage} done in {time.perf_counter() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
