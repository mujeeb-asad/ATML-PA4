from __future__ import annotations

import argparse
import datetime
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from common.utils import env_info, load_json, load_yaml, repo_path, save_json
from task2_attention.mqar import MQARModel, frozen, predict
from task2_attention.train_mqar import run_spec

#b3 -> the controlled intervention, in a fixed order so no test number can steer a choice:
#  1. plan.json   the config's b3 block (rule, candidates, prediction) with the time it was written, before any training
#  2. candidates  b3_sw<switch> for every switch candidate and seed, trained and scored on development data only
#  3. selection   the switch with the highest mean development accuracy on (K = 16, mixed) at update 4,500 -> selection.json
#  4. test        the selected switch's three final checkpoints on the nine test sets (train_mqar --test-only)
#  5. reach.csv   test accuracy split by the one-hop class of the query (local d <= 64; aligned (d - 1) divisible by 4;
#                 unaligned), for b3 and the dilated_k16 baseline (see reach_class: two-layer paths reach every class)
#     comparison.csv  b3 minus baseline per test set, per seed (same seed = same initialisation) and as a paired
#                 bootstrap over test sequences of the seed-averaged accuracy
#writes results/task2_attention/mqar/b3/


def reach_class(d):
    #d = source-query distance; the answer sits at the value slot source + 1. one-hop classes of the offset d - 1 the
    #query would read directly: 'local' (d <= 64, a local head), 'aligned' ((d - 1) divisible by 4, a dilated head),
    #'unaligned' (neither). these are not reachability limits: over two layers a pair's information can first move
    #0 .. 3 positions with a local head and then be read by an aligned dilated head, so every d in 1 .. 250 has a path
    local = d <= 64
    aligned = ~local & ((d - 1) % 4 == 0) & (d - 1 <= 252)
    return np.where(local, 'local', np.where(aligned, 'aligned', 'unaligned'))


def train(cfg, config, name, seed, flag=''):
    cmd = [sys.executable, '-m', 'task2_attention.train_mqar', '--config', config, '--run', name, '--seed', str(seed)]
    subprocess.run(cmd + ([flag] if flag else []), check=True)


def correct_matrix(cfg, run, seed, test, device):
    #per-query correctness of a run's final checkpoint on every test set -> {(K, regime): [N, K] bool}
    m = cfg['mqar']
    model = MQARModel(m, run_spec(cfg, run)['attn']).to(device)
    ckpt = repo_path(cfg['outputs_dir']) / 'mqar' / f'{run}_s{seed}' / f'u{m["updates"]}.pt'
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return {key: predict(model, arr, m['eval_batch'], device)[0] for key, arr in test.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    b3, seeds = cfg['b3'], cfg['seeds']
    out = repo_path(cfg['results_dir']) / 'mqar' / 'b3'
    out.mkdir(parents=True, exist_ok=True)

    #1. the plan is written once; a later run with a changed rule or prediction stops instead of overwriting it
    plan = {k: b3[k] for k in ('baseline', 'attn', 'k', 'first_regime', 'then_regime', 'switch_candidates', 'selection', 'prediction')}
    if (out / 'plan.json').exists():
        old = load_json(out / 'plan.json')
        assert {k: old[k] for k in plan} == plan, 'b3 plan changed after it was written'
    else:
        save_json(out / 'plan.json', {**plan, 'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})

    #2. candidates, development only
    names = [f'b3_sw{s}' for s in b3['switch_candidates']]
    for name in names:
        for seed in seeds:
            train(cfg, args.config, name, seed, '--no-test')

    #3. selection on the development set at the final update
    runs = repo_path(cfg['results_dir']) / 'mqar' / 'runs'
    if (out / 'selection.json').exists():
        sel = load_json(out / 'selection.json')
    else:
        rows = []
        for name in names:
            for seed in seeds:
                dev = pd.read_csv(runs / f'{name}_s{seed}' / 'dev.csv')
                r = dev[(dev['update'] == cfg['mqar']['updates']) & (dev.eval_K == b3['k']) & (dev.eval_regime == b3['then_regime'])]
                rows.append({'run': name, 'switch': int(name[len('b3_sw'):]), 'seed': seed, 'dev_acc': float(r.acc.iloc[0])})
        cand = pd.DataFrame(rows)
        mean = cand.groupby('switch').dev_acc.mean()
        best = int(mean[mean == mean.max()].index.min()) #ties -> the earlier switch
        sel = {'rule': b3['selection'], 'candidates': rows, 'mean_dev_acc': {int(k): float(v) for k, v in mean.items()},
               'selected_switch': best, 'selected_run': f'b3_sw{best}',
               'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        save_json(out / 'selection.json', sel)
    chosen = sel['selected_run']
    print(f'[b3] selected {chosen}: mean development accuracy {sel["mean_dev_acc"]}', flush=True)

    #4. test, selected switch only
    for seed in seeds:
        train(cfg, args.config, chosen, seed, '--test-only')

    #5. reachability split and the paired comparison with the baseline
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test, _ = frozen('test')
    corr = {(r, s): correct_matrix(cfg, r, s, test, device) for r in (b3['baseline'], chosen) for s in seeds}
    reach = []
    for (r, s), cm in corr.items():
        for (K, regime), c in cm.items():
            cls = reach_class(test[(K, regime)]['distance'])
            for name in ('local', 'aligned', 'unaligned'):
                msk = cls == name
                reach.append({'run': r, 'seed': s, 'eval_K': K, 'eval_regime': regime, 'reach': name,
                              'n_queries': int(msk.sum()), 'acc': float(c[msk].mean()) if msk.any() else None})
    pd.DataFrame(reach).to_csv(out / 'reach.csv', index=False)

    rng = np.random.default_rng(cfg['seed'])
    R = cfg['bootstrap_resamples']
    comp = []
    for key, arr in test.items():
        base = np.stack([corr[(b3['baseline'], s)][key].mean(1) for s in seeds]) #[seeds, N] per-sequence accuracy
        new = np.stack([corr[(chosen, s)][key].mean(1) for s in seeds])
        diff = (new - base).mean(0) #seed-averaged paired difference per test sequence
        idx = rng.integers(0, len(diff), size=(R, len(diff)))
        boot = diff[idx].mean(1)
        per_seed = (new - base).mean(1)
        comp.append({'eval_K': key[0], 'eval_regime': key[1], 'n_sequences': len(diff),
                     'baseline_acc': float(base.mean()), 'b3_acc': float(new.mean()), 'diff_pp': 100 * float(diff.mean()),
                     'diff_pp_lo': 100 * float(np.quantile(boot, 0.025)), 'diff_pp_hi': 100 * float(np.quantile(boot, 0.975)),
                     **{f'diff_pp_s{s}': 100 * float(v) for s, v in zip(seeds, per_seed)}})
    pd.DataFrame(comp).to_csv(out / 'comparison.csv', index=False)
    save_json(out / 'done.json', {'selected_run': chosen, 'bootstrap_resamples': R, 'env': env_info()})
    print('[b3] done', flush=True)


if __name__ == '__main__':
    main()
