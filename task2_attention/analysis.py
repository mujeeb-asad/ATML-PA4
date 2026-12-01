from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common.utils import load_json, load_yaml, read_jsonl, repo_path, save_json

#machine-readable tables for parts b and c (part a writes its own) ->
#  mqar/test_by_run.csv      every run x seed x control x (eval K, eval regime), accuracy and distance-bin accuracy
#  mqar/test_summary.csv     mean / std / min / max over the three seeds
#  mqar/curves.csv           learning curves of every run (train loss every 50 updates)
#  mqar/dev_curves.csv       development accuracy at the checkpoint updates
#  mqar/runs_summary.csv     parameters, training time, ms per update, peak memory, final loss
#  kv/method_summary.csv     per method: accuracy, accuracy given a correct fp16 reference, gold nll, kl, retained
#                            evidence, bytes, times, memory, budget checks
#  kv/by_cell.csv            the same per (context length, evidence position, distractors), descriptive only
#  kv/paired_differences.csv paired bootstrap over prompts (accuracy in percentage points, nll, kl)

KV_PAIRS = [('evict_sink_recent', 'fp16'), ('evict_question', 'fp16'), ('int4_token', 'fp16'), ('int4_channel', 'fp16'),
            ('hybrid', 'fp16'), ('evict_question', 'evict_sink_recent'), ('int4_channel', 'int4_token'),
            ('hybrid', 'evict_question'), ('hybrid', 'int4_channel')]


def mqar_tables(cfg, res):
    runs_dir = res / 'mqar' / 'runs'
    test, curves, dev, summ = [], [], [], []
    for d in sorted(runs_dir.iterdir()) if runs_dir.exists() else []:
        if not (d / 'summary.json').exists():
            continue
        s = load_json(d / 'summary.json')
        cur = s.get('curriculum')
        #b3 curriculum runs -> 'near_then_mixed_<switch>' as the training regime
        regime = f"{cur['first_regime']}_then_{s['regime']}_{cur['switch']}" if cur else s['regime']
        key = {'run': s['run'], 'seed': s['seed'], 'attn': s['attn'], 'train_K': s['k'], 'train_regime': regime}
        summ.append({**key, **{k: s[k] for k in ('params', 'train_seconds', 'ms_per_update', 'peak_allocated_mb', 'final_train_loss')},
                     'test_evaluated': s.get('test_evaluated', True)})
        if (d / 'test.csv').exists(): #b3 candidates that were not selected are scored on development data only
            test.append(pd.read_csv(d / 'test.csv').assign(**key))
        curves.append(pd.read_csv(d / 'curve.csv').assign(**key))
        dev.append(pd.read_csv(d / 'dev.csv').assign(**key))
    if not test:
        return
    out = res / 'mqar'
    test = pd.concat(test)
    test.to_csv(out / 'test_by_run.csv', index=False)
    pd.concat(curves).to_csv(out / 'curves.csv', index=False)
    pd.concat(dev).to_csv(out / 'dev_curves.csv', index=False)
    pd.DataFrame(summ).to_csv(out / 'runs_summary.csv', index=False)
    acc_cols = ['acc'] + [c for c in test.columns if c.startswith('acc_d')]
    g = test.groupby(['run', 'attn', 'train_K', 'train_regime', 'control', 'eval_K', 'eval_regime'])[acc_cols]
    agg = g.agg(['mean', 'std', 'min', 'max', 'count'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg.reset_index().to_csv(out / 'test_summary.csv', index=False)


def boot_diff(a, b, R, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(d), (R, len(d)))
    return float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5])


def kv_tables(cfg, res):
    p = res / 'kv' / 'per_prompt.jsonl'
    if not p.exists():
        return
    df = pd.DataFrame(read_jsonl(p))
    ref_ok = df[df.method == 'fp16'].set_index('id').correct
    df['ref_correct'] = df.id.map(ref_ok)
    cols = {'correct': 'mean', 'gold_nll_mean': 'mean', 'gold_nll_first': 'mean', 'kl_post_prefill': 'mean',
            'kl_teacher_forced_mean': 'mean', 'evidence_retained': 'mean', 'ctx_fraction_of_fp16': 'mean',
            'ctx_bytes': 'mean', 'budget_bytes': 'mean', 'within_budget': 'mean', 'end_bytes': 'mean',
            'decode_component_bytes': 'mean', 'recon_k_rel_fro': 'mean', 'recon_v_rel_fro': 'mean',
            'n_fp16_positions': 'mean', 'compress_s': 'mean', 'suffix_prefill_s': 'mean', 'decode_s': 'mean',
            'peak_allocated_mb': 'max', 'all_logits_finite': 'mean', 'id': 'count'}
    cols = {k: v for k, v in cols.items() if k in df.columns}
    summary = df.groupby('method', sort=False).agg(cols).rename(columns={'id': 'n_prompts', 'correct': 'accuracy'})
    summary['accuracy_given_fp16_correct'] = df[df.ref_correct == True].groupby('method', sort=False).correct.mean()
    summary['ctx_fraction_min'] = df.groupby('method', sort=False).ctx_fraction_of_fp16.min()
    summary['ctx_fraction_max'] = df.groupby('method', sort=False).ctx_fraction_of_fp16.max()
    shared = df[df.method == 'fp16'][['context_prefill_s', 'context_prefill_peak_mb', 'question_scoring_s']].mean()
    summary.reset_index().to_csv(res / 'kv' / 'method_summary.csv', index=False)
    save_json(res / 'kv' / 'shared_costs.json', {k: float(v) for k, v in shared.items()})
    cell = df.groupby(['target_tokens', 'position', 'distractors', 'method'], sort=False).agg(
        accuracy=('correct', 'mean'), gold_nll_mean=('gold_nll_mean', 'mean'), kl_post_prefill=('kl_post_prefill', 'mean'),
        evidence_retained=('evidence_retained', 'mean'), L_ctx=('L_ctx', 'mean'), n=('id', 'count'))
    cell.reset_index().to_csv(res / 'kv' / 'by_cell.csv', index=False)
    #paired bootstrap over prompts (same prompts in both members of a pair)
    rng = np.random.default_rng(cfg['seed'])
    piv = {m: g.set_index('id').sort_index() for m, g in df.groupby('method')}
    rows = []
    for a, b in KV_PAIRS:
        if a not in piv or b not in piv:
            continue
        A, B = piv[a], piv[b].loc[piv[a].index]
        row = {'method': a, 'baseline': b, 'n_prompts': len(A)}
        for name, col, scale in (('accuracy_pp', 'correct', 100), ('gold_nll_mean', 'gold_nll_mean', 1)):
            pt, lo, hi = boot_diff(A[col].astype(float), B[col].astype(float), cfg['bootstrap_resamples'], rng)
            row.update({f'{name}_diff': scale * pt, f'{name}_lo': scale * lo, f'{name}_hi': scale * hi})
        rows.append(row)
    pd.DataFrame(rows).to_csv(res / 'kv' / 'paired_differences.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    mqar_tables(cfg, res)
    kv_tables(cfg, res)
    print('[task2 analysis] done')


if __name__ == '__main__':
    main()
