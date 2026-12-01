from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from common.utils import load_json, load_yaml, read_jsonl, repo_path, save_json

#machine-readable tables from the per-condition results ->
#  summary_table.csv      every condition: quality, storage, sparsity, time, latency, memory
#  paired_vs_base.csv     each condition minus the unchanged model on the same windows / examples, 95% paired bootstrap
#  adaptive_vs_uniform.csv p3 - p2 and q3 - q2 at matched budgets, 95% paired bootstrap
#  budget_checks.csv      p3 vs p2 eligible zeros, q3 vs q2 packed bytes
#  qualitative_cases.csv  fixed hellaswag examples (orders 0 .. 7, chosen before any result) for every condition
#  hellaswag_flips.csv    per condition, examples the unchanged model got right and the condition got wrong, and back
#bootstrap -> perplexity resamples whole fixed windows and recomputes the pooled token nll before exponentiating,
#hellaswag resamples examples. the same resample indices are used for both members of a pair

PAIRS = [('p3_s50', 'p2_s50'), ('p3_s75', 'p2_s75'), ('q3_b4', 'q2_b4'), ('q3_b3', 'q2_b3')]
QUALITATIVE_ORDERS = list(range(8))


def load_condition(res, name):
    d = res / 'conditions' / name
    if not (d / 'summary.json').exists():
        return None
    return {'summary': load_json(d / 'summary.json'),
            'ppl': {s: pd.read_csv(d / f'ppl_{s}.csv') for s in ('wikitext2', 'c4')},
            'hs': pd.DataFrame(read_jsonl(d / 'hellaswag.jsonl')).set_index('order')}


def boot_ppl(a, b, R, rng):
    #a, b: per-window tables of the same windows. returns (point, lo, hi) of ppl_b - ppl_a and of nll_b - nll_a
    na, nb, n = a['nll_sum'].to_numpy(), b['nll_sum'].to_numpy(), a['n'].to_numpy()
    assert (a['n'].to_numpy() == b['n'].to_numpy()).all()
    idx = rng.integers(0, len(n), (R, len(n)))
    tok = n[idx].sum(1)
    mean_a, mean_b = na[idx].sum(1) / tok, nb[idx].sum(1) / tok
    d_ppl, d_nll = np.exp(mean_b) - np.exp(mean_a), mean_b - mean_a
    point_ppl = math.exp(nb.sum() / n.sum()) - math.exp(na.sum() / n.sum())
    point_nll = (nb.sum() - na.sum()) / n.sum()
    return (point_ppl, *np.percentile(d_ppl, [2.5, 97.5])), (point_nll, *np.percentile(d_nll, [2.5, 97.5]))


def boot_acc(a, b, R, rng):
    #a, b: 0/1 arrays over the same examples -> (point, lo, hi) of mean(b) - mean(a), in accuracy units
    d = b.astype(float) - a.astype(float)
    idx = rng.integers(0, len(d), (R, len(d)))
    return (float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5]))


def compare(A, B, R, seed):
    #B minus A on what both share (the hellaswag subset is the smaller of the two)
    rng = np.random.default_rng(seed)
    row = {}
    for s in ('wikitext2', 'c4'):
        (p, lo, hi), (pn, lon, hin) = boot_ppl(A['ppl'][s], B['ppl'][s], R, rng)
        row.update({f'{s}_dppl': p, f'{s}_dppl_lo': lo, f'{s}_dppl_hi': hi, f'{s}_dnll': pn, f'{s}_dnll_lo': lon, f'{s}_dnll_hi': hin})
    common = A['hs'].index.intersection(B['hs'].index)
    row['hellaswag_n'] = len(common)
    for k in ('correct', 'correct_norm'):
        p, lo, hi = boot_acc(A['hs'].loc[common, k].to_numpy(), B['hs'].loc[common, k].to_numpy(), R, rng)
        name = 'acc' if k == 'correct' else 'acc_norm'
        row.update({f'{name}_dpp': 100 * p, f'{name}_dpp_lo': 100 * lo, f'{name}_dpp_hi': 100 * hi})
    return row


def flat_summary(s):
    lat = s['latency']
    row = {'condition': s['condition'], 'method': s['method'], 'sparsity_target': s.get('sparsity'), 'bits': s.get('bits'),
           'budget_bits': s.get('budget'), 'achieved_sparsity': s['achieved_sparsity'],
           'eligible_nonzero': s['eligible_nonzero'], 'nominal_bits_per_weight': s['nominal_bits_per_eligible_weight'],
           'packed_bits_per_weight': s.get('packed_bits_per_eligible_weight'),
           'dense_fp16_total_bytes': s['dense_fp16_total_bytes'], 'sparse_total_bytes': s['sparse_total_bytes'],
           'packed_total_bytes': s.get('packed_total_bytes'),
           'wikitext2_N': s['wikitext2']['N'], 'wikitext2_nll': s['wikitext2']['mean_nll'], 'wikitext2_ppl': s['wikitext2']['ppl'],
           'c4_N': s['c4']['N'], 'c4_nll': s['c4']['mean_nll'], 'c4_ppl': s['c4']['ppl'],
           'hellaswag_n': s['hellaswag']['n'], 'hellaswag_acc': s['hellaswag']['acc'], 'hellaswag_acc_norm': s['hellaswag']['acc_norm'],
           'calib_nll': s['calib_nll'], 'dev_nll': s['dev_nll'], 'calib_rel_out_err_pooled': s.get('calib_rel_out_err_pooled'),
           'compression_s': s['compression_s'], 'compression_peak_gb': s.get('compression_peak_allocated_gb'),
           'evaluation_peak_gb': s['evaluation_peak_allocated_gb']}
    for k, v in lat.items():
        if isinstance(v, dict):
            row[f'{k}_mean_ms'] = v['mean_ms']
            row[f'{k}_std_ms'] = v['std_ms']
            row[f'{k}_peak_gb'] = v['peak_allocated_gb']
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    R, seed = cfg['bootstrap_resamples'], cfg['seed']
    conds = {n: load_condition(res, n) for n in cfg['conditions']}
    missing = [n for n, c in conds.items() if c is None]
    if missing:
        print('[analysis] missing conditions:', missing)
    conds = {n: c for n, c in conds.items() if c is not None}

    pd.DataFrame([flat_summary(c['summary']) for c in conds.values()]).to_csv(res / 'summary_table.csv', index=False)

    if 'base' in conds:
        rows = [{'condition': n, **compare(conds['base'], c, R, seed)} for n, c in conds.items() if n != 'base']
        pd.DataFrame(rows).to_csv(res / 'paired_vs_base.csv', index=False)
    rows = [{'adaptive': a, 'uniform': u, **compare(conds[u], conds[a], R, seed)} for a, u in PAIRS if a in conds and u in conds]
    pd.DataFrame(rows).to_csv(res / 'adaptive_vs_uniform.csv', index=False)

    #matched-budget checks -> p3 removes exactly the eligible weights p2 removes, q3 stays within q2's packed bytes
    checks = []
    for a, u in PAIRS:
        if a in conds and u in conds:
            A, U = conds[a]['summary'], conds[u]['summary']
            if a.startswith('p3'):
                za, zu = A['eligible_params'] - A['eligible_nonzero'], U['eligible_params'] - U['eligible_nonzero']
                checks.append({'adaptive': a, 'uniform': u, 'quantity': 'eligible zeros', 'adaptive_value': za,
                               'uniform_value': zu, 'difference': za - zu, 'within_budget': za == zu})
            else:
                checks.append({'adaptive': a, 'uniform': u, 'quantity': 'packed total bytes', 'adaptive_value': A['packed_total_bytes'],
                               'uniform_value': U['packed_total_bytes'], 'difference': A['packed_total_bytes'] - U['packed_total_bytes'],
                               'within_budget': A['packed_total_bytes'] <= U['packed_total_bytes']})
    pd.DataFrame(checks).to_csv(res / 'budget_checks.csv', index=False)

    #fixed qualitative cases and the prediction flips relative to the unchanged model
    qual, flips = [], []
    for n, c in conds.items():
        hs = c['hs']
        for o in QUALITATIVE_ORDERS:
            if o in hs.index:
                r = hs.loc[o]
                qual.append({'condition': n, 'order': o, 'gold': r['gold'], 'pred_norm': r['pred_norm'],
                             **{f'loglik_{j}': r['loglik'][j] for j in range(4)},
                             **{f'norm_{j}': r['loglik'][j] / r['chars'][j] for j in range(4)}})
        if 'base' in conds and n != 'base':
            b = conds['base']['hs']
            common = hs.index.intersection(b.index)
            for k in ('correct', 'correct_norm'):
                lost = int(((b.loc[common, k] == 1) & (hs.loc[common, k] == 0)).sum())
                gained = int(((b.loc[common, k] == 0) & (hs.loc[common, k] == 1)).sum())
                flips.append({'condition': n, 'metric': k, 'n': len(common), 'lost': lost, 'gained': gained})
    pd.DataFrame(qual).to_csv(res / 'qualitative_cases.csv', index=False)
    pd.DataFrame(flips).to_csv(res / 'hellaswag_flips.csv', index=False)
    save_json(res / 'analysis_meta.json', {'bootstrap_resamples': R, 'seed': seed, 'pairs': PAIRS,
                                           'qualitative_orders': QUALITATIVE_ORDERS, 'missing': missing})
    print('[analysis] done')


if __name__ == '__main__':
    main()
