from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from task1_compression.analysis import compare, load_condition  # noqa: E402  (the same bootstrap as the task 1 tables)

#the few numbers the report quotes that no task script saves, computed only from saved per-example results (nothing is
#rerun, no model is loaded). everything lands in results/report/, so every number in the report traces to a file.
#seed 6304 and 10,000 resamples for every bootstrap
#
#  task 1  t1_pairs.csv             paired intervals for p2 - p1, q2 - q1 and 2:4 - p2 (windows resampled for perplexity,
#                                   examples for hellaswag), with the same compare() as the p3 - p2 / q3 - q2 table
#          t1_dev_margins.csv       p3 development-set margins (winner - runner-up, winner - uniform p2), paired over the 32
#                                   development sequences, pooled nll per token
#          t1_sensitivity.csv       spearman agreement of the two p3 measures and of the two q3 measures; isolated
#                                   probe sums against the actual calibration nll change of the uniform models
#  task 3  t3_draft_pairs.csv       paired draft differences over the 120 prompts (per-prompt speed ratio and acceptance,
#                                   two repetitions averaged): every distilled draft against the original, on - off per seed
#          t3_order.csv             mean per-prompt speed ratio by repetition (order counterbalancing check)
#          t3_bank_vs_measured.csv  expected one-token acceptance on the pure teacher bank against measured acceptance
#          t3_bank_pairs.csv        paired draft differences on the pure teacher bank (per-prompt token-weighted means of
#                                   forward kl, reverse kl, tv, expected acceptance; prompts resampled)
#          t3_accuracy_pairs.csv    paired standalone-accuracy differences per workload (prompt = mean of the 2 repetitions)

OUT = REPO / 'results' / 'report'
T1 = REPO / 'results' / 'task1_compression'
T3 = REPO / 'results' / 'task3_specdec'
R, SEED = 10000, 6304
read_jsonl = lambda p: [json.loads(line) for line in Path(p).open(encoding='utf-8') if line.strip()]


def boot(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), (R, len(d)))
    return float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5])


def task1():
    conds = {}
    get = lambda n: conds.setdefault(n, load_condition(T1, n))
    pairs = [('p1_s25', 'p2_s25'), ('p1_s50', 'p2_s50'), ('p1_s75', 'p2_s75'),
             ('q1_b8', 'q2_b8'), ('q1_b4', 'q2_b4'), ('q1_b3', 'q2_b3'), ('p2_s50', 'p2_24')]
    rows = [{'a': a, 'b': b, **compare(get(a), get(b), R, SEED)} for a, b in pairs] #b minus a
    pd.DataFrame(rows).to_csv(OUT / 't1_pairs.csv', index=False)

    sens = T1 / 'sensitivity'
    bi = pd.read_csv(sens / 'block_influence.csv').set_index('layer').block_influence
    iso = pd.read_csv(sens / 'p3_isolated_loss.csv')
    rows = []
    for s in (0.5, 0.75):
        x = iso[iso.target == s].set_index('layer').delta_nll
        rows.append({'what': f'p3 block influence vs isolated loss, s = {s}', 'spearman': spearmanr(bi.loc[x.index], x)[0], 'n': len(x)})
    q_iso = pd.read_csv(sens / 'q3_isolated_loss.csv')
    q_err = pd.read_csv(sens / 'q3_output_error.csv')
    for b in sorted(q_iso.bits.unique()):
        a = q_iso[q_iso.bits == b].set_index('name').delta_nll
        e = q_err[q_err.bits == b].set_index('name').rel_out_err.loc[a.index]
        rows.append({'what': f'q3 isolated loss vs output error, {b} bits', 'spearman': spearmanr(a, e)[0], 'n': len(a)})
    #summed isolated probes against the change measured once every unit is compressed (calibration nll)
    summ = pd.read_csv(T1 / 'summary_table.csv').set_index('condition')
    base = summ.loc['base', 'calib_nll']
    for s, cond in ((0.5, 'p2_s50'), (0.75, 'p2_s75')):
        rows.append({'what': f'uniform wanda {s}: sum of isolated block probes / actual calibration nll change',
                     'sum_probes': iso[iso.target == s].delta_nll.sum(), 'actual': summ.loc[cond, 'calib_nll'] - base})
    for b, cond in ((4, 'q2_b4'), (3, 'q2_b3')):
        rows.append({'what': f'uniform awq {b} bits: sum of isolated projection probes / actual calibration nll change',
                     'sum_probes': q_iso[q_iso.bits == b].delta_nll.sum(), 'actual': summ.loc[cond, 'calib_nll'] - base})
    out = pd.DataFrame(rows)
    out['ratio'] = out.get('sum_probes') / out.get('actual')
    out.to_csv(OUT / 't1_sensitivity.csv', index=False)

    #p3 development margins -> pooled nll per token over resampled development sequences, paired by sequence
    rng = np.random.default_rng(SEED)
    dev = pd.read_csv(T1 / 'selection' / 'p3_dev_per_sequence.csv')
    cand = pd.read_csv(T1 / 'selection' / 'p3_candidates.csv')
    rows = []
    for S in (0.5, 0.75):
        c = cand[cand.target == S]
        sel = c[c.selectable].sort_values('dev_nll')
        win, runner = sel.id.iloc[0], sel.id.iloc[1]
        uni = c[~c.selectable].id.iloc[0]
        get = lambda i: dev[dev.id == i].sort_values('seq')
        for other, what in ((runner, 'winner - runner-up'), (uni, 'winner - uniform p2')):
            a, b = get(win), get(other)
            n, x, y = a.n_tokens.to_numpy(), a.nll_sum.to_numpy(), b.nll_sum.to_numpy()
            assert (n == b.n_tokens.to_numpy()).all()
            idx = rng.integers(0, len(n), (R, len(n)))
            d = (x[idx].sum(1) - y[idx].sum(1)) / n[idx].sum(1)
            rows.append({'target': S, 'comparison': what, 'winner': win, 'other': other, 'diff_nll': (x.sum() - y.sum()) / n.sum(),
                         'lo': np.percentile(d, 2.5), 'hi': np.percentile(d, 97.5), 'sequences': len(n)})
    pd.DataFrame(rows).to_csv(OUT / 't1_dev_margins.csv', index=False)


def task3():
    rng = np.random.default_rng(SEED)
    r = pd.concat([pd.DataFrame(read_jsonl(f)) for f in sorted((T3 / 'spec').glob('runs_worker*.jsonl'))])
    tgt = r[r['mode'] == 'target'].set_index(['phase', 'draft', 'gamma', 'rep', 'id'])
    sp = r[(r['mode'] == 'spec') & (r.phase == 'primary')].copy()
    key = list(zip(sp.phase, sp.draft, sp.gamma, sp.rep, sp.id))
    sp['ratio'] = tgt.loc[key, 'total_s'].values / sp.total_s.values
    per = sp.groupby(['draft', 'gamma', 'id']).agg(ratio=('ratio', 'mean'), acc=('accepted', 'sum'), ex=('examined', 'sum'))
    per['acceptance'] = per.acc / per.ex.clip(lower=1)
    rows = []
    pairs = [(d, 'original') for d in ('off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305')]
    pairs += [('on_policy_s6304', 'off_policy_s6304'), ('on_policy_s6305', 'off_policy_s6305')]
    for g in (2, 4):
        for a, b in pairs:
            x, y = per.loc[(a, g)], per.loc[(b, g)]
            ids = x.index.intersection(y.index)
            row = {'gamma': g, 'draft': a, 'minus': b, 'prompts': len(ids),
                   'same_card': (a.endswith('6304') or a == 'original') == (b.endswith('6304') or b == 'original')}
            for m in ('ratio', 'acceptance'):
                row[f'{m}_diff'], row[f'{m}_lo'], row[f'{m}_hi'] = boot(x.loc[ids, m] - y.loc[ids, m], rng)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 't3_draft_pairs.csv', index=False)
    sp.groupby(['gamma', 'rep']).ratio.mean().rename('mean_speed_ratio').reset_index().to_csv(OUT / 't3_order.csv', index=False)

    ds = pd.read_csv(T3 / 'dist_summary.csv')
    exp = ds[(ds.bank == 'teacher_pure') & (ds.workload == 'all') & (ds.pos_bin == 'all')].set_index('draft').expected_acceptance
    ss = pd.read_csv(T3 / 'spec_summary.csv')
    rows = []
    for _, x in ss[(ss.phase == 'primary') & (ss.workload == 'all')].iterrows():
        rows.append({'draft': x.draft, 'gamma': x.gamma, 'expected_acceptance_teacher_pure': exp.get(x.draft),
                     'measured_accepted_per_examined': x.accepted_per_examined})
    pd.DataFrame(rows).to_csv(OUT / 't3_bank_vs_measured.csv', index=False)

    #paired draft differences on the pure teacher bank: token-weighted per-prompt means, then prompts resampled
    m = pd.read_csv(T3 / 'dist' / 'metrics.csv')
    m = m[m.bank == 'teacher_pure']
    per = m.groupby(['draft', 'prompt_id'])[['forward_kl', 'reverse_kl', 'tv', 'expected_acceptance']].mean()
    rows = []
    pairs = [(d, 'original') for d in ('off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305')]
    pairs += [('on_policy_s6304', 'off_policy_s6304'), ('on_policy_s6305', 'off_policy_s6305'),
              ('off_policy_s6304', 'off_policy_s6305'), ('on_policy_s6304', 'on_policy_s6305')]
    for a, b in pairs:
        x, y = per.loc[a], per.loc[b]
        ids = x.index.intersection(y.index)
        row = {'draft': a, 'minus': b, 'prompts': len(ids)}
        for k in ('forward_kl', 'reverse_kl', 'tv', 'expected_acceptance'):
            row[f'{k}_diff'], row[f'{k}_lo'], row[f'{k}_hi'] = boot(x.loc[ids, k] - y.loc[ids, k], rng)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 't3_bank_pairs.csv', index=False)

    #paired standalone accuracy per workload (each prompt = mean correctness over its 2 repetitions)
    acc = {f.stem: pd.DataFrame(read_jsonl(f)) for f in (T3 / 'accuracy').glob('*.jsonl')}
    per = {k: v.groupby(['workload', 'id']).correct.mean() for k, v in acc.items()}
    rows = []
    for a in ('off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305', 'target'):
        for w in ('math', 'short_familiar', 'short_shifted'):
            x, y = per[a].loc[w], per['draft'].loc[w]
            ids = x.index.intersection(y.index)
            d, lo, hi = boot(x.loc[ids].astype(float) - y.loc[ids].astype(float), rng)
            rows.append({'model': a, 'minus': 'original draft', 'workload': w, 'prompts': len(ids),
                         'diff_pp': 100 * d, 'lo_pp': 100 * lo, 'hi_pp': 100 * hi})
    pd.DataFrame(rows).to_csv(OUT / 't3_accuracy_pairs.csv', index=False)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    task1()
    task3()
    print('[report_stats] done')
