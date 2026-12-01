from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common.utils import load_json, load_yaml, read_jsonl, read_jsonl_gz, repo_path, save_json

#task 3 tables from the saved runs (no gpu) ->
#  distill_summary.csv      per (method, seed): updates, skips, presentations, quota cuts, cost breakdown, memory
#  distill_lengths.csv      response lengths and termination per (method, seed, category)
#  dist_summary.csv         token-weighted means of fwd kl, rev kl, tv, greedy agreement, expected acceptance per
#                           (bank, draft, workload, position bin), plus a pooled-over-seeds row per method
#  dist_consistency.csv     target-law check: teacher bank vs exact-speculative bank (original draft's metrics and
#                           response lengths, paired over prompts, bootstrap ci of the difference)
#  disagreements.csv        a fixed set of aligned prefixes (first 4 positions of the first math / familiar / shifted
#                           prompt in the teacher bank) with the target's and every draft's top token
#  spec_summary.csv         per (phase, draft, gamma, workload): acceptance, accepted prefix, target passes per token,
#                           draft passes, eos / truncation, times, tokens / s, memory, paired speed ratio vs target-only
#  spec_ratio_ci.csv        bootstrap ci over prompts of the mean per-prompt speed ratio (target time / spec time)
#  spec_length_bins.csv     the primary benchmark by output-length bin
#  cost_model.csv           c, v_gamma, projected S_gamma at the measured acceptance, measured S_gamma, break-even alpha
#  accuracy_summary.csv     standalone answer quality per model and workload
#  breakeven.csv            upfront distillation cost vs measured saving per request


def boot_mean(x, R, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (R, len(x)))
    return float(x.mean()), *np.percentile(x[idx].mean(1), [2.5, 97.5])


def distill(cfg, res):
    rows, lens = [], []
    for d in sorted((res / 'distill').glob('*_s*')):
        if not (d / 'summary.json').exists():
            continue
        s = load_json(d / 'summary.json')
        rows.append({'method': s['method'], 'seed': s['seed'], 'presentations': s['presentations'], 'updates': s['updates'],
                     'skipped_updates': s['skipped_updates'], 'quota_cut_responses': s['truncated_presentations'],
                     'adapter_params': s['adapter_params'], 'student_params': s['student_params'],
                     **{f'{k}': v for k, v in s['times_s'].items()},
                     'teacher_pool_generation_s': (s['teacher_pool_cost'] or {}).get('generation_s_sum_over_shards'),
                     'peak_allocated_mb': s['peak_allocated_mb'], 'final_kl_per_token': s['final_kl_per_token']})
        pres = pd.DataFrame(read_jsonl(d / 'presentations.jsonl'))
        for cat, g in pres.groupby('category'):
            lens.append({'method': s['method'], 'seed': s['seed'], 'category': cat, 'presentations': len(g),
                         'mean_response_tokens': g.n_response_tokens.mean(), 'eos_fraction': (g.termination == 'eos').mean(),
                         'scored_tokens': int(g.n_teacher_scored.sum()), 'distinct_prompts': g.source_id.nunique()})
    pd.DataFrame(rows).to_csv(res / 'distill_summary.csv', index=False)
    pd.DataFrame(lens).to_csv(res / 'distill_lengths.csv', index=False)


def dist(cfg, res, rng):
    f = res / 'dist' / 'metrics.csv'
    if not f.exists():
        return
    m = pd.read_csv(f)
    m['method'] = m.draft.str.replace(r'_s\d+$', '', regex=True)
    cols = ['forward_kl', 'reverse_kl', 'tv', 'greedy_agree', 'expected_acceptance']
    by = m.groupby(['bank', 'draft', 'workload', 'pos_bin'])[cols].mean().reset_index()
    by['n_prefixes'] = m.groupby(['bank', 'draft', 'workload', 'pos_bin']).size().values
    allw = m.groupby(['bank', 'draft'])[cols].mean().reset_index().assign(workload='all', pos_bin='all')
    allw['n_prefixes'] = m.groupby(['bank', 'draft']).size().values
    pooled = m.groupby(['bank', 'method'])[cols].mean().reset_index().rename(columns={'method': 'draft'}).assign(workload='all', pos_bin='all (seeds pooled)')
    pooled['n_prefixes'] = m.groupby(['bank', 'method']).size().values
    pd.concat([by, allw, pooled]).to_csv(res / 'dist_summary.csv', index=False)
    #target-law consistency -> the original draft's per-prompt means on the teacher bank vs the speculative bank
    out = []
    for teacher in [b for b in ('teacher', 'teacher_pure') if b in set(m.bank)]:
        if 'exact_spec_original_gamma4' not in set(m.bank):
            break
        a = m[(m.bank == teacher) & (m.draft == 'original')].groupby('prompt_id')[cols].mean()
        b = m[(m.bank == 'exact_spec_original_gamma4') & (m.draft == 'original')].groupby('prompt_id')[cols].mean()
        common = a.index.intersection(b.index)
        for c in cols:
            pt, lo, hi = boot_mean(b.loc[common, c] - a.loc[common, c], cfg['bootstrap_resamples'], rng)
            out.append({'teacher_bank': teacher, 'metric': c, 'teacher_bank_mean': a.loc[common, c].mean(),
                        'spec_bank_mean': b.loc[common, c].mean(), 'diff_spec_minus_teacher': pt, 'ci_lo': lo, 'ci_hi': hi,
                        'prompts': len(common)})
        banks = {r: pd.DataFrame(read_jsonl_gz(res / 'banks' / f'{r}.jsonl.gz')).groupby('prompt_id').source_length.first()
                 for r in (teacher, 'exact_spec_original_gamma4')}
        common = banks[teacher].index.intersection(banks['exact_spec_original_gamma4'].index)
        pt, lo, hi = boot_mean(banks['exact_spec_original_gamma4'][common] - banks[teacher][common], cfg['bootstrap_resamples'], rng)
        out.append({'teacher_bank': teacher, 'metric': 'response_length', 'teacher_bank_mean': banks[teacher][common].mean(),
                    'spec_bank_mean': banks['exact_spec_original_gamma4'][common].mean(), 'diff_spec_minus_teacher': pt,
                    'ci_lo': lo, 'ci_hi': hi, 'prompts': len(common)})
    pd.DataFrame(out).to_csv(res / 'dist_consistency.csv', index=False)
    #fixed aligned examples (chosen by position in the file, not by outcome)
    from transformers import AutoTokenizer
    from common.utils import source_revisions
    tok = AutoTokenizer.from_pretrained(cfg['target'], revision=source_revisions()[cfg['target_rev_key']])
    first = next((b for b in ('teacher_pure', 'teacher') if b in set(m.bank)), m.bank.iloc[0])
    t = m[m.bank == first]
    picks = []
    for w in ('math', 'short_familiar', 'short_shifted'):
        sub = t[t.workload == w]
        if len(sub):
            pid = sub.prompt_id.iloc[0]
            picks += [(pid, p) for p in sorted(sub[sub.prompt_id == pid].position.unique())[:4]]
    bank_rows = {(r['prompt_id'], r['position']): r for r in read_jsonl_gz(res / 'banks' / f'{t.bank.iloc[0]}.jsonl.gz')}
    rows = []
    for pid, pos in picks:
        sel = t[(t.prompt_id == pid) & (t.position == pos)]
        base = {'bank': t.bank.iloc[0], 'prompt_id': pid, 'position': pos,
                'prefix_tail': tok.decode(bank_rows[(pid, pos)]['response_prefix_token_ids'][-12:]),
                'target_top': tok.decode([int(sel.target_top.iloc[0])]), 'target_top_p': sel.target_top_p.iloc[0]}
        for r in sel.itertuples():
            base[f'{r.draft}_top'] = tok.decode([int(r.draft_top)])
            base[f'{r.draft}_top_q'] = r.draft_top_q
            base[f'{r.draft}_tv'] = r.tv
        rows.append(base)
    pd.DataFrame(rows).to_csv(res / 'disagreements.csv', index=False)


def spec(cfg, res, rng):
    files = sorted((res / 'spec').glob('runs_worker*.jsonl'))
    if not files:
        return None
    r = pd.concat([pd.DataFrame(read_jsonl(f)) for f in files])
    r['tps'] = r.n_new / r.total_s
    tgt = r[r['mode'] == 'target'].set_index(['phase', 'draft', 'gamma', 'rep', 'id'])
    sp = r[r['mode'] == 'spec'].copy()
    key = list(zip(sp.phase, sp.draft, sp.gamma, sp.rep, sp.id))
    sp['target_total_s'] = tgt.loc[key, 'total_s'].values
    sp['target_n_new'] = tgt.loc[key, 'n_new'].values
    sp['speed_ratio'] = sp.target_total_s / sp.total_s #> 1 -> speculative faster on this prompt / repetition
    sp['len_bin'] = pd.cut(sp.n_new, [0, 16, 32, 64], labels=['1-16', '17-32', '33-64'])
    agg = dict(runs=('id', 'count'), accepted=('accepted', 'sum'), examined=('examined', 'sum'), proposed=('proposed', 'sum'),
               rounds=('rounds', 'sum'), out_tokens=('n_new', 'sum'), target_passes=('target_passes', 'sum'),
               draft_passes=('draft_passes', 'sum'), eos_rate=('eos', 'mean'), truncated_rate=('truncated', 'mean'),
               spec_s=('total_s', 'mean'), target_s=('target_total_s', 'mean'), prefill_s=('t_prefill', 'mean'),
               draft_s=('t_draft', 'mean'), verify_s=('t_verify', 'mean'), accept_s=('t_accept', 'mean'),
               rollback_s=('t_rollback', 'mean'), host_s=('host_s', 'mean'), mean_speed_ratio=('speed_ratio', 'mean'),
               spec_tps=('tps', 'mean'), peak_mb=('peak_allocated_mb', 'max'))
    rows = []
    for keys, g in list(sp.groupby(['phase', 'draft', 'gamma', 'workload'])) + list(sp.assign(workload='all').groupby(['phase', 'draft', 'gamma', 'workload'])):
        a = {k: v for k, v in zip(['phase', 'draft', 'gamma', 'workload'], keys)}
        for name, (col, fn) in agg.items():
            a[name] = getattr(g[col], fn)()
        a['accepted_per_examined'] = a['accepted'] / max(1, a['examined'])
        a['accepted_per_proposed'] = a['accepted'] / max(1, a['proposed'])
        a['mean_accepted_per_round'] = a['accepted'] / max(1, a['rounds'])
        a['target_passes_per_token'] = a['target_passes'] / max(1, a['out_tokens'])
        a['aggregate_speedup'] = a['target_s'] / a['spec_s']
        rows.append(a)
    summ = pd.DataFrame(rows)
    summ.to_csv(res / 'spec_summary.csv', index=False)
    #target-only reference by phase (passes per token = 1 + prefill)
    ci = []
    for (phase, d, g), x in sp.groupby(['phase', 'draft', 'gamma']):
        per_prompt = x.groupby('id').speed_ratio.mean() #the two repetitions averaged per prompt, then over prompts
        pt, lo, hi = boot_mean(per_prompt, cfg['bootstrap_resamples'], rng)
        sums = x.groupby('id')[['accepted', 'examined']].sum()
        acc = sums.accepted / sums.examined.clip(lower=1) #per-prompt acceptance over both repetitions
        apt, alo, ahi = boot_mean(acc, cfg['bootstrap_resamples'], rng)
        ci.append({'phase': phase, 'draft': d, 'gamma': g, 'prompts': len(per_prompt), 'speed_ratio_mean': pt,
                   'speed_ratio_lo': lo, 'speed_ratio_hi': hi, 'acceptance_mean': apt, 'acceptance_lo': alo, 'acceptance_hi': ahi})
    pd.DataFrame(ci).to_csv(res / 'spec_ratio_ci.csv', index=False)
    prim = sp[sp.phase == 'primary']
    prim.groupby(['draft', 'gamma', 'len_bin'], observed=True).agg(runs=('id', 'size'), speed_ratio=('speed_ratio', 'mean'),
        accepted=('accepted', 'sum'), examined=('examined', 'sum')).reset_index().assign(
        acceptance=lambda d: d.accepted / d.examined.clip(lower=1)).to_csv(res / 'spec_length_bins.csv', index=False)
    return summ, sp


def cost_model(cfg, res, summ):
    files = sorted((res / 'spec').glob('step_costs_worker*.csv'))
    if not files or summ is None:
        return
    c = pd.concat([pd.read_csv(f).assign(worker=f.stem[-1]) for f in files])
    rows = []
    prim = summ[(summ.phase == 'primary') & (summ.workload == 'all')]
    for r in prim.itertuples():
        g = r.gamma
        w = c[c.worker.isin(c[c.model == r.draft].worker.unique())] if r.draft in set(c.model) else c
        for L in sorted(w.prompt_tokens.unique()):
            x = w[w.prompt_tokens == L]
            t1 = x[(x.model == 'target') & (x.tokens_fed == 1)].mean_ms.mean()
            tv = x[(x.model == 'target') & (x.tokens_fed == g + 1)].mean_ms.mean()
            dname = r.draft if r.draft in set(x.model) else None
            if dname is None:
                continue
            cc = x[(x.model == dname) & (x.tokens_fed == 1)].mean_ms.mean() / t1
            vg = tv / t1
            alpha = r.accepted_per_examined
            proj = (1 + sum(alpha ** j for j in range(1, g + 1))) / (g * cc + vg)
            grid = np.linspace(0, 1, 100001)
            gain = 1 + sum(grid ** j for j in range(1, g + 1))
            ok = grid[gain > g * cc + vg]
            rows.append({'draft': r.draft, 'gamma': g, 'prompt_tokens': L, 'c': cc, 'v_gamma': vg, 'alpha_measured': alpha,
                         'S_projected': proj, 'S_measured_aggregate': r.aggregate_speedup, 'S_measured_mean_ratio': r.mean_speed_ratio,
                         'break_even_alpha': float(ok[0]) if len(ok) else None, 'break_even_exists': bool(len(ok))})
    pd.DataFrame(rows).to_csv(res / 'cost_model.csv', index=False)


def accuracy(cfg, res):
    files = sorted((res / 'accuracy').glob('*.jsonl'))
    if not files:
        return
    a = pd.concat([pd.DataFrame(read_jsonl(f)) for f in files])
    rows = []
    for (m, w), g in a.groupby(['model', 'workload']):
        row = {'model': m, 'workload': w, 'n': len(g), 'accuracy': g.correct.mean(), 'truncated_rate': g.truncated.mean(),
               'mean_tokens': g.n_tokens.mean()}
        row.update({f'accuracy_rep{k}': x.correct.mean() for k, x in g.groupby('rep')})
        if 'extractable' in g and g.extractable.notna().any():
            row['extractable_rate'] = g.extractable.mean()
        if 'compliant' in g and g.compliant.notna().any():
            row['format_compliance'] = g.compliant.mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(res / 'accuracy_summary.csv', index=False)


def breakeven(cfg, res, sp):
    if sp is None or not (res / 'distill_summary.csv').exists():
        return
    d = pd.read_csv(res / 'distill_summary.csv')
    rows = []
    for r in d.itertuples():
        run = f'{r.method}_s{r.seed}'
        mf = res / 'merge' / f'{run}.json'
        merge_s = load_json(mf)['merge_s'] if mf.exists() else 0.0
        pool_s = r.teacher_pool_generation_s if r.method == 'off_policy' and pd.notna(r.teacher_pool_generation_s) else 0.0
        upfront = r.wall + pool_s + merge_s
        for g, x in sp[(sp.phase == 'primary') & (sp.draft == run)].groupby('gamma'):
            saving = (x.target_total_s - x.total_s).mean() #seconds saved per request (negative -> slower)
            rows.append({'draft': run, 'gamma': g, 'upfront_s': upfront, 'training_wall_s': r.wall, 'teacher_pool_s': pool_s,
                         'merge_s': merge_s, 'saving_per_request_s': saving,
                         'requests_to_break_even': upfront / saving if saving > 0 else None})
    pd.DataFrame(rows).to_csv(res / 'breakeven.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    rng = np.random.default_rng(cfg['seed'])
    distill(cfg, res)
    dist(cfg, res, rng)
    out = spec(cfg, res, rng)
    summ, sp = out if out else (None, None)
    cost_model(cfg, res, summ)
    accuracy(cfg, res)
    breakeven(cfg, res, sp)
    print('[task3 analysis] done')


if __name__ == '__main__':
    main()
