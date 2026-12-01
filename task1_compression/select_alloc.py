from __future__ import annotations

import argparse
import shutil

import pandas as pd

from common.utils import env_info, load_json, load_yaml, repo_path, save_json, set_seed, wall_timer
from task1_compression.allocate import exact_zero_counts, p3_sparsities, q3_bits
from task1_compression.data import token_block
from task1_compression.evaluate import mean_nll, score_sequences
from task1_compression.model import eligible, load_model, restore, snapshot
from task1_compression.prune import prune_model, uniform_zeros
from task1_compression.quantize import packed_bytes, quantize_model

#candidate selection for p3 and q3 on the 32-sequence c4 development manifest, before any held-out evaluation.
#the candidate set, the design and the criterion (lowest development nll of the actually compressed model) are fixed
#in configs/task1.yaml. every candidate is built exactly as its final condition would be (same pipeline, calibration
#data and quantizer). the uniform p2 / q2 model at the same budget is scored on the same development set as a
#reference, never selectable
#  p3 -> 2 sensitivity measures x 2 allocation rules, each rule with its own strength grid. design 'sequential' ->
#        stage 1 = both measures under the linear rule, per target the measure whose best lambda has the lower
#        development nll wins; stage 2 = that measure under the temperature rule (3 of the 4 cells).
#        design 'factorial' -> all 4 cells
#  q3 -> each measure under the knapsack rule, at each budget
#every scored candidate is cached by its id (the csv rows, the allocation json, the per-sequence development nll), so
#a rerun, a later stage or a switch to the factorial design only scores the cells not yet there.
#selected.json is written once, by the last step, and nothing here runs after it exists -> the choice is frozen
#before the first held-out number


class Store:
    #one candidate table on disk -> rows (csv), allocations (json), per-sequence development nll (csv)
    def __init__(self, out, part):
        self.paths = (out / f'{part}_candidates.csv', out / f'{part}_allocations.json', out / f'{part}_dev_per_sequence.csv')
        self.rows = pd.read_csv(self.paths[0]).to_dict('records') if self.paths[0].exists() else []
        self.alloc = load_json(self.paths[1]) if self.paths[1].exists() else {}
        self.seq = pd.read_csv(self.paths[2]).to_dict('records') if self.paths[2].exists() else []

    def has(self, cid):
        return any(r['id'] == cid for r in self.rows)

    def add(self, row, alloc, per_seq):
        #written after every candidate, so a crash loses at most the one in progress
        self.rows.append(row)
        self.alloc[row['id']] = alloc
        self.seq += per_seq
        pd.DataFrame(self.rows).to_csv(self.paths[0], index=False)
        save_json(self.paths[1], self.alloc)
        pd.DataFrame(self.seq).to_csv(self.paths[2], index=False)


class Bench:
    #the model, its unchanged weights and the two token sets, loaded once
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = load_model(cfg)
        self.snap = snapshot(self.model)
        self.calib, _ = token_block(cfg, 'calibration')
        self.dev, self.dev_rows = token_block(cfg, 'development')
        self.units = [(n, i, m.weight.numel()) for n, i, _, m in eligible(self.model, cfg)]
        self.shapes = {n: tuple(m.weight.shape) for n, _, _, m in eligible(self.model, cfg)}
        n_layers = self.model.config.num_hidden_layers
        self.block_numel = [sum(k for _, l, k in self.units if l == i) for i in range(n_layers)]

    def score(self, cid):
        #pooled development nll (the criterion), its per-sequence parts (for a paired bootstrap between candidates),
        #and the calibration nll (to compare the calibration and development criteria)
        sums, counts = score_sequences(self.model, self.dev.tolist(), [1] * len(self.dev), self.cfg['nll_batch'])
        per_seq = [{'id': cid, 'seq': j, 'source_row': r, 'nll_sum': -s, 'n_tokens': c}
                   for j, (r, s, c) in enumerate(zip(self.dev_rows, sums, counts))]
        return {'dev_nll': -sum(sums) / sum(counts), 'calib_nll': mean_nll(self.model, self.calib, self.cfg['nll_batch'])}, per_seq


def p3_sensitivity(sens_dir, S):
    bi = pd.read_csv(sens_dir / 'block_influence.csv').sort_values('layer')
    iso = pd.read_csv(sens_dir / 'p3_isolated_loss.csv')
    return {'block_influence': bi['block_influence'].tolist(),
            'isolated_loss': iso[iso.target == S].sort_values('layer')['delta_nll'].tolist()}


def run_p3(bench, cfg, sens_dir, store):
    pc = cfg['p3']
    units = [(n, k) for n, _, k in bench.units]
    winners = {}

    def candidate(S, measure, rule, param, stage):
        cid = f'p3_s{int(S * 100)}|{measure}|{rule}|{param}'
        if store.has(cid):
            return
        t = wall_timer()
        restore(bench.model, bench.snap)
        target_zeros = sum(uniform_zeros(units, S).values())
        if rule == 'uniform':
            zeros, s = uniform_zeros(units, S), [S] * len(bench.block_numel)
        else:
            s = p3_sparsities(p3_sensitivity(sens_dir, S)[measure], S, rule, param, pc['bounds'], bench.block_numel)
            zeros = exact_zero_counts(s, bench.units, target_zeros, pc['bounds'])
        prune_model(bench.model, cfg, bench.calib, 'wanda', zeros)
        compress_s = t()
        scores, per_seq = bench.score(cid)
        s = [float(x) for x in s]
        row = {'id': cid, 'target': S, 'stage': stage, 'measure': measure, 'rule': rule, 'param': param,
               **scores, 'selectable': rule != 'uniform', 'spread': max(s) - min(s),
               'n_at_bounds': sum(x <= pc['bounds'][0] + 1e-9 or x >= pc['bounds'][1] - 1e-9 for x in s),
               'zeros_total': sum(zeros.values()), 'zeros_target': target_zeros,
               'compress_s': compress_s, 'score_s': t() - compress_s}
        assert row['zeros_total'] == target_zeros
        store.add(row, {'block_sparsity': s, 'zeros': zeros}, per_seq)
        print(f'[select] {cid}: dev nll {row["dev_nll"]:.5f} spread {row["spread"]:.3f} ({t():.0f} s)', flush=True)

    for S in pc['targets']:
        candidate(S, 'uniform (p2 reference)', 'uniform', 0, 'reference')
        first = ['linear', 'temperature'] if pc['design'] == 'factorial' else ['linear']
        for rule in first:
            for measure in pc['measures']:
                for param in pc['rules'][rule]:
                    candidate(S, measure, rule, param, 'factorial' if pc['design'] == 'factorial' else 1)
        if pc['design'] == 'sequential':
            #stage 1 winner -> the measure with the lowest development nll at its best lambda
            lin = [r for r in store.rows if r['target'] == S and r['rule'] == 'linear' and r['measure'] in pc['measures']]
            winners[S] = min(lin, key=lambda r: r['dev_nll'])['measure']
            print(f'[select] p3 S={S} stage 1 winner: {winners[S]}', flush=True)
            for param in pc['rules']['temperature']:
                candidate(S, winners[S], 'temperature', param, 2)
    return winners


def run_q3(bench, cfg, sens_dir, store):
    iso_q = pd.read_csv(sens_dir / 'q3_isolated_loss.csv')
    err_q = pd.read_csv(sens_dir / 'q3_output_error.csv')
    bits = cfg['q3']['bits']
    names = [n for n, _, _ in bench.units]
    nbytes = {n: {b: packed_bytes(bench.shapes[n], b, cfg) for b in bits} for n in names}
    sens = {'isolated_loss': {n: {} for n in names}, 'output_error': {n: {} for n in names}}
    for r in iso_q.itertuples():
        sens['isolated_loss'][r.name][r.bits] = r.delta_nll
    for r in err_q.itertuples():
        sens['output_error'][r.name][r.bits] = r.rel_out_err
    for B in cfg['q3']['budgets']:
        budget = sum(nbytes[n][B] for n in names) #q2 uniform-B eligible packed bytes (the rest is identical)
        for measure in ['uniform (q2 reference)'] + cfg['q3']['measures']:
            cid = f'q3_b{B}|{measure}'
            if store.has(cid):
                continue
            t = wall_timer()
            choice = {n: B for n in names} if measure.startswith('uniform') else q3_bits(sens[measure], nbytes, budget, bits)
            restore(bench.model, bench.snap)
            quantize_model(bench.model, cfg, bench.calib, choice, awq=True)
            compress_s = t()
            scores, per_seq = bench.score(cid)
            used = sum(nbytes[n][choice[n]] for n in choice)
            row = {'id': cid, 'budget_bits': B, 'measure': measure, **scores, 'selectable': not measure.startswith('uniform'),
                   'eligible_bytes': used, 'budget_bytes': budget,
                   **{f'n_{b}bit': sum(1 for v in choice.values() if v == b) for b in bits},
                   'compress_s': compress_s, 'score_s': t() - compress_s}
            assert used <= budget
            store.add(row, {'bits': choice}, per_seq)
            print(f'[select] {cid}: dev nll {row["dev_nll"]:.5f} bytes {used}/{budget} ({t():.0f} s)', flush=True)


def finalize(cfg, out, p3, q3, config_path):
    #lowest development nll over every scored, selectable candidate inside the configured set
    pc, selected = cfg['p3'], {}
    for S in pc['targets']:
        cands = [r for r in p3.rows if r['target'] == S and r['selectable'] and r['measure'] in pc['measures']
                 and r['rule'] in pc['rules'] and r['param'] in pc['rules'][r['rule']]]
        best = min(cands, key=lambda r: r['dev_nll'])
        selected[f'p3_s{int(S * 100)}'] = {'measure': best['measure'], 'rule': best['rule'], 'param': best['param'],
                                          'dev_nll': best['dev_nll'], 'candidate': best['id'], **p3.alloc[best['id']]}
    for B in cfg['q3']['budgets']:
        cands = [r for r in q3.rows if r['budget_bits'] == B and r['selectable'] and r['measure'] in cfg['q3']['measures']]
        best = min(cands, key=lambda r: r['dev_nll'])
        selected[f'q3_b{B}'] = {'measure': best['measure'], 'dev_nll': best['dev_nll'], 'eligible_bytes': best['eligible_bytes'],
                                'budget_bytes': best['budget_bytes'], 'candidate': best['id'], **q3.alloc[best['id']]}
    save_json(out / 'selected.json', selected)
    shutil.copy(repo_path(config_path), out / 'config_at_freeze.yaml') #the candidate set and criterion the choice was made under
    print('[select] frozen', {k: v['candidate'] for k, v in selected.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    ap.add_argument('--part', default='all', choices=['p3', 'q3', 'all']) #all = p3, q3, then freeze selected.json
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    sens_dir, out = res / 'sensitivity', res / 'selection'
    if (out / 'selected.json').exists():
        print('[select] selection is frozen (selected.json exists)')
        return
    assert (sens_dir / 'done.json').exists() and (sens_dir / 'block_influence.csv').exists(), 'run task1_compression.sensitivity first'
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    #a single part (p3 / q3 in their own containers) keeps its own meta file, so two parts can run at once. 'all'
    #folds the part files into selection_meta.json
    meta_path = out / ('selection_meta.json' if args.part == 'all' else f'selection_meta_{args.part}.json')
    meta = load_json(meta_path) if meta_path.exists() else {'criterion': 'lowest development nll (32 x 512 c4 train development manifest)',
                                                             'timing_s': {}, 'env': []}
    if args.part == 'all':
        for part in ('p3', 'q3'):
            f = out / f'selection_meta_{part}.json'
            if f.exists():
                m = load_json(f)
                for k, v in m['timing_s'].items():
                    meta['timing_s'][k] = meta['timing_s'].get(k, 0) + v
                meta['env'] += m['env']
                meta.update({k: v for k, v in m.items() if k.startswith('p3_')})
                f.unlink()
    bench = Bench(cfg)
    meta['development_rows'] = bench.dev_rows
    meta['env'].append(env_info())
    p3, q3 = Store(out, 'p3'), Store(out, 'q3')
    if args.part in ('p3', 'all'):
        t = wall_timer()
        meta['p3_design'] = cfg['p3']['design']
        meta['p3_stage1_winners'] = {str(k): v for k, v in run_p3(bench, cfg, sens_dir, p3).items()}
        meta['timing_s']['p3_selection_s'] = meta['timing_s'].get('p3_selection_s', 0) + t()
    if args.part in ('q3', 'all'):
        t = wall_timer()
        run_q3(bench, cfg, sens_dir, q3)
        meta['timing_s']['q3_selection_s'] = meta['timing_s'].get('q3_selection_s', 0) + t()
    save_json(meta_path, meta)
    if args.part == 'all':
        finalize(cfg, out, p3, q3, args.config)


if __name__ == '__main__':
    main()
