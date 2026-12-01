from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
import torch
from scipy.stats import chisquare

from common.utils import load_yaml, repo_path, save_json
from task3_specdec.sampler import speculative

#step 1 sampler validation on a three-symbol markov chain, through the same speculative() loop as the real models.
#symbols 0, 1, 2 plus a start symbol 3 (the "prompt"). target p and draft q are different markov chains; sequences
#of three generated symbols have an exact joint law p(x1 | start) p(x2 | x1) p(x3 | x2) over 27 outcomes.
#100,000 fixed-seed sequences per configuration, pearson chi-square against that law (26 degrees of freedom):
#the exact sampler must not be rejected at p < 0.01, the variant that resamples from p instead of the positive
#residual must be. extra configurations cover proposal lengths 1 / 2 / 4 (with the final-token truncation that a
#3-token cap forces), a draft equal to the target (every round fully accepted), and an eos symbol

V = 4 #0, 1, 2 and the start symbol 3 (never generated)


class MarkovStepper:
    #next-symbol distribution depends only on the last symbol; the "cache" is just the fed prefix length
    def __init__(self, init, trans):
        self.init, self.trans, self.len = init, trans, 0

    def feed(self, tokens, keep=None):
        rows = [self.init if t == 3 else self.trans[t] for t in tokens]
        self.len += len(tokens)
        out = torch.stack(rows)
        return out[-keep:] if keep else out

    def crop(self, n):
        self.len = min(self.len, n)


def chain(init, trans):
    full = lambda v: torch.tensor(list(v) + [0.0], dtype=torch.float64)
    return full(init), torch.stack([full(r) for r in trans])


def joint(init, trans, length=3):
    #exact probability of every generated sequence of this length
    out = {}
    for s in itertools.product(range(3), repeat=length):
        pr = init[s[0]]
        for a, b in zip(s, s[1:]):
            pr = pr * trans[a][b]
        out[s] = float(pr)
    return out


def run(cfg, gamma, residual, draft_equals_target=False, eos=None, n=None, length=3):
    t = cfg['toy']
    p_init, p_trans = chain(t['target_init'], t['target_trans'])
    q_init, q_trans = chain(t['draft_init'], t['draft_trans'])
    if draft_equals_target:
        q_init, q_trans = p_init, p_trans
    gen = torch.Generator().manual_seed(cfg['seed'])
    n = n or t['samples']
    counts, stats = {}, {'rounds': 0, 'proposed': 0, 'accepted': 0, 'examined': 0, 'one_token_rounds': 0, 'full_accept_rounds': 0}
    for _ in range(n):
        seq, st = speculative(MarkovStepper(p_init, p_trans), MarkovStepper(q_init, q_trans), [3], gamma, length,
                              set() if eos is None else {eos}, gen, residual=residual)
        counts[tuple(seq)] = counts.get(tuple(seq), 0) + 1
        for k in stats:
            stats[k] += st[k]
    return counts, stats, (p_init, p_trans)


def chi2(counts, law, n):
    keys = sorted(law)
    obs = np.array([counts.get(k, 0) for k in keys], dtype=float)
    exp = np.array([law[k] * n for k in keys])
    assert exp.min() >= 10, 'every expected count must be at least 10'
    assert sum(counts.values()) == n and set(counts) <= set(keys)
    return chisquare(obs, exp), obs, exp


def eos_law(init, trans, eos):
    #exact law when generation stops at the eos symbol (sequences of length 1 to 3 ending at eos or at the cap)
    law = {}
    for L in (1, 2, 3):
        for s in itertools.product(range(3), repeat=L):
            if any(x == eos for x in s[:-1]) or (L < 3 and s[-1] != eos):
                continue
            pr = init[s[0]]
            for a, b in zip(s, s[1:]):
                pr = pr * trans[a][b]
            law[s] = float(pr)
    return law


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'sampler_checks'
    out.mkdir(parents=True, exist_ok=True)
    n = cfg['toy']['samples']
    rows, joint_rows = [], []
    #(name, gamma, residual, draft = target, sequence length). the first two rows are the manual's required pair;
    #gamma 4 on length-4 sequences exercises full 4-token proposals and the cap cutting the last round short
    configs = [('exact, gamma 2', 2, 'exact', False, 3), ('wrong residual (p), gamma 2', 2, 'p', False, 3),
               ('exact, gamma 1', 1, 'exact', False, 3), ('exact, gamma 4, length 4', 4, 'exact', False, 4),
               ('wrong residual (p), gamma 4, length 4', 4, 'p', False, 4), ('exact, draft = target, gamma 2', 2, 'exact', True, 3)]
    for name, g, res, same, length in configs:
        counts, st, (pi, pt) = run(cfg, g, res, same, length=length)
        law = joint(pi, pt, length)
        (stat, pval), obs, exp = chi2(counts, law, n)
        rows.append({'config': name, 'length': length, 'gamma': g, 'residual': res, 'samples': n, 'chi2': float(stat), 'df': len(law) - 1,
                     'p_value': float(pval), 'rejected_at_0.01': bool(pval < 0.01), 'min_expected': float(exp.min()),
                     'acceptance_rate': st['accepted'] / max(1, st['examined']), **st})
        for k, o, e in zip(sorted(law), obs, exp):
            joint_rows.append({'config': name, 'sequence': '-'.join(map(str, k)), 'target_prob': law[k], 'empirical_freq': o / n,
                               'expected_count': e, 'observed_count': o})
        print(f'[toy] {name}: chi2 {stat:.1f}, p {pval:.4g}', flush=True)
    #eos -> symbol 2 ends a sequence; the exact law over stopped sequences is computed and tested the same way
    counts, st, (pi, pt) = run(cfg, 2, 'exact', eos=2)
    law = eos_law(pi.tolist(), pt.tolist(), 2)
    keys = sorted(law)
    obs = np.array([counts.get(k, 0) for k in keys], float)
    exp = np.array([law[k] * n for k in keys])
    stat, pval = chisquare(obs, exp)
    rows.append({'config': 'exact, gamma 2, symbol 2 = eos', 'length': 3, 'gamma': 2, 'residual': 'exact', 'samples': n, 'chi2': float(stat),
                 'df': len(law) - 1, 'p_value': float(pval), 'rejected_at_0.01': bool(pval < 0.01),
                 'min_expected': float(exp.min()), 'acceptance_rate': st['accepted'] / max(1, st['examined']), **st})
    print(f'[toy] eos: chi2 {stat:.1f}, p {pval:.4g}', flush=True)
    pd.DataFrame(rows).to_csv(out / 'toy_chi2.csv', index=False)
    pd.DataFrame(joint_rows).to_csv(out / 'toy_joint.csv', index=False)
    ok = rows[0]['rejected_at_0.01'] is False and rows[1]['rejected_at_0.01'] is True
    save_json(out / 'toy_summary.json', {'required_pass': ok, 'seed': cfg['seed'], 'samples': n,
                                         'target': {'init': cfg['toy']['target_init'], 'trans': cfg['toy']['target_trans']},
                                         'draft': {'init': cfg['toy']['draft_init'], 'trans': cfg['toy']['draft_trans']}})
    print('[toy] required checks pass' if ok else '[toy] REQUIRED CHECK FAILED')


if __name__ == '__main__':
    main()
