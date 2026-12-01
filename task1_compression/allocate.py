from __future__ import annotations

import numpy as np

#allocation rules -> turn per-unit sensitivities into a constrained allocation
#  p3: unit = block. u_l = minmax(sens_l) in [0, 1] (higher = more sensitive = pruned less), then one of two rules,
#      each mean-centred to S ->
#        linear (owl's rule):  s_l = S - lambda * (2 u_l - 1)           additive, the spread is 2 lambda at any S
#        temperature:          1 - s_l = (1 - S) exp(u_l / T) / mean_k exp(u_k / T)
#                              the kept fraction grows exponentially with u, lower T = sharper; multiplicative in the
#                              kept fraction, so for evenly spread u the spread is about (1 - S) / T
#      then clipped to [0.10, 0.85], one common shift found by bisection so the eligible zeros sum to S * N, then
#      rounded to whole weights with the leftover spread one weight at a time, so the total equals the uniform p1 / p2
#      count exactly. both rules read the same u, so they differ only in the mapping
#  q3: unit = projection, bits in {2, 3, 4, 8}. minimise sum_u sens_u(b_u) subject to sum_u bytes_u(b_u) <= budget
#      (a multiple-choice knapsack) -> lagrangian sweep (each unit picks argmin sens + mu * bytes, bisection on mu
#      for the cheapest mu that fits), then greedy upgrades with the best sensitivity drop per extra byte that still fit


def p3_sparsities(sens, S, rule, param, bounds, block_numel):
    x = np.asarray(sens, dtype=float)
    span = x.max() - x.min()
    norm = (x - x.min()) / span if span > 0 else np.zeros_like(x)
    if rule == 'linear':
        s = S - param * (2 * norm - 1)
        s = s - s.mean() + S
    elif rule == 'temperature':
        e = np.exp(norm / param)
        s = 1 - (1 - S) * e / e.mean()
    else:
        raise ValueError(rule)
    lo, hi = bounds
    w = np.asarray(block_numel, dtype=float)
    target = S * w.sum()

    def zeros(d):
        return (np.clip(s + d, lo, hi) * w).sum()

    a, b = -1.0, 1.0 #zeros(d) is non-decreasing in d -> bisection on the shift
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if zeros(m) < target else (a, m)
    return np.clip(s + (a + b) / 2, lo, hi)


def exact_zero_counts(block_sparsity, units, target_zeros, bounds):
    #units: [(name, layer, numel)]. per matrix zeros = round(s_layer * numel), then the leftover (a few weights) is
    #added or removed one weight per matrix, largest matrices first, only in blocks strictly inside the bounds
    z = {n: int(round(block_sparsity[l] * k)) for n, l, k in units}
    left = int(target_zeros) - sum(z.values())
    lo, hi = bounds
    free = [(n, l, k) for n, l, k in sorted(units, key=lambda u: -u[2]) if lo < block_sparsity[l] < hi]
    step = 1 if left > 0 else -1
    j = 0
    while left != 0:
        n = free[j % len(free)][0]
        z[n] += step
        left -= step
        j += 1
    assert sum(z.values()) == target_zeros
    return z


def q3_bits(sens, nbytes, budget, bits):
    #sens / nbytes: name -> {b: value}. returns name -> b with sum of bytes <= budget
    names = list(sens)

    def pick(mu):
        return {n: min(bits, key=lambda b: (sens[n][b] + mu * nbytes[n][b], -b)) for n in names}

    def total(choice):
        return sum(nbytes[n][choice[n]] for n in names)

    lo, hi = 0.0, 1.0
    while total(pick(hi)) > budget: #grow mu until the cheapest choice fits (all-lowest-bits always fits here)
        hi *= 10
        assert hi < 1e30, 'budget below the all-lowest-bits size'
    if total(pick(lo)) <= budget:
        choice = pick(lo)
    else:
        for _ in range(200):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if total(pick(m)) > budget else (lo, m)
        choice = pick(hi)
    #greedy fill of the leftover bytes
    left = budget - total(choice)
    while True:
        best, best_gain = None, 0.0
        for n in names:
            for b in bits:
                extra = nbytes[n][b] - nbytes[n][choice[n]]
                gain = sens[n][choice[n]] - sens[n][b]
                if b > choice[n] and extra <= left and gain > 0 and gain / extra > best_gain:
                    best, best_gain = (n, b, extra), gain / extra
        if best is None:
            break
        choice[best[0]] = best[1]
        left -= best[2]
    assert total(choice) <= budget
    return choice
