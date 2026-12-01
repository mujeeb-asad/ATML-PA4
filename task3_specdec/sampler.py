from __future__ import annotations

import time

import torch
from transformers import DynamicCache

#exact speculative sampling (leviathan et al.), batch 1, temperature 1, top-p 1. one generic loop drives both the
#markov toy (toy.py) and the real models, through "steppers" that keep a cache of a token prefix:
#    stepper.feed(tokens) -> next-token distributions after each fed token [n, V] (fp32), cache grows by n
#    stepper.crop(n)      -> cache keeps exactly its first n tokens (rollback)
#invariant between rounds -> each cache holds a prefix S[:c] of the committed sequence S with c <= len(S) - 1, so a
#round always starts by feeding S[c:] (at least the last committed token).
#one round with proposal length g = min(gamma, tokens left - 1):
#  1. draft: feed the pending tokens, sample x_1 ~ q_1, feed x_1, sample x_2 ~ q_2, ... x_g (g draft passes)
#  2. target: one pass over the target's pending tokens + x_1 .. x_g -> p_1 .. p_g and p_{g+1}
#  3. for i = 1 .. g: accept x_i with probability min(1, p_i(x_i) / q_i(x_i)); at the first rejection sample the
#     next token from the positive residual [p_i - q_i]_+ / sum and stop; if all g are accepted, sample a bonus
#     token from p_{g+1}. g = 0 (one token left) is a plain target step through the bonus path
#  4. commit x_1 .. x_k and the residual / bonus token (cut at eos or the length cap), then crop both caches back to
#     at most len(S) - 1 committed tokens (rejected proposals leave both caches)
#the returned sequence follows the target distribution exactly; `residual='p'` is the deliberately wrong variant
#(rejection resamples from p instead of the residual) used only as the negative control


def sample(dist, gen):
    return int(torch.multinomial(dist, 1, generator=gen))


def uniform(gen, device):
    return float(torch.rand(1, generator=gen, device=device))


def accept_round(P, Q, xs, gen, residual='exact'):
    #P [g + 1, V] target distributions, Q [g, V] draft distributions, xs the g proposals ->
    #(accepted count k, next token, proposals examined)
    g = len(xs)
    for i in range(g):
        px, qx = float(P[i, xs[i]]), float(Q[i, xs[i]])
        if uniform(gen, P.device) < min(1.0, px / qx): #qx > 0, x_i was sampled from Q[i]
            continue
        if residual == 'exact':
            r = (P[i] - Q[i]).clamp(min=0)
            r = r / r.sum()
        else:
            r = P[i] #negative control only
        return i, sample(r, gen), i + 1
    return g, sample(P[g], gen), g


class HFStepper:
    #a transformers causal lm with its own DynamicCache. positions are physical = logical (no eviction here)
    def __init__(self, model):
        self.model, self.cache, self.len = model, DynamicCache(), 0
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def feed(self, tokens, keep=None):
        out = self.model(input_ids=torch.tensor([tokens], device=self.device), past_key_values=self.cache,
                         use_cache=True, logits_to_keep=keep or 0)
        self.len += len(tokens)
        return torch.softmax(out.logits[0].float(), dim=-1) #temperature 1, top-p 1 -> the full softmax

    def crop(self, n):
        if n < self.len:
            self.cache.crop(n)
            self.len = n


class Timer:
    #phase timers with an optional device synchronisation around each measured phase
    def __init__(self, sync):
        self.sync, self.t = sync, {}

    def __call__(self, name):
        timer = self

        class _ctx:
            def __enter__(self):
                timer.sync()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                timer.sync()
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _ctx()


def speculative(target, draft, prompt, gamma, cap, eos, gen, stop_at_eos=True, residual='exact', sync=lambda: None,
                record=False):
    #target, draft: steppers with empty caches. prompt: token ids. returns (new tokens, stats)
    T = Timer(sync)
    total0 = time.perf_counter()
    S = list(prompt)
    st = {'rounds': 0, 'proposed': 0, 'examined': 0, 'accepted': 0, 'draft_passes': 0, 'target_passes': 0,
          'one_token_rounds': 0, 'full_accept_rounds': 0, 'eos': False, 'truncated': False, 'logp_target': []}
    with T('prefill'):
        if len(prompt) > 1:
            target.feed(prompt[:-1], keep=1)
            draft.feed(prompt[:-1], keep=1)
            st['target_passes'] += 1
            st['draft_passes'] += 1
    n_new, done = 0, False
    while not done and n_new < cap:
        g = min(gamma, cap - n_new - 1)
        xs, qs = [], []
        with T('draft'):
            pending = S[draft.len:]
            for _ in range(g):
                q = draft.feed(pending, keep=1)[-1]
                st['draft_passes'] += 1
                x = sample(q, gen)
                xs.append(x)
                qs.append(q)
                pending = [x]
        with T('verify'):
            P = target.feed(S[target.len:] + xs, keep=g + 1) #p_1 .. p_g and the bonus distribution
            st['target_passes'] += 1
        with T('accept'):
            Q = torch.stack(qs) if qs else None
            k, y, examined = accept_round(P, Q, xs, gen, residual)
        new = xs[:k] + [y]
        st['rounds'] += 1
        st['proposed'] += g
        st['examined'] += examined
        st['accepted'] += k
        st['one_token_rounds'] += int(g == 0)
        st['full_accept_rounds'] += int(g > 0 and k == g)
        for j, tok in enumerate(new):
            S.append(tok)
            n_new += 1
            if record:
                st['logp_target'].append(float(torch.log(P[j, tok])))
            if stop_at_eos and tok in eos:
                st['eos'], done = True, True
                break
            if n_new >= cap:
                break
        with T('rollback'):
            target.crop(len(S) - 1)
            draft.crop(len(S) - 1)
    st['truncated'] = not st['eos'] and n_new >= cap
    st['n_new'] = n_new
    st['times'] = T.t
    st['total_s'] = time.perf_counter() - total0
    st['host_s'] = st['total_s'] - sum(T.t.values())
    return S[len(prompt):], st


def target_only(target, prompt, cap, eos, gen, stop_at_eos=True, sync=lambda: None):
    #plain autoregressive sampling from the target with the same prefill convention and sampling code
    T = Timer(sync)
    total0 = time.perf_counter()
    S = list(prompt)
    with T('prefill'):
        if len(prompt) > 1:
            target.feed(prompt[:-1], keep=1)
    st = {'target_passes': 1 if len(prompt) > 1 else 0, 'eos': False}
    n_new = 0
    with T('decode'):
        while n_new < cap:
            p = target.feed(S[target.len:], keep=1)[-1]
            st['target_passes'] += 1
            tok = sample(p, gen)
            S.append(tok)
            n_new += 1
            if stop_at_eos and tok in eos:
                st['eos'] = True
                break
    st.update({'n_new': n_new, 'truncated': not st['eos'] and n_new >= cap, 'times': T.t,
               'total_s': time.perf_counter() - total0})
    st['host_s'] = st['total_s'] - sum(T.t.values())
    return S[len(prompt):], st
