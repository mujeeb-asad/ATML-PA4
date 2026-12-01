from __future__ import annotations

import math
import time

import numpy as np
import torch

from common.utils import cuda_sync

#the shared evaluation code every condition goes through -> one scorer for token log-likelihoods (perplexity windows,
#calibration / development nll, hellaswag endings), plus the batch-1 latency and peak-memory protocol


@torch.no_grad()
def score_sequences(model, seqs, starts, batch_size):
    #seqs: token id lists, starts: index of the first scored token in each. returns per sequence the summed log p of
    #tokens start .. end given everything before them (fp32 log-softmax over the full vocabulary), and the count.
    #longest first so a batch pads little, right padding + attention mask, so padding never touches real positions
    device = next(model.parameters()).device
    sums, counts = [0.0] * len(seqs), [0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        mask = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        ids, mask = ids.to(device), mask.to(device)
        padded = bool((mask == 0).any())
        logits = model(input_ids=ids, attention_mask=mask if padded else None).logits #[B, L, V] fp16
        #log p(x_t | x_<t) for t = 1 .. L-1, the logits at t-1 predict token t
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        for r, i in enumerate(idx):
            s, e = starts[i], len(seqs[i])
            sums[i] = float(logp[r, s - 1:e - 1].double().sum())
            counts[i] = e - s
        del logits, logp
    return sums, counts


def mean_nll(model, ids, batch_size):
    #ids [n, 512] -> pooled mean nll over every target token after the first (calibration / development criterion)
    sums, counts = score_sequences(model, ids.tolist(), [1] * len(ids), batch_size)
    return -sum(sums) / sum(counts)


def perplexity(model, windows, batch_size):
    #pooled over the fixed windows -> N scored tokens, mean nll, ppl = exp(mean nll). per-window sums are kept for the
    #window bootstrap
    sums, counts = score_sequences(model, [w['token_ids'] for w in windows], [1] * len(windows), batch_size)
    nll = [-s for s in sums]
    N = sum(counts)
    mean = sum(nll) / N
    per_window = [{'window': j, 'source_row': w['source_row'], 'token_offset': w['token_offset'], 'n': c, 'nll_sum': v}
                  for j, (w, c, v) in enumerate(zip(windows, counts, nll))]
    return {'N': N, 'mean_nll': mean, 'ppl': math.exp(mean)}, per_window


def hellaswag(model, docs, requests, batch_size):
    #per document -> the four endings' summed log-likelihoods, acc = argmax loglik, acc_norm = argmax loglik / number
    #of characters of the ending (lm-eval's acc_norm, characters, not tokens)
    sums, _ = score_sequences(model, [r['ids'] for r in requests], [r['start'] for r in requests], batch_size)
    by_doc = {}
    for r, s in zip(requests, sums):
        by_doc.setdefault(r['order'], {})[r['choice']] = (s, r['cont_tokens'])
    rows = []
    for d in docs:
        ll = [by_doc[d['order']][j][0] for j in range(len(d['choices']))]
        chars = [len(c) for c in d['choices']]
        pred = int(np.argmax(ll))
        pred_norm = int(np.argmax([l / c for l, c in zip(ll, chars)]))
        rows.append({'order': d['order'], 'source_row_index': d['source_row_index'], 'gold': d['gold'], 'loglik': ll,
                     'chars': chars, 'tokens': [by_doc[d['order']][j][1] for j in range(len(d['choices']))],
                     'pred': pred, 'pred_norm': pred_norm, 'correct': int(pred == d['gold']),
                     'correct_norm': int(pred_norm == d['gold'])})
    n = len(rows)
    summary = {'n': n, 'acc': sum(r['correct'] for r in rows) / n, 'acc_norm': sum(r['correct_norm'] for r in rows) / n}
    return summary, rows


def _timed(fn, warmup, reps):
    #warm up the path, then time each repetition between two cuda synchronisations -> milliseconds
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        cuda_sync()
        t0 = time.perf_counter()
        fn()
        cuda_sync()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def _stats(times):
    t = np.array(times)
    return {'mean_ms': float(t.mean()), 'std_ms': float(t.std(ddof=1)) if len(t) > 1 else 0.0,
            'median_ms': float(np.median(t)), 'min_ms': float(t.min()), 'reps': len(t)}


@torch.no_grad()
def latency(model, cfg):
    #batch 1, fixed seeded random prompt ids (the same for every condition), dense fp16 execution through sdpa.
    #prefill = one forward over the prompt that also builds the kv cache. decode = 64 greedy single-token steps on
    #top of a 512-token prefilled cache, the prefill itself not timed. peak = max allocated during the timed reps
    device = next(model.parameters()).device
    g = torch.Generator().manual_seed(cfg['seed'])
    longest = max(cfg['latency_prompt_lengths'] + [cfg['decode_prompt_length']])
    prompt = torch.randint(1000, 100000, (1, longest), generator=g).to(device) #ordinary text-token ids, no specials
    out = {'batch': 1, 'unit': 'ms', 'warmup': cfg['latency_warmup']}
    for L in cfg['latency_prompt_lengths']:
        x = prompt[:, :L]
        torch.cuda.reset_peak_memory_stats()
        times = _timed(lambda: model(input_ids=x, use_cache=True), cfg['latency_warmup'], cfg['latency_reps'])
        out[f'prefill_{L}'] = {**_stats(times), 'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1024 ** 3}

    x = prompt[:, :cfg['decode_prompt_length']]
    times = []
    torch.cuda.reset_peak_memory_stats()
    for rep in range(cfg['latency_warmup'] + cfg['latency_reps']):
        res = model(input_ids=x, use_cache=True)
        cache, tok = res.past_key_values, res.logits[:, -1:].argmax(-1)
        cuda_sync()
        t0 = time.perf_counter()
        for _ in range(cfg['decode_tokens']):
            res = model(input_ids=tok, past_key_values=cache, use_cache=True)
            cache, tok = res.past_key_values, res.logits[:, -1:].argmax(-1)
        cuda_sync()
        if rep >= cfg['latency_warmup']:
            times.append((time.perf_counter() - t0) * 1000)
    out[f'decode_{cfg["decode_tokens"]}'] = {**_stats(times), 'per_token_ms': float(np.mean(times)) / cfg['decode_tokens'],
                                              'prompt_tokens': cfg['decode_prompt_length'],
                                              'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1024 ** 3}
    out['weights_allocated_gb'] = torch.cuda.memory_allocated() / 1024 ** 3
    return out
