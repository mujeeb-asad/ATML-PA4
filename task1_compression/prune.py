from __future__ import annotations

import torch

from task1_compression.calibrate import INPUT_OF, input_sq_norms, layerwise, output_error
from task1_compression.model import projection

#unstructured per-output-row pruning. for every eligible matrix W [d_out, d_in] each row loses its k lowest-scoring
#weights (k = the row's share of the matrix's zero budget), with
#    magnitude  S_ij = |W_ij|
#    wanda      S_ij = |W_ij| * ||X_j||_2      (X_j = feature j of the projection's input over the calibration tokens)
#and the 2:4 diagnostic keeps the two highest wanda scores in every group of four contiguous input columns of a row.
#the pipeline follows the wanda reference code: one block at a time, the inputs of a block come from the already
#pruned earlier blocks, and all seven projections of a block are scored on inputs captured before any of them is pruned


def magnitude_score(W, sq_norm=None):
    return W.abs().float()


def wanda_score(W, sq_norm):
    return W.abs().float() * sq_norm.sqrt()[None, :]


def row_counts(d_out, zeros):
    #spread a matrix's zero budget over its rows -> every row gets zeros // d_out, the first zeros % d_out get one more
    base, extra = divmod(int(zeros), d_out)
    k = torch.full((d_out,), base, dtype=torch.long)
    k[:extra] += 1
    return k


@torch.no_grad()
def prune_rows(W, score, k):
    #zero, in place, the k[r] lowest-scoring weights of every row r. stable sort -> ties broken by column index
    order = score.argsort(dim=1, stable=True)
    ranks = torch.arange(W.shape[1], device=W.device).expand_as(order)
    drop = torch.zeros_like(W, dtype=torch.bool)
    drop.scatter_(1, order, ranks < k.to(W.device)[:, None])
    W.masked_fill_(drop, 0)
    return drop


@torch.no_grad()
def prune_nm(W, score, n=2, m=4):
    #n:m -> in every group of m contiguous input columns of a row, keep the n highest scores and zero the rest
    d_out, d_in = W.shape
    s = score.view(d_out, d_in // m, m)
    order = s.argsort(dim=-1, stable=True)
    drop = torch.zeros_like(s, dtype=torch.bool)
    drop.scatter_(-1, order[..., :m - n], True)
    drop = drop.view(d_out, d_in)
    W.masked_fill_(drop, 0)
    return drop


def prune_model(model, cfg, ids, method, zeros=None):
    #method: magnitude / wanda / wanda_24. zeros: name -> number of weights to remove from that matrix (ignored for
    #wanda_24, which is exactly 50% by construction). returns one record per eligible matrix
    score_fn = magnitude_score if method == 'magnitude' else wanda_score

    def process(i, layer, X, h, out_dense):
        sq = {k: input_sq_norms(v) for k, v in X.items()}
        recs = []
        for p in cfg['projections']:
            W = projection(layer, p).weight.data
            W0 = W.clone()
            score = score_fn(W, sq[INPUT_OF[p]])
            if method == 'wanda_24':
                drop = prune_nm(W, score)
            else:
                drop = prune_rows(W, score, row_counts(W.shape[0], zeros[f'{i}.{p}']))
            err, ref = output_error(X[INPUT_OF[p]], W0, W, cfg['token_chunk'])
            recs.append({'name': f'{i}.{p}', 'layer': i, 'proj': p, 'numel': W.numel(), 'pruned': int(drop.sum()),
                         'nonzero': int((W != 0).sum()), 'out_err': err, 'out_ref': ref, 'rel_out_err': err / ref})
            del W0, score, drop
        return recs

    return layerwise(model, ids, cfg, process, propagate='compressed')


def uniform_zeros(units, sparsity):
    #units: [(name, numel)] -> the same fraction of every matrix (exact here: s * d_in is an integer for s in
    #{0.25, 0.5, 0.75} and d_in in {1536, 8960}, so every row loses the same count)
    return {n: round(sparsity * numel) for n, numel in units}
