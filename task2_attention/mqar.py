from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import read_jsonl_gz, repo_path

#part b -> mqar data and the small decoder. only the attention operator changes between methods; embeddings,
#projections, normalisation, mlp and the classification head are the same modules everywhere.
#  data: frozen test (9,216) and development (2,304) files from the course repo; training examples from the supplied
#        generator, make_example('train', K, regime, index), the same index stream for every method and seed
#  task: at each of the K marked query positions, classify which of the 64 value ids (128 .. 191) belongs to the
#        queried key, cross-entropy on those positions only (not next-token language modelling)

sys.path.insert(0, str(repo_path('datasets/scripts')))
from mqar_generator import make_example, validate  # noqa: E402  (staff generator, unchanged)

VALUE_OFFSET, N_CLASSES = 128, 64
REGIMES, KS = ('near', 'far', 'mixed'), (4, 8, 16)
DIST_BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def to_arrays(records):
    #records -> tokens [N, T] int64, query positions / answers / sources / distances [N, K] (all records share K)
    return {'tokens': np.array([r['tokens'] for r in records], dtype=np.int64),
            'qpos': np.array([r['query_positions'] for r in records], dtype=np.int64),
            'answer': np.array([r['answer_ids'] for r in records], dtype=np.int64) - VALUE_OFFSET,
            'source': np.array([r['source_positions'] for r in records], dtype=np.int64),
            'distance': np.array([r['distances'] for r in records], dtype=np.int64)}


def frozen(split):
    #split = 'test' or 'development' -> {(K, regime): arrays}, in file order
    rows = read_jsonl_gz(repo_path(f'datasets/data/mqar/mqar_{split}.jsonl.gz'))
    out = {}
    for K in KS:
        for regime in REGIMES:
            sel = [r for r in rows if r['K'] == K and r['regime'] == regime]
            out[(K, regime)] = to_arrays(sel)
    return out, rows


def check_record(r):
    #the generator's own validate() plus the manual's invariants it does not assert ->
    #no value id outside the value slots, keys only at key slots and query positions, distinct query slots
    validate(r)
    x, K = r['tokens'], r['K']
    vals = {x[2 * j + 1] for j in range(K)}
    keys = {x[2 * j] for j in range(K)}
    q = set(r['query_positions'])
    assert len(vals) == K and len(keys) == K
    for i, t in enumerate(x):
        if 128 <= t < 192:
            assert i < 2 * K and i % 2 == 1, 'value id outside a value slot'
        if 64 <= t < 128:
            assert (i < 2 * K and i % 2 == 0) or i in q, 'key id outside a key slot or query position'
        if i >= 2 * K and i not in q:
            assert 2 <= t < 64, 'non-filler token at a filler position'
    assert [d for d in r['distances']] == [p - s for p, s in zip(r['query_positions'], r['source_positions'])]


def train_stream(K, regime, n):
    #the first n training examples of the deterministic stream, checked as they are made
    recs = [make_example('train', K, regime, i) for i in range(n)]
    for r in recs:
        check_record(r)
    return to_arrays(recs)


#---- attention operators ----

def window_mask(T, W, device):
    #query i may see keys j in [i - W + 1, i]
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (j > i - W)


def dilated_mask(T, step, n, device):
    #query i may see keys j = i - o for o in {0, step, 2 step, ..., (n - 1) step}, j >= 0
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    o = i - j
    return (o >= 0) & (o % step == 0) & (o < step * n)


def head_masks(kind, T, cfg, device):
    #[H, T, T] boolean, True = allowed, or None for plain causal
    H, W = cfg['heads'], cfg['window']
    if kind == 'window':
        return window_mask(T, W, device)[None].expand(H, T, T)
    if kind == 'local_dilated':
        local = window_mask(T, W, device)
        dil = dilated_mask(T, cfg['dilation'], cfg['dilated_positions'], device)
        n_local = cfg['local_heads']
        return torch.stack([local] * n_local + [dil] * (H - n_local))
    return None


def linear_attention(q, k, v, eps):
    #causal elu+1 linear attention via prefix sums -> a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps),
    #S_t = sum_{j<=t} phi(k_j) v_j^T, z_t = sum_{j<=t} phi(k_j). the prefix tensor S [B, H, T, d, d] is materialised
    #(simple and exact, memory grows with T x d^2); a decoder would keep only the running S_t, z_t
    fq, fk = F.elu(q) + 1, F.elu(k) + 1
    S = torch.cumsum(fk.unsqueeze(-1) * v.unsqueeze(-2), dim=2) #[B, H, T, d, d]
    z = torch.cumsum(fk, dim=2) #[B, H, T, d]
    num = (fq.unsqueeze(-2) @ S).squeeze(-2)
    den = (fq * z).sum(-1, keepdim=True) + eps
    return num / den


def topk_attention(q, k, v, k_keep, base_mask=None):
    #post-hoc content selection (test-time control only) -> each query keeps its k_keep highest causal scores
    T, d = q.shape[-2], q.shape[-1]
    s = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    allowed = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    if base_mask is not None:
        allowed = allowed & base_mask
    s = s.masked_fill(~allowed, float('-inf'))
    kk = min(k_keep, T)
    thresh = s.topk(kk, dim=-1).values[..., -1:]
    s = s.masked_fill(s < thresh, float('-inf'))
    return torch.softmax(s, dim=-1) @ v


class Attention(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        d = cfg['d_model']
        self.kind, self.cfg, self.H = kind, cfg, cfg['heads']
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.override = None #test-time control: ('window', W) or ('topk', k); never used in training

    def forward(self, x):
        B, T, D = x.shape
        sh = lambda t: t.view(B, T, self.H, D // self.H).transpose(1, 2) #[B, H, T, dh]
        q, k, v = sh(self.q(x)), sh(self.k(x)), sh(self.v(x))
        if self.override is not None and self.override[0] == 'topk':
            a = topk_attention(q, k, v, self.override[1])
        elif self.override is not None and self.override[0] == 'window':
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, self.override[1], x.device))
        elif self.kind == 'linear':
            a = linear_attention(q, k, v, self.cfg['eps'])
        elif self.kind == 'dense':
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            #window / local_dilated -> an explicit dense boolean mask through sdpa (a correctness implementation:
            #the full T x T score work is still done, the mask only removes positions)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=head_masks(self.kind, T, self.cfg, x.device))
        return self.o(a.transpose(1, 2).reshape(B, T, D))


def sinusoidal(T, d):
    pos = torch.arange(T)[:, None].float()
    i = torch.arange(0, d, 2).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class Block(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        d = cfg['d_model']
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(cfg, kind)
        self.mlp = nn.Sequential(nn.Linear(d, cfg['mlp_mult'] * d), nn.GELU(), nn.Linear(cfg['mlp_mult'] * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x)) #pre-norm
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        d = cfg['d_model']
        self.embed = nn.Embedding(cfg['vocab'], d)
        self.register_buffer('pe', sinusoidal(cfg['T'], d), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg, kind) for _ in range(cfg['layers'])])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CLASSES) #logits over the 64 value ids

    def forward(self, tokens, qpos):
        #tokens [B, T], qpos [B, K] -> logits [B, K, 64] at the query positions only
        x = self.embed(tokens) + self.pe[:tokens.shape[1]]
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        x = x.gather(1, qpos[..., None].expand(-1, -1, x.shape[-1]))
        return self.head(x)

    def set_override(self, override):
        for b in self.blocks:
            b.attn.override = override


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict(model, arr, batch, device):
    #-> correct [N, K] boolean, loss (mean cross-entropy over all query positions)
    model.eval()
    correct, losses = [], []
    for s in range(0, len(arr['tokens']), batch):
        tok = torch.from_numpy(arr['tokens'][s:s + batch]).to(device)
        qp = torch.from_numpy(arr['qpos'][s:s + batch]).to(device)
        ans = torch.from_numpy(arr['answer'][s:s + batch]).to(device)
        logits = model(tok, qp)
        losses.append(F.cross_entropy(logits.reshape(-1, N_CLASSES), ans.reshape(-1), reduction='sum').item())
        correct.append((logits.argmax(-1) == ans).cpu().numpy())
    c = np.concatenate(correct)
    return c, sum(losses) / c.size


def summarise(correct, arr):
    #accuracy over all supervised query positions, plus the four distance bins
    d = arr['distance']
    out = {'acc': float(correct.mean()), 'n_queries': int(correct.size)}
    for lo, hi in DIST_BINS:
        m = (d >= lo) & (d < hi)
        out[f'acc_d{lo}_{hi}'] = float(correct[m].mean()) if m.any() else None
        out[f'n_d{lo}_{hi}'] = int(m.sum())
    return out
