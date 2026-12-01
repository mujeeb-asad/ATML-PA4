from __future__ import annotations

import math

import torch
import torch.nn.functional as F

#part a's three exact causal attention operators over q, k, v [B, H, L, d] ->
#  dense  -> explicit L x L scores in the input dtype, causal mask, max-subtracted softmax, then @ v
#  tiled  -> online softmax over (query tile x key tile) blocks, only one Bq x Bk score tile alive at a time in the
#            forward pass, fp32 running max m / normaliser l / accumulator o (as flashattention keeps them), key tiles
#            entirely above the diagonal skipped. plain python loops + autograd -> the backward stores every tile's
#            intermediates, so it is a correct reference of the algorithm, not a fused or memory-saving kernel
#  sdpa   -> torch.nn.functional.scaled_dot_product_attention, whichever backend pytorch dispatches (or a forced one)
#key_mask [B, L] (True = key may be attended) is only used by the all-masked-row edge case. convention for a row with
#no allowed key -> output 0 (dense and tiled), sdpa's own behaviour is recorded as it is


def causal_allowed(L, device, key_mask=None):
    allowed = torch.ones(L, L, dtype=torch.bool, device=device).tril() #query i may see keys j <= i
    if key_mask is not None:
        allowed = allowed[None, None] & key_mask[:, None, None, :]
    return allowed


def dense_attention(q, k, v, key_mask=None):
    L = q.shape[-2]
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1]) #[B, H, L, L], the full score matrix
    s = s.masked_fill(~causal_allowed(L, q.device, key_mask), float('-inf'))
    m = s.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m)) #a fully masked row -> shift 0, exp(-inf) = 0, no nan
    p = torch.exp(s - m)
    denom = p.sum(dim=-1, keepdim=True)
    p = p / torch.where(denom > 0, denom, torch.ones_like(denom)) #fully masked row -> all-zero weights -> output 0
    return p @ v


def tiled_attention(q, k, v, tile_q=128, tile_k=128, key_mask=None):
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    outs = []
    for qs in range(0, L, tile_q):
        qe = min(qs + tile_q, L)
        qt = q[:, :, qs:qe].float() * scale
        rows = torch.arange(qs, qe, device=q.device)[:, None]
        m = torch.full((B, H, qe - qs, 1), float('-inf'), device=q.device) #running max
        l = torch.zeros(B, H, qe - qs, 1, device=q.device) #running normaliser
        o = torch.zeros(B, H, qe - qs, d, device=q.device) #running unnormalised output
        for ks in range(0, qe, tile_k): #key tiles starting after the last query row are never needed (causal)
            ke = min(ks + tile_k, L)
            s = qt @ k[:, :, ks:ke].float().transpose(-2, -1) #[B, H, tile_q, tile_k], one score tile
            allowed = torch.arange(ks, ke, device=q.device)[None, :] <= rows #causal inside a diagonal tile
            if key_mask is not None:
                allowed = allowed[None, None] & key_mask[:, None, None, ks:ke]
            s = s.masked_fill(~allowed, float('-inf'))
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            shift = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new)) #rows with nothing seen yet
            alpha = torch.exp(m - shift) #rescales what was accumulated under the old max (exp(-inf) = 0 at the start)
            p = torch.exp(s - shift)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            o = alpha * o + p @ v[:, :, ks:ke].float()
            m = m_new
        outs.append((o / torch.where(l > 0, l, torch.ones_like(l))).to(q.dtype))
    return torch.cat(outs, dim=2)


def sdpa_attention(q, k, v, key_mask=None):
    if key_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_allowed(q.shape[-2], q.device, key_mask))


SDPA_BACKENDS = ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'CUDNN_ATTENTION', 'MATH']


def forced(backend):
    #context manager that allows only one sdpa backend (raises inside if that backend cannot run the call)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(getattr(SDPBackend, backend))


def dispatched_backend(fn, *args):
    #which kernel actually ran -> cuda kernel names from the profiler, matched to a backend family
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(*args)
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if e.device_type.name == 'CUDA' or 'cuda' in str(e.device_type).lower()]
    low = ' '.join(names).lower()
    if 'flash' in low and 'cudnn' not in low:
        family = 'FLASH_ATTENTION'
    elif 'cudnn' in low:
        family = 'CUDNN_ATTENTION'
    elif 'fmha' in low or 'efficient' in low or 'cutlass' in low:
        family = 'EFFICIENT_ATTENTION'
    else:
        family = 'MATH (unfused matmul + softmax kernels)'
    return family, sorted(set(names))[:12]
