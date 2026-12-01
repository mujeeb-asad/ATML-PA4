from __future__ import annotations

import math

import torch
from transformers import DynamicCache

from task1_compression.quantize import pack, unpack

#part c cache formats and their byte accounting. the cache is a transformers DynamicCache whose per-layer key / value
#tensors [B, Hkv, L, dh] hold what attention reads: fp16 originals, or the dequantized reconstruction of the stored
#low-bit codes (ordinary sdpa runs on fp16). stored bytes are counted from the actual packed buffers and metadata.
#
#quantizer (every layout and width) -> groups of 64 elements, asymmetric min/max, fp16 scale and fp16 offset per group
#(4 metadata bytes), codes q = clip(round((x - offset) / scale), 0, 2^b - 1), x_hat = q * scale + offset. the offset is
#the group minimum stored in fp16 (no integer zero-point). codes bit-packed little-endian, 64 b / 8 bytes per group
#  channel layout (kivi-style) -> keys grouped along 64 consecutive tokens for each (head, channel); values grouped
#                                 along the feature axis (64 of the 128 channels) for each (head, token)
#  token layout                -> keys and values both grouped along the feature axis for each (head, token)
#both layouts compress only complete 64-token blocks; the trailing L mod 64 tokens stay fp16, and new tokens join that
#fp16 residual until it holds 64, then that block is quantized (same rule for both layouts)

GROUP = 64
SCALE_FLOOR = 6.104e-5 #smallest normal fp16, keeps a constant group's stored scale from rounding to 0


def channels(model_cfg):
    #2 n_layers H_kv d_h -> the number of stored key + value channels the manual's byte formula counts
    hd = model_cfg.hidden_size // model_cfg.num_attention_heads
    return 2 * model_cfg.num_hidden_layers * model_cfg.num_key_value_heads * hd


def bytes_quant(L, bits, C):
    #manual's M_b(L) -> per channel: floor(L / 64) groups of (64 b / 8 + 4) bytes + 2 bytes per trailing fp16 token
    return C * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))


def bytes_fp16(L, C):
    return C * 2 * L


def mask_bytes(L):
    #one retention bitmask over the L context positions, shared by every layer and head
    return math.ceil(L / 8)


def eviction_keep(L, C, budget):
    #largest number of fp16 positions whose bytes (k and v of every layer + the bitmask) fit the budget
    return min(L, (budget - mask_bytes(L)) // (2 * C))


def bytes_hybrid(m, L, C, low_bits):
    R = L - m #positions not kept in fp16 -> complete groups at low_bits, the remainder fp16
    return C * (2 * m + (R // GROUP) * (GROUP * low_bits // 8 + 4) + 2 * (R % GROUP)) + mask_bytes(L)


def hybrid_keep(L, C, budget, low_bits, minimum):
    #largest m >= minimum whose hybrid bytes fit; bytes are not monotone in m (the fp16 remainder of the low set),
    #so every m is checked
    best = None
    for m in range(minimum, L + 1):
        if bytes_hybrid(m, L, C, low_bits) <= budget:
            best = m
    return best


@torch.no_grad()
def quant_groups(x, bits):
    #x [..., 64] -> codes uint8, scale fp16, offset fp16 [...], reconstruction (x dtype)
    xf = x.float()
    mn, mx = xf.amin(-1), xf.amax(-1)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).clamp(min=SCALE_FLOOR).half()
    offset = mn.half()
    s, o = scale.float()[..., None], offset.float()[..., None]
    q = torch.clamp(torch.round((xf - o) / s), 0, qmax)
    return q.to(torch.uint8), scale, offset, (q * s + o).to(x.dtype)


def _group_view(x, along):
    #x [B, H, n, D] (n a multiple of 64) -> grouped [..., 64] view and a function that puts a grouped tensor back
    B, H, n, D = x.shape
    if along == 'token': #groups run over 64 consecutive tokens for each channel
        g = x.view(B, H, n // GROUP, GROUP, D).transpose(-1, -2) #[B, H, n/64, D, 64]
        return g, lambda y: y.transpose(-1, -2).reshape(B, H, n, D)
    g = x.view(B, H, n, D // GROUP, GROUP) #'feature': groups over 64 channels of one token
    return g, lambda y: y.reshape(B, H, n, D)


@torch.no_grad()
def quantize_block(K, V, bits, layout, keep_buffers=False):
    #K, V [B, H, n, D] fp16, n a multiple of 64 -> reconstructions and the actual stored bytes
    out, nbytes, buffers = [], 0, []
    for x, along in ((K, 'token' if layout == 'channel' else 'feature'), (V, 'feature')):
        g, back = _group_view(x, along)
        q, scale, offset, rec = quant_groups(g, bits)
        packed = pack(q, bits)
        nbytes += packed.numel() + scale.numel() * 2 + offset.numel() * 2
        if keep_buffers:
            buffers.append((packed, scale, offset, q.shape))
        out.append(back(rec))
    return out[0], out[1], nbytes, buffers


@torch.no_grad()
def dequantize_block(buffers, bits, layout, shape):
    #the reverse path from stored buffers -> fp16 K, V (used by the encode / decode benchmark)
    recs = []
    for (packed, scale, offset, qshape), along in zip(buffers, ('token' if layout == 'channel' else 'feature', 'feature')):
        q = unpack(packed, bits, math.prod(qshape)).view(qshape).float()
        rec = (q * scale.float()[..., None] + offset.float()[..., None]).half()
        B, H, n, D = shape
        recs.append(rec.transpose(-1, -2).reshape(B, H, n, D) if along == 'token' else rec.reshape(B, H, n, D))
    return recs


def clone_prefix(cache, L):
    #a new DynamicCache holding copies of the first L positions of every layer
    new = DynamicCache()
    for i, layer in enumerate(cache.layers):
        new.update(layer.keys[:, :, :L].clone(), layer.values[:, :, :L].clone(), i)
    return new


def clone_cache(cache):
    return clone_prefix(cache, cache.get_seq_length())


def select_positions(cache, keep_idx):
    #eviction -> keep only these positions (sorted) in every layer; the stored keys already carry their original
    #rotary positions, so nothing is re-rotated
    idx = torch.as_tensor(sorted(keep_idx), device=cache.layers[0].keys.device)
    for layer in cache.layers:
        layer.keys = layer.keys.index_select(2, idx)
        layer.values = layer.values.index_select(2, idx)


class Policy:
    #per-prompt cache state of one method -> knows what is stored, keeps the residual rule while tokens are appended,
    #and reports stored bytes. kinds: fp16 / evict / int (token or channel layout) / hybrid
    def __init__(self, kind, C, bits=None, layout=None):
        self.kind, self.C, self.bits, self.layout = kind, C, bits, layout
        self.n_quant = 0 #int kinds: leading physical positions already quantized
        self.n_fp16_ctx = None #evict / hybrid: fp16 context positions kept
        self.ctx_bytes_fixed = None #evict / hybrid: bytes of the compressed context (unchanged during decoding)
        self.ctx_len = None
        self.measured = 0 #int kinds: payload + metadata bytes counted from the packed buffers

    @torch.no_grad()
    def absorb(self, cache):
        #int kinds -> quantize every complete 64-token block of the fp16 residual, in every layer
        if self.kind != 'int':
            return
        L = cache.get_seq_length()
        while L - self.n_quant >= GROUP:
            a, b = self.n_quant, self.n_quant + GROUP
            for layer in cache.layers:
                k, v, nb, _ = quantize_block(layer.keys[:, :, a:b], layer.values[:, :, a:b], self.bits, self.layout)
                layer.keys[:, :, a:b], layer.values[:, :, a:b] = k, v
                self.measured += nb
            self.n_quant = b

    def stored_bytes(self, cache):
        L = cache.get_seq_length()
        if self.kind == 'fp16':
            return bytes_fp16(L, self.C)
        if self.kind == 'int':
            return self.measured + bytes_fp16(L - self.n_quant, self.C)
        #evict / hybrid -> the compressed context as built, plus every later token in fp16
        return self.ctx_bytes_fixed + bytes_fp16(L - self.ctx_physical, self.C)
