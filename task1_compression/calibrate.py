from __future__ import annotations

import torch

from task1_compression.model import projection

#layer-by-layer calibration engine shared by wanda, awq, the local output errors and the sensitivity probes.
#the 128 calibration sequences are embedded once, then pushed through one decoder block at a time. for each block,
#forward hooks capture the inputs of its projections over all calibration tokens (65,536 for 128 x 512):
#    attn_in -> input of q/k/v (after input_layernorm), o_in -> input of o_proj (concatenated head outputs)
#    mlp_in  -> input of gate/up (after post_attention_layernorm), down_in -> input of down_proj (act(gate) * up)
#a callback then compresses the block in place, and the next block's input is either the dense block output
#(propagate='dense', awq / statistics) or the output of the block after compression (propagate='compressed', wanda's
#sequential pruning, so later blocks see the errors of earlier ones)

INPUT_OF = {'q_proj': 'attn_in', 'k_proj': 'attn_in', 'v_proj': 'attn_in', 'o_proj': 'o_in',
            'gate_proj': 'mlp_in', 'up_proj': 'mlp_in', 'down_proj': 'down_in'}
CAPTURE_AT = {'attn_in': 'q_proj', 'o_in': 'o_proj', 'mlp_in': 'gate_proj', 'down_in': 'down_proj'}


@torch.no_grad()
def run_block(model, layer, h, chunk, capture=False):
    #h [n, L, d] fp16 -> block output [n, L, d], plus the captured projection inputs {key: [n * L, d_in]} if asked.
    #attention_mask=None -> sdpa's causal path, all sequences are full-length (no padding)
    L = h.shape[1]
    pos = torch.arange(L, device=h.device)[None]
    pe = model.model.rotary_emb(h[:1], pos) #(cos, sin) for positions 0 .. L-1, broadcast over the chunk
    store, hooks = {k: [] for k in CAPTURE_AT}, []
    if capture:
        for key, proj in CAPTURE_AT.items():
            hooks.append(projection(layer, proj).register_forward_hook(
                lambda m, inp, out, key=key: store[key].append(inp[0].reshape(-1, inp[0].shape[-1]))))
    outs = []
    try:
        for c in range(0, h.shape[0], chunk):
            outs.append(layer(h[c:c + chunk], attention_mask=None, position_ids=pos, position_embeddings=pe))
    finally:
        for hk in hooks:
            hk.remove()
    X = {k: torch.cat(v) for k, v in store.items()} if capture else None
    return torch.cat(outs), X


@torch.no_grad()
def layerwise(model, ids, cfg, process, propagate):
    #process(i, layer, X, h_in, out_dense) compresses block i in place (or only reads it) and returns a list of
    #records. returns every record, in block order
    device = next(model.parameters()).device
    h = model.model.embed_tokens(ids.to(device))
    records = []
    for i, layer in enumerate(model.model.layers):
        out_dense, X = run_block(model, layer, h, cfg['calib_chunk'], capture=True)
        records += process(i, layer, X, h, out_dense) or []
        del X
        h = out_dense if propagate == 'dense' else run_block(model, layer, h, cfg['calib_chunk'])[0]
        del out_dense
    del h
    torch.cuda.empty_cache()
    return records


@torch.no_grad()
def output_error(X, W_ref, W_new, token_chunk, with_ref=True):
    #squared output change of one projection on the calibration inputs, in fp32 ->
    #    ||X W_new^T - X W_ref^T||_F^2   and   ||X W_ref^T||_F^2 (relative error = their ratio)
    dW = (W_new.float() - W_ref.float()).T
    Wr = W_ref.float().T
    err, ref = 0.0, 0.0
    for c in range(0, X.shape[0], token_chunk):
        x = X[c:c + token_chunk].float()
        err += float((x @ dW).pow(2).sum())
        if with_ref:
            ref += float((x @ Wr).pow(2).sum())
    return err, ref


def input_sq_norms(X):
    #per input feature j, sum over calibration tokens of x_j^2 (wanda uses its square root, ||X_j||_2)
    return X.float().pow(2).sum(0)
