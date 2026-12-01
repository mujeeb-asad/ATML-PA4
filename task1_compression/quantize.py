from __future__ import annotations

import torch

from task1_compression.calibrate import INPUT_OF, layerwise, output_error, run_block
from task1_compression.model import projection

#group-wise asymmetric weight-only post-training quantization, the same quantizer for q1 (round-to-nearest), q2
#(awq-style scaling, uniform bits) and q3 (awq-style scaling, mixed bits). per group of 128 consecutive input columns
#of one output row ->
#    s = max((w_max - w_min) / (2^b - 1), fp16 floor) stored as fp16,  z = clip(round(-w_min / s), 0, 2^b - 1) as uint8
#    q = clip(round(w / s) + z, 0, 2^b - 1),   w_hat = s * (q - z)        (round = round half to even)
#serialized layout per matrix -> payload: q bit-packed row-major (each 128-value group is 16 * b bytes, so groups are
#byte aligned and no padding is ever needed for d_in in {1536, 8960}), plus an fp16 scale and a uint8 zero-point per
#group -> d_out * (d_in / 128) * (16 b + 3) bytes. no low-bit kernel is used: the evaluated model holds w_hat in fp16
#(fake quantization) and every reported byte count comes from the packed buffers, which are unpacked and checked

SCALE_FLOOR = 6.104e-5 #smallest normal fp16 value, keeps a near-constant group's stored scale from rounding to 0

#awq groups -> projections that share one input, the captured input, and where the inverse scale is folded
#    qkv     -> input_layernorm weight              o    -> v_proj output rows (+ bias), scales tied across gqa
#    gate_up -> post_attention_layernorm weight     down -> up_proj output rows
GROUPS = [('qkv', ['q_proj', 'k_proj', 'v_proj'], 'attn_in'), ('o', ['o_proj'], 'o_in'),
          ('gate_up', ['gate_proj', 'up_proj'], 'mlp_in'), ('down', ['down_proj'], 'down_in')]


@torch.no_grad()
def quantize(W, bits, group):
    #W [d_out, d_in] -> q uint8 [d_out, d_in], scale fp16 [d_out, G], zero uint8 [d_out, G], w_hat fp32, floored groups
    d_out, d_in = W.shape
    Wg = W.float().view(d_out, d_in // group, group)
    wmin, wmax = Wg.amin(-1), Wg.amax(-1)
    qmax = 2 ** bits - 1
    raw = (wmax - wmin) / qmax
    floored = int((raw < SCALE_FLOOR).sum())
    scale = raw.clamp(min=SCALE_FLOOR).half() #what is stored
    s = scale.float()[..., None] #and what is used, so w_hat is exactly what the stored metadata reconstructs
    zero = torch.round(-wmin[..., None] / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + zero, 0, qmax)
    w_hat = (s * (q - zero)).view(d_out, d_in)
    return q.to(torch.uint8).view(d_out, d_in), scale, zero.squeeze(-1).to(torch.uint8), w_hat, floored


@torch.no_grad()
def pack(q, bits):
    #b-bit values -> little-endian bitstream in row-major order, 8 bits per byte
    flat = q.reshape(-1).to(torch.int32)
    bitplanes = (flat[:, None] >> torch.arange(bits, device=q.device, dtype=torch.int32)) & 1 #[N, b]
    stream = bitplanes.reshape(-1, 8)
    return (stream << torch.arange(8, device=q.device, dtype=torch.int32)).sum(-1).to(torch.uint8)


@torch.no_grad()
def unpack(packed, bits, n):
    stream = (packed.to(torch.int32)[:, None] >> torch.arange(8, device=packed.device, dtype=torch.int32)) & 1
    bitplanes = stream.reshape(n, bits)
    return (bitplanes << torch.arange(bits, device=packed.device, dtype=torch.int32)).sum(-1).to(torch.uint8)


def packed_bytes(shape, bits, cfg):
    #payload + fp16 scale + uint8 zero-point per group of 128 -> the analytic count the packed buffers must match
    d_out, d_in = shape
    groups = d_out * (d_in // cfg['group_size'])
    return groups * (cfg['group_size'] * bits // 8 + cfg['scale_bytes'] + cfg['zero_bytes'])


@torch.no_grad()
def fold_quantize(W, bits, group, c=None, r=None):
    #W fp16 [d_out, d_in] -> the folded weight diag(1/r) W diag(c) rounded to the model dtype, fp16 (what the model
    #stores), its quantized reconstruction (fp16, what the evaluated model computes with), and the effective weight that maps
    #the ORIGINAL input to the ORIGINAL output, diag(r) w_hat diag(1/c), for output errors. c = this projection's
    #input-channel scale, r = the row scale folded in from the next group (v_proj by o, up_proj by down)
    Wf = W.float()
    if c is not None:
        Wf = Wf * c[None, :]
    if r is not None:
        Wf = Wf / r[:, None]
    folded = Wf.to(W.dtype)
    q, scale, zero, w_hat, floored = quantize(folded, bits, group)
    eff = w_hat.clone()
    if c is not None:
        eff = eff / c[None, :]
    if r is not None:
        eff = eff * r[:, None]
    return folded, w_hat.to(W.dtype), eff, (q, scale, zero, floored)


def mean_abs(X, token_chunk):
    #per input channel mean |x| over the calibration tokens (awq's activation statistic)
    total = torch.zeros(X.shape[1], device=X.device)
    for c in range(0, X.shape[0], token_chunk):
        total += X[c:c + token_chunk].float().abs().sum(0)
    return total / X.shape[0]


@torch.no_grad()
def search_scale(Ws, bits, X, cfg, tie=None):
    #grid search over alpha -> s = mean|x|^alpha (tied across gqa groups for o_proj), normalised by sqrt(max * min).
    #loss = summed squared output error of every member projection on the calibration inputs, with the member
    #quantized at its own bit width after scaling (awq's objective restricted to the projections' own outputs)
    x_mean = mean_abs(X, cfg['token_chunk'])
    if tie is not None:
        x_mean = tie(x_mean)
    losses = []
    for a in cfg['awq_grid']:
        s = x_mean.pow(a).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        loss = 0.0
        for W, b in zip(Ws, bits):
            eff = fold_quantize(W, b, cfg['group_size'], c=s)[2]
            loss += output_error(X, W, eff, cfg['token_chunk'], with_ref=False)[0]
        losses.append(loss)
    j = min(range(len(losses)), key=losses.__getitem__)
    a = cfg['awq_grid'][j]
    s = x_mean.pow(a).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt(), a, losses


def quantize_model(model, cfg, ids, bits_map, awq, apply=True, keep_scales=False):
    #bits_map: name -> bits for every eligible matrix. awq=False -> plain round-to-nearest (q1). apply=False -> the
    #model is left untouched and only the scales / errors are returned (sensitivity probes). inputs of every block come
    #from the fp16 model (the awq reference flow: fp16 rescaling does not change a block's function)
    conf = model.config
    n_kv, hd = conf.num_key_value_heads, conf.hidden_size // conf.num_attention_heads
    n_rep = conf.num_attention_heads // n_kv
    group = cfg['group_size']

    def tie(x):
        #o_proj input channel h * hd + d comes from kv head h // n_rep -> one scale per (kv head, d), shared by the
        #n_rep query heads that read it, so its inverse can be folded into v_proj's output rows
        v = x.view(n_kv, n_rep, hd).mean(1, keepdim=True)
        return v.expand(n_kv, n_rep, hd).reshape(-1)

    search_log, fold_log, scales = [], [], {}

    def process(i, layer, X, h, out_dense):
        mods = {p: projection(layer, p) for p in cfg['projections']}
        W0 = {p: m.weight.data.clone() for p, m in mods.items()}
        bits = {p: bits_map[f'{i}.{p}'] for p in mods}
        c_s, r_s = {p: None for p in mods}, {p: None for p in mods}
        if awq:
            for g, members, key in GROUPS:
                s, a, losses = search_scale([W0[p] for p in members], [bits[p] for p in members], X[key], cfg,
                                            tie if g == 'o' else None)
                for p in members:
                    c_s[p] = s
                search_log.append({'layer': i, 'group': g, 'bits': [bits[p] for p in members], 'alpha': a,
                                   'loss_best': min(losses), 'loss_rtn': losses[cfg['awq_grid'].index(0.0)]
                                   if 0.0 in cfg['awq_grid'] else None, 'losses': losses})
            r_s['v_proj'] = c_s['o_proj'].view(n_kv, n_rep, hd)[:, 0].reshape(-1) #per v output channel
            r_s['up_proj'] = c_s['down_proj']
            if apply:
                #fold the inverse scales into the fp16 model, then check the block still computes the same function
                #before any integer rounding (relative error of the block output on the first calibration chunk)
                ln1, ln2 = layer.input_layernorm.weight, layer.post_attention_layernorm.weight
                ln1.data = (ln1.float() / c_s['q_proj']).to(ln1.dtype)
                ln2.data = (ln2.float() / c_s['gate_proj']).to(ln2.dtype)
                v = mods['v_proj']
                if v.bias is not None:
                    v.bias.data = (v.bias.float() / r_s['v_proj']).to(v.bias.dtype)
                for p, m in mods.items():
                    m.weight.data = fold_quantize(W0[p], bits[p], group, c_s[p], r_s[p])[0]
                n = cfg['calib_chunk']
                out_fold = run_block(model, layer, h[:n], n)[0]
                ref = out_dense[:n].float()
                fold_log.append({'layer': i, 'rel_err_fold_fp16': float((out_fold.float() - ref).norm() / ref.norm()),
                                 'max_abs_diff': float((out_fold.float() - ref).abs().max())})
        recs = []
        for p, m in mods.items():
            folded, w_hat16, eff, (q, scale, zero, floored) = fold_quantize(W0[p], bits[p], group, c_s[p], r_s[p])
            packed = pack(q, bits[p])
            assert torch.equal(unpack(packed, bits[p], q.numel()).view_as(q), q) #the buffers hold exactly q
            nbytes = packed.numel() + scale.numel() * scale.element_size() + zero.numel() * zero.element_size()
            assert nbytes == packed_bytes(q.shape, bits[p], cfg)
            err, ref = output_error(X[INPUT_OF[p]], W0[p], eff, cfg['token_chunk'])
            if apply:
                m.weight.data.copy_(w_hat16)
            if keep_scales:
                scales[f'{i}.{p}'] = (None if c_s[p] is None else c_s[p].cpu(), None if r_s[p] is None else r_s[p].cpu())
            recs.append({'name': f'{i}.{p}', 'layer': i, 'proj': p, 'bits': bits[p], 'numel': q.numel(),
                         'packed_bytes': nbytes, 'payload_bytes': packed.numel(), 'floored_groups': floored,
                         'nonzero': int((w_hat16 != 0).sum()), 'out_err': err, 'out_ref': ref, 'rel_out_err': err / ref})
            del folded, w_hat16, eff, q, packed
        return recs

    recs = layerwise(model, ids, cfg, process, propagate='dense')
    return recs, search_log, fold_log, scales


@torch.no_grad()
def effective_weight(W, bits, group, scale_pair):
    #the fp16 weight a single projection would compute with after awq at `bits`, written back unfolded so it can be
    #swapped into an otherwise unchanged model (sensitivity probes) -> diag(r) w_hat diag(1/c)
    c, r = scale_pair
    dev = W.device
    eff = fold_quantize(W, bits, group, None if c is None else c.to(dev), None if r is None else r.to(dev))[2]
    return eff.to(W.dtype)
