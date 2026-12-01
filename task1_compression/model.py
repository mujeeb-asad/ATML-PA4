from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.utils import source_revisions

#loading the fp16 base model, enumerating the eligible projections, and counting parameters / storage.
#eligible = q, k, v, o, gate, up, down of every block. embeddings (tied to the lm head), rmsnorm weights, the q/k/v
#biases and the final norm stay fp16 and are counted once

PARENT = {'q_proj': 'self_attn', 'k_proj': 'self_attn', 'v_proj': 'self_attn', 'o_proj': 'self_attn',
          'gate_proj': 'mlp', 'up_proj': 'mlp', 'down_proj': 'mlp'}


def model_revision(cfg):
    return source_revisions()[cfg['revision_key']]


def load_tokenizer(cfg):
    return AutoTokenizer.from_pretrained(cfg['model'], revision=model_revision(cfg))


def load_model(cfg, device='cuda'):
    #a fresh copy of the unchanged fp16 checkpoint -> every condition starts from its own load
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], revision=model_revision(cfg), torch_dtype=torch.float16,
                                                 attn_implementation='sdpa')
    return model.to(device).eval()


def projection(layer, proj):
    return getattr(getattr(layer, PARENT[proj]), proj)


def eligible(model, cfg):
    #[(name, layer index, projection, nn.Linear)] in block order, e.g. ('7.down_proj', 7, 'down_proj', module)
    return [(f'{i}.{p}', i, p, projection(layer, p)) for i, layer in enumerate(model.model.layers) for p in cfg['projections']]


def unique_parameters(model):
    #name -> parameter, every shared tensor once (the lm head is the embedding matrix, so it appears a single time)
    seen, out = set(), {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) not in seen: #the same parameter object -> tied
            seen.add(id(p))
            out[name] = p
    return out


def structure(model, cfg):
    #checks the enumeration the whole task relies on, and the parameter counts every storage number is built from
    c = model.config
    units = eligible(model, cfg)
    elig_ids = {id(m.weight) for _, _, _, m in units}
    params = unique_parameters(model)
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    assert len(units) == c.num_hidden_layers * len(cfg['projections'])
    assert all(isinstance(m, torch.nn.Linear) for _, _, _, m in units)
    assert len(elig_ids) == len(units) #no eligible matrix is shared with another
    assert tied == bool(c.tie_word_embeddings)
    eligible_numel = sum(m.weight.numel() for _, _, _, m in units)
    other = {n: p.numel() for n, p in params.items() if id(p) not in elig_ids}
    shapes = {p: list(projection(model.model.layers[0], p).weight.shape) for p in cfg['projections']}
    return {
        'layers': c.num_hidden_layers, 'hidden': c.hidden_size, 'intermediate': c.intermediate_size,
        'heads': c.num_attention_heads, 'kv_heads': c.num_key_value_heads, 'head_dim': c.hidden_size // c.num_attention_heads,
        'vocab': c.vocab_size, 'tied_embeddings': tied, 'eligible_matrices': len(units),
        'projection_shapes': shapes, #[d_out, d_in] per projection type, the same in every block
        'eligible_params': eligible_numel,
        'uncompressed_params': sum(other.values()), #embedding (once), norms, biases
        'uncompressed_breakdown': {
            'embedding_tied_once': model.model.embed_tokens.weight.numel(),
            'norm_weights': sum(v for n, v in other.items() if 'norm' in n),
            'biases': sum(v for n, v in other.items() if n.endswith('bias')),
        },
        'total_unique_params': eligible_numel + sum(other.values()),
        'eligible_with_bias': [n for n, _, _, m in units if m.bias is not None][:3] + ['...'], #q/k/v carry biases, left fp16
    }


def snapshot(model):
    #cpu copy of every parameter a method may change (eligible weights, biases and norms touched by awq folding).
    #restore() copies it back in place, so tied tensors stay tied
    return {n: p.detach().to('cpu', copy=True) for n, p in unique_parameters(model).items()}


@torch.no_grad()
def restore(model, snap):
    params = unique_parameters(model)
    for n, p in snap.items():
        params[n].copy_(p.to(params[n].device))
