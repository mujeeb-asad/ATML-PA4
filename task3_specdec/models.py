from __future__ import annotations

import math
import re

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.utils import read_jsonl, read_jsonl_gz, repo_path, source_revisions

#shared task 3 pieces -> the pinned target (qwen2.5-1.5b-instruct) and draft (qwen2.5-0.5b-instruct), the one chat
#prompt format every condition uses (the tokenizer's chat template with its default system message, user turn =
#the raw question / instruction, generation prompt opened, no thinking mode in qwen2.5), the train pool and the 120
#held-out prompts, answer scoring, and a plain lora wrapper (r = 8, alpha = 16, no dropout) with merging


def device_of(model):
    return next(model.parameters()).device


def load_tokenizer(cfg):
    return AutoTokenizer.from_pretrained(cfg['target'], revision=source_revisions()[cfg['target_rev_key']])


def load_model(cfg, which, device='cuda', path=None):
    #which = 'target' or 'draft'. path -> a merged draft checkpoint saved by merge.py instead of the hub weights
    name, key = (cfg['target'], cfg['target_rev_key']) if which == 'target' else (cfg['draft'], cfg['draft_rev_key'])
    src = path or name
    kw = {} if path else {'revision': source_revisions()[key]}
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float16, attn_implementation='sdpa', **kw)
    return model.to(device).eval()


def chat_ids(tok, text):
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True, add_generation_prompt=True)


def eos_ids(tok, model):
    e = model.generation_config.eos_token_id
    return sorted(set(e if isinstance(e, list) else [e]) | {tok.eos_token_id})


#---- prompt sets ----

def train_pool(cfg):
    #the 800 training prompts -> 500 gsm8k train (supplied ids) + 300 short-form train
    math_rows = sorted(read_jsonl_gz(repo_path(cfg['gsm8k_train'])), key=lambda r: r['order'])
    short = read_jsonl(repo_path(cfg['short_train']))
    pool = [{'id': f'GSM8K-train-{r["order"]:04d}', 'category': 'math', 'text': r['example']['question'],
             'answer': gsm8k_gold(r['example']['answer'])} for r in math_rows]
    pool += [{'id': r['id'], 'category': 'short', 'text': r['input'], 'answer': r['answer'], 'family': r['family']} for r in short]
    return pool


def test_set(cfg):
    #the 120 held-out prompts, ids as in the staff prefix banks -> GSM8K-0000 .. and SHORT-familiar / SHORT-shifted
    rows = sorted(read_jsonl_gz(repo_path(cfg['gsm8k_test'])), key=lambda r: r['order'])
    out = [{'id': f'GSM8K-{r["order"]:04d}', 'domain': 'math', 'workload': 'math', 'text': r['example']['question'],
            'answer': gsm8k_gold(r['example']['answer'])} for r in rows]
    for r in read_jsonl(repo_path(cfg['short_test'])):
        out.append({'id': r['id'], 'domain': 'short', 'workload': f'short_{r["split"]}', 'text': r['input'],
                    'answer': r['answer'], 'family': r['family']})
    return out


#---- answer scoring ----

NUM = re.compile(r'-?\d[\d,]*\.?\d*')
MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
          'november', 'december']


def gsm8k_gold(answer):
    return answer.split('####')[-1].strip().replace(',', '')


def math_extract(text):
    #\boxed{...} if present (last one), otherwise the last number in the response
    boxed = re.findall(r'\\boxed\{([^{}]*)\}', text)
    cand = boxed[-1] if boxed else (NUM.findall(text)[-1] if NUM.findall(text) else None)
    if cand is None:
        return None
    m = NUM.search(cand)
    return m.group(0).replace(',', '').rstrip('.') if m else None


def same_number(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def short_score(text, answer, family):
    #correct -> the output, stripped of surrounding whitespace, quotes and a final period, equals the answer
    #(months compared case-insensitively). compliant -> the output is one item of the requested format and nothing
    #else: family 0 a month name, 1 an integer, 2 a two-letter upper-case code
    out = text.strip().strip('"\'`').rstrip('.').strip()
    correct = out.lower() == answer.lower() if family == 0 else out == answer
    pattern = {0: r'(?i)(' + '|'.join(MONTHS) + r')', 1: r'-?\d+', 2: r'[A-Z]{2}'}[family]
    return correct, re.fullmatch(pattern, out) is not None


#---- lora ----

class LoRALinear(nn.Module):
    #y = W x (+ b) + (alpha / r) B A x, W frozen fp16, A [r, d_in] and B [d_out, r] trainable fp32. A kaiming-uniform
    #(a = sqrt(5), as nn.Linear and peft), B zero -> the wrapped model starts exactly at the base model
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        #under fp16 autocast the adapter matmuls run in fp16 while the parameters (and their adam states) stay fp32
        return self.base(x) + (x @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale


def add_lora(model, cfg, seed):
    #wrap q / k / v / o of every layer; the generator seeds A, so both methods at one seed start identically
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    for layer in model.model.layers:
        att = layer.self_attn
        for name in cfg['lora_targets']:
            setattr(att, name, LoRALinear(getattr(att, name), cfg['lora_r'], cfg['lora_alpha']))
    return [p for n, p in model.named_parameters() if p.requires_grad]


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if n.endswith('.A') or n.endswith('.B')}


def load_lora(model, cfg, state):
    add_lora(model, cfg, 0)
    params = dict(model.named_parameters())
    for n, v in state.items():
        params[n].data.copy_(v.to(params[n].device))
    return model


@torch.no_grad()
def merge_into(model, state, cfg):
    #W' = W + (alpha / r) B A, computed in fp32 and stored in the model's fp16 weights (a plain checkpoint afterwards)
    scale = cfg['lora_alpha'] / cfg['lora_r']
    mods = dict(model.named_modules())
    for n in {k.rsplit('.', 1)[0] for k in state}:
        lin = mods[n]
        A, B = state[f'{n}.A'].to(lin.weight.device), state[f'{n}.B'].to(lin.weight.device)
        lin.weight.copy_((lin.weight.float() + scale * (B @ A)).to(lin.weight.dtype))
    return model


#---- batched sampling (pool, banks, answer quality; never the timed benchmark) ----

#every sampling knob set explicitly -> the checkpoints' generation_config.json defaults (temperature 0.7, top-p 0.8,
#top-k 20, repetition_penalty 1.1) would otherwise apply silently and change the sampled law
PURE_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
#the staff bank script's settings -> temperature, top-p and top-k overridden, the checkpoint's repetition_penalty
#(1.1) left on. used only to rebuild the staff-style reference banks
STAFF_SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)


@torch.no_grad()
def generate_batch(model, tok, prompts, cap, seed, eos, stop_at_eos=True, sampling=None):
    #prompts: lists of token ids -> per prompt (response ids up to and including the first eos, termination reason).
    #left padding, one torch seed per batch (recorded by the caller). the per-sequence law is the model's softmax
    dev = device_of(model)
    L = max(len(p) for p in prompts)
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (L - len(p)) + p for p in prompts], device=dev)
    mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=dev)
    torch.manual_seed(seed)
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=cap, min_new_tokens=0 if stop_at_eos else cap,
                         eos_token_id=list(eos) if stop_at_eos else None, pad_token_id=pad, **(sampling or PURE_SAMPLING))[:, L:].tolist()
    res = []
    for seq in out:
        cut = next((i for i, t in enumerate(seq) if t in eos), None) if stop_at_eos else None
        res.append((seq[:cut + 1], 'eos') if cut is not None else (seq[:cap], 'cap'))
    return res
