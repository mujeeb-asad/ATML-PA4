from __future__ import annotations

import argparse
import time

import torch

from common.utils import cuda_sync, env_info, load_json, load_yaml, repo_path, save_json
from task3_specdec.models import chat_ids, load_lora, load_model, load_tokenizer, merge_into, test_set

#step 6, first half -> each trained adapter merged into a fresh fp16 0.5b backbone (one merged checkpoint per method
#and seed, saved under outputs/task3/merged/<run>), then checked: merged vs unmerged (backbone + lora wrapper) logits on
#the same prompt batch (the first 8 test prompts). merge time is part of the end-to-end cost


def merged_path(cfg, run_id):
    return repo_path(cfg['outputs_dir']) / 'merged' / run_id


def adapter_path(cfg, run_id):
    return repo_path(cfg['outputs_dir']) / 'adapters' / f'{run_id}.pt'


def merged_draft(cfg, run_id, device='cuda'):
    #the merged checkpoint, re-made from the saved adapter if this container does not have it yet (deterministic)
    p = merged_path(cfg, run_id)
    if not (p / 'config.json').exists():
        merge_one(cfg, run_id)
    return load_model(cfg, 'draft', device, path=str(p))


def unmerged_draft(cfg, run_id, device='cuda'):
    model = load_model(cfg, 'draft', device)
    return load_lora(model, cfg, torch.load(adapter_path(cfg, run_id))).eval()


@torch.no_grad()
def merge_one(cfg, run_id):
    cuda_sync()
    t = time.perf_counter()
    state = torch.load(adapter_path(cfg, run_id))
    model = merge_into(load_model(cfg, 'draft'), state, cfg)
    cuda_sync()
    merge_s = time.perf_counter() - t
    model.save_pretrained(merged_path(cfg, run_id))
    return model, merge_s


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--runs', nargs='+', required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'merge'
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg)
    prompts = [chat_ids(tok, p['text']) for p in test_set(cfg)[:8]]
    for run_id in args.runs:
        f = out / f'{run_id}.json'
        if f.exists():
            continue
        merged, merge_s = merge_one(cfg, run_id)
        unmerged = unmerged_draft(cfg, run_id)
        diffs = []
        for ids in prompts:
            x = torch.tensor([ids], device='cuda')
            a, b = merged(input_ids=x).logits[0].float(), unmerged(input_ids=x).logits[0].float()
            diffs.append(float((a - b).abs().max()))
        save_json(f, {'run': run_id, 'merge_s': merge_s, 'prompts': len(prompts), 'max_abs_logit_diff': max(diffs),
                      'mean_of_max_abs_logit_diff': sum(diffs) / len(diffs), 'env': env_info()})
        print(f'[merge] {run_id}: merged in {merge_s:.2f} s, max |logit diff| merged vs unmerged {max(diffs):.4f}', flush=True)
        del merged, unmerged
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
