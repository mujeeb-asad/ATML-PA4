from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from common.utils import env_info, load_yaml, repo_path, save_json
from task3_specdec.merge import unmerged_draft
from task3_specdec.models import chat_ids, load_model, load_tokenizer, merge_into, test_set

#merged vs unmerged drafts, extended -> the step-6 check (merge.py) saved only the largest absolute logit difference.
#this repeats it on the same first 8 test prompts with the same merge and wrapper code and adds, over every prompt
#position: top-1 (argmax) agreement, the largest kl(merged || unmerged), and the largest difference in top-1
#probability. a numerical consistency check only; it ran on a modal l4, not the kaggle t4s of task 3, so no time is
#reported. writes results/task3_specdec/merge/argmax_check.json

RUNS = ['off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305']


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    tok = load_tokenizer(cfg)
    prompts = [chat_ids(tok, p['text']) for p in test_set(cfg)[:8]]
    rows = []
    for run_id in RUNS:
        state = torch.load(repo_path(cfg['outputs_dir']) / 'adapters' / f'{run_id}.pt')
        merged = merge_into(load_model(cfg, 'draft'), state, cfg).eval()
        unmerged = unmerged_draft(cfg, run_id)
        pos, agree, max_abs, max_kl, max_p = 0, 0, 0.0, 0.0, 0.0
        for ids in prompts:
            x = torch.tensor([ids], device='cuda')
            a, b = merged(input_ids=x).logits[0].float(), unmerged(input_ids=x).logits[0].float()
            la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
            pos += a.shape[0]
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            max_abs = max(max_abs, float((a - b).abs().max()))
            max_kl = max(max_kl, float((la.exp() * (la - lb)).sum(-1).max()))
            top = a.argmax(-1, keepdim=True)
            max_p = max(max_p, float((la.gather(-1, top).exp() - lb.gather(-1, top).exp()).abs().max()))
        rows.append({'run': run_id, 'prompts': len(prompts), 'positions': pos, 'argmax_agreement': agree / pos,
                     'argmax_disagreements': pos - agree, 'max_abs_logit_diff': max_abs, 'max_kl_merged_unmerged': max_kl,
                     'max_top1_prob_diff': max_p})
        print(f'[merge check] {rows[-1]}', flush=True)
        del merged, unmerged
        torch.cuda.empty_cache()
    out = repo_path(cfg['results_dir']) / 'merge'
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'argmax_check.json', {'rows': rows, 'note': 'numerical check on a modal l4; task 3 timings are t4',
                                          'env': env_info()})


if __name__ == '__main__':
    main()
