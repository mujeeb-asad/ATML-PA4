from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from common.utils import env_info, load_yaml, read_jsonl_gz, repo_path, save_json
from task3_specdec.banks import bank_dir
from task3_specdec.merge import merged_draft
from task3_specdec.models import chat_ids, load_model, load_tokenizer, test_set

#step 5 -> on the same saved prefixes, target p vs each draft q (original + the four merged students):
#  forward kl KL(p || q), reverse kl KL(q || p), total variation TV = 0.5 sum |p - q|, greedy agreement
#  (argmax p == argmax q) and expected one-token acceptance 1 - TV, all over the full vocabulary in fp32 at
#  temperature 1. every record is one (prompt, position) prefix, so averages are token-weighted. all records of one
#  (bank, prompt) are prefixes of one response, so a single forward over the longest gives every position at once
#writes results/task3_specdec/dist/metrics.csv (one row per bank x prefix x draft)

DRAFTS = ['original', 'off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305']


def pos_bin(t):
    return '1-16' if t <= 16 else '17-32' if t <= 32 else '33-64' if t <= 64 else '65-192'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'dist'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.csv').exists():
        print('[dist] already done')
        return
    tok = load_tokenizer(cfg)
    workload = {p['id']: p['workload'] for p in test_set(cfg)}
    target = load_model(cfg, 'target')
    drafts = {d: (load_model(cfg, 'draft') if d == 'original' else merged_draft(cfg, d)) for d in DRAFTS}
    rows = []
    t0 = time.perf_counter()
    for path in sorted(bank_dir(cfg).glob('*.jsonl.gz')):
        recs = read_jsonl_gz(path)
        by_prompt = {}
        for r in recs:
            by_prompt.setdefault(r['prompt_id'], []).append(r)
        for pid, rs in by_prompt.items():
            longest = max(rs, key=lambda r: r['position'])
            prompt = chat_ids(tok, rs[0]['prompt'])
            for r in rs: #every saved prefix is a prefix of the longest one
                assert longest['response_prefix_token_ids'][:r['position'] - 1] == r['response_prefix_token_ids']
            x = torch.tensor([prompt + longest['response_prefix_token_ids']], device='cuda')
            idx = torch.tensor([len(prompt) - 1 + r['position'] - 1 for r in rs], device='cuda') #predicts token t
            lp = torch.log_softmax(target(input_ids=x).logits[0, idx].float(), -1)
            p = lp.exp()
            for d, model in drafts.items():
                lq = torch.log_softmax(model(input_ids=x).logits[0, idx].float(), -1)
                q = lq.exp()
                fkl = (p * (lp - lq)).sum(-1)
                rkl = (q * (lq - lp)).sum(-1)
                tv = 0.5 * (p - q).abs().sum(-1)
                pa, qa = p.argmax(-1), q.argmax(-1)
                agree = pa == qa
                for i, r in enumerate(rs):
                    rows.append({'bank': r['bank'], 'prompt_id': pid, 'workload': workload.get(pid), 'position': r['position'],
                                 'pos_bin': pos_bin(r['position']), 'draft': d, 'forward_kl': float(fkl[i]), 'reverse_kl': float(rkl[i]),
                                 'tv': float(tv[i]), 'expected_acceptance': 1 - float(tv[i]), 'greedy_agree': bool(agree[i]),
                                 'target_top': int(pa[i]), 'target_top_p': float(p[i, pa[i]]), 'draft_top': int(qa[i]),
                                 'draft_top_q': float(q[i, qa[i]])})
        print(f'[dist] {path.name}: {len(recs)} prefixes', flush=True)
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    save_json(out / 'meta.json', {'seconds': time.perf_counter() - t0, 'drafts': DRAFTS, 'env': env_info()})
    print('[dist] done')


if __name__ == '__main__':
    main()
