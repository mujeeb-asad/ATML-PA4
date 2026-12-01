from __future__ import annotations

import argparse

from common.utils import load_yaml, read_jsonl, repo_path, write_jsonl
from task3_specdec.models import load_tokenizer, test_set

#aligned, matched-prompt cases from saved outputs only (no model is run; the pinned tokenizer decodes stored token ids).
#selection rule, fixed in the code:
#  matched   the first prompt of each workload by id (GSM8K-0000, the first familiar and the first shifted short-form
#            prompt) -> every model's standalone answer (repetition 0) and, at gamma 4 (repetition 0), each draft's
#            speculative continuation next to its adjacent target-only continuation, with the round statistics
#  failure   the first math prompt (by id) where on_policy_s6305's standalone answer is truncated at the 512-token cap
#            while the original draft's is not -> both answers, to illustrate the observed on-policy seed-6305 failure
#writes results/task3_specdec/qualitative_cases.jsonl

MODELS = ['target', 'draft', 'off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    res = repo_path(cfg['results_dir'])
    tok = load_tokenizer(cfg)
    prompts = {p['id']: p for p in test_set(cfg)}
    acc = {m: {(r['id'], r['rep']): r for r in read_jsonl(res / 'accuracy' / f'{m}.jsonl')} for m in MODELS}
    runs = [r for f in sorted((res / 'spec').glob('runs_worker*.jsonl')) for r in read_jsonl(f)
            if r['phase'] == 'primary' and r['gamma'] == 4 and r['rep'] == 0]
    first = {}
    for pid in sorted(prompts):
        first.setdefault(prompts[pid]['workload'], pid)
    cases = []
    for workload, pid in sorted(first.items()):
        case = {'case': 'matched', 'id': pid, 'workload': workload, 'prompt': prompts[pid]['text'], 'gold': prompts[pid]['answer'],
                'standalone': {m: {k: acc[m][(pid, 0)].get(k) for k in ('output', 'extracted', 'correct', 'truncated', 'n_tokens')}
                               for m in MODELS}, 'speculative_gamma4': {}}
        for r in runs:
            if r['id'] != pid:
                continue
            side = {'text': tok.decode(r['new_ids'], skip_special_tokens=True), 'n_new': r['n_new'], 'eos': r['eos'],
                    'target_passes': r['target_passes']}
            if r['mode'] == 'spec':
                side.update({k: r[k] for k in ('accepted', 'examined', 'proposed', 'rounds')})
            case['speculative_gamma4'].setdefault(r['draft'], {})[r['mode']] = side
        cases.append(case)
    fail = next(pid for pid in sorted(prompts) if prompts[pid]['workload'] == 'math'
                and acc['on_policy_s6305'][(pid, 0)]['truncated'] and not acc['draft'][(pid, 0)]['truncated'])
    cases.append({'case': 'failure: on_policy_s6305 truncated, original draft not', 'id': fail, 'workload': 'math',
                  'prompt': prompts[fail]['text'], 'gold': prompts[fail]['answer'],
                  'standalone': {m: {k: acc[m][(fail, 0)].get(k) for k in ('output', 'extracted', 'correct', 'truncated', 'n_tokens')}
                                 for m in ('draft', 'on_policy_s6305', 'target')}})
    write_jsonl(res / 'qualitative_cases.jsonl', cases)
    print(f'[qualitative] {len(cases)} cases: {[c["id"] for c in cases]}')


if __name__ == '__main__':
    main()
