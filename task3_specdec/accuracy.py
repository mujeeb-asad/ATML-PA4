from __future__ import annotations

import argparse
import time

import torch

from common.utils import append_jsonl, env_info, load_yaml, read_jsonl, repo_path, save_json
from task3_specdec.merge import merged_draft
from task3_specdec.models import (chat_ids, eos_ids, generate_batch, load_model, load_tokenizer, math_extract,
                                  same_number, short_score, test_set)

#step 7, standalone answer quality -> each model on its own (no speculation): target, original draft and the four
#merged students, the 120 held-out prompts, temperature 1 / top-p 1 sampling, caps 512 (math) and 32 (short form),
#two repetitions with different seeds. records the extracted gsm8k answer, short-form correctness and format
#compliance, and whether the response hit the cap without eos (truncated). batched sampling, not timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--models', nargs='+', required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'accuracy'
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg)
    prompts = test_set(cfg)
    prompts = prompts[:cfg['limit_test']] if cfg['limit_test'] else prompts
    for name in args.models:
        f = out / f'{name}.jsonl'
        if f.exists() and len(read_jsonl(f)) == len(prompts) * cfg['reps']:
            continue
        f.unlink(missing_ok=True)
        model = load_model(cfg, name) if name in ('target', 'draft') else merged_draft(cfg, name)
        label = 'original' if name == 'draft' else name
        eos = set(eos_ids(tok, model))
        t0 = time.perf_counter()
        for rep in range(cfg['reps']):
            for dom in ('math', 'short'):
                group = [p for p in prompts if p['domain'] == dom]
                for b in range(0, len(group), cfg['quality_batch']):
                    batch = group[b:b + cfg['quality_batch']]
                    seed = 7_000_000 + 1000 * rep + b + (500 if dom == 'short' else 0) #same seeds for every model
                    res = generate_batch(model, tok, [chat_ids(tok, p['text']) for p in batch], cfg['quality_caps'][dom], seed, eos)
                    for p, (ids, why) in zip(batch, res):
                        text = tok.decode(ids, skip_special_tokens=True)
                        rec = {'model': label, 'rep': rep, 'id': p['id'], 'workload': p['workload'], 'seed': seed,
                               'n_tokens': len(ids), 'truncated': why == 'cap', 'output': text}
                        if dom == 'math':
                            ext = math_extract(text)
                            rec.update({'extracted': ext, 'extractable': ext is not None, 'correct': same_number(ext, p['answer'])})
                        else:
                            ok, comp = short_score(text, p['answer'], p['family'])
                            rec.update({'correct': ok, 'compliant': comp})
                        append_jsonl(f, rec)
        save_json(out / f'{name}_meta.json', {'seconds': time.perf_counter() - t0, 'env': env_info()})
        print(f'[accuracy] {label} done', flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
