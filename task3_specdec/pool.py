from __future__ import annotations

import argparse
import time

import torch

from common.utils import append_jsonl, cuda_sync, env_info, load_yaml, read_jsonl, repo_path, save_json, set_seed
from task3_specdec.models import chat_ids, eos_ids, generate_batch, load_model, load_tokenizer, train_pool

#off-policy teacher pool (step 3) -> one frozen teacher (target) response per training prompt, all 800 prompts,
#temperature 1, top-p 1 (no top-k, no repetition penalty), caps 192 math / 32 short. sharded so both gpus generate
#half the prompts at once; batched sampling (pool_batch prompts per call, one recorded torch seed per batch) only
#changes speed, every response is still an independent draw from the teacher's softmax. the generation time is
#part of the off-policy training cost


def pool_dir(cfg):
    return repo_path(cfg['outputs_dir']) / 'pool'


def load_pool(cfg):
    #id -> record, merged over shards
    out = {}
    for p in sorted(pool_dir(cfg).glob('teacher_pool_shard*.jsonl')):
        for r in read_jsonl(p):
            out[r['id']] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    d = pool_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    done_file = d / f'shard{args.shard}_done.json'
    if done_file.exists():
        print(f'[pool] shard {args.shard} already done')
        return
    set_seed(cfg['seed'])
    tok = load_tokenizer(cfg)
    model = load_model(cfg, 'target')
    eos = set(eos_ids(tok, model))
    prompts = train_pool(cfg)[args.shard::args.nshards]
    out = d / f'teacher_pool_shard{args.shard}.jsonl'
    out.unlink(missing_ok=True)
    torch.cuda.reset_peak_memory_stats()
    cuda_sync()
    t0 = time.perf_counter()
    for cat in ('math', 'short'):
        group = [p for p in prompts if p['category'] == cat]
        group.sort(key=lambda p: len(chat_ids(tok, p['text']))) #similar lengths per batch -> little padding
        for b in range(0, len(group), cfg['pool_batch']):
            batch = group[b:b + cfg['pool_batch']]
            seed = cfg['seed'] * 1000 + args.shard * 100000 + b + (0 if cat == 'math' else 50000)
            res = generate_batch(model, tok, [chat_ids(tok, p['text']) for p in batch], cfg['caps'][cat], seed, eos)
            for p, (ids, why) in zip(batch, res):
                append_jsonl(out, {'id': p['id'], 'category': cat, 'rollout_seed': seed, 'response_ids': ids,
                                   'termination': why, 'n_tokens': len(ids)})
        print(f'[pool] shard {args.shard} {cat}: {len(group)} responses', flush=True)
    cuda_sync()
    rows = read_jsonl(out)
    save_json(done_file, {'shard': args.shard, 'nshards': args.nshards, 'responses': len(rows),
                          'tokens': sum(r['n_tokens'] for r in rows), 'generation_s': time.perf_counter() - t0,
                          'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20, 'env': env_info()})
    print(f'[pool] shard {args.shard} done')


if __name__ == '__main__':
    main()
