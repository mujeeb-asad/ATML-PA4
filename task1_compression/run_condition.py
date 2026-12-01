from __future__ import annotations

import argparse
import math

import pandas as pd
import torch

from common.utils import (cuda_sync, env_info, load_json, load_yaml, repo_path, save_json, set_seed, wall_timer,
                          write_jsonl)
from task1_compression.data import hellaswag_docs, hellaswag_requests, ppl_windows, token_block
from task1_compression.evaluate import hellaswag, latency, mean_nll, perplexity, score_sequences
from task1_compression.model import eligible, load_model, load_tokenizer, model_revision, structure
from task1_compression.prune import prune_model, uniform_zeros
from task1_compression.quantize import quantize_model

#one condition end to end -> a fresh copy of the fp16 checkpoint, the compression (with its calibration pass), then
#the shared evaluation: calibration and development nll, both perplexity suites, hellaswag (all 2,000 or the first
#512), storage accounting and the batch-1 latency / memory protocol. writes results/task1_compression/conditions/<name>/


def storage(model, cfg, struct, recs, method):
    #every representation counted from the actual tensors. eligible matrices only, plus the shared uncompressed part
    #(embedding once, norms, biases) in fp16, which is identical for every condition
    mats = [m.weight for _, _, _, m in eligible(model, cfg)]
    numel = sum(w.numel() for w in mats)
    nonzero = sum(int((w != 0).sum()) for w in mats)
    uncompressed = struct['uncompressed_params'] * 2
    out = {'eligible_params': numel, 'eligible_nonzero': nonzero, 'eligible_nonzero_fraction': nonzero / numel,
           'achieved_sparsity': 1 - nonzero / numel, 'uncompressed_fp16_bytes': uncompressed,
           'dense_fp16_eligible_bytes': numel * 2, 'dense_fp16_total_bytes': uncompressed + numel * 2}
    #unstructured sparse format -> 1 mask bit per eligible weight + 16 bits per nonzero, each matrix's mask padded to
    #whole bytes. an estimate of a storage layout, not a kernel that runs faster
    sparse = sum(math.ceil(w.numel() / 8) + 2 * int((w != 0).sum()) for w in mats)
    out.update({'sparse_eligible_bytes': sparse, 'sparse_total_bytes': uncompressed + sparse,
                'sparse_bits_per_eligible_weight': sparse * 8 / numel})
    if method in ('rtn', 'awq', 'awq_mixed'):
        packed = sum(r['packed_bytes'] for r in recs)
        out.update({'packed_eligible_bytes': packed, 'packed_total_bytes': uncompressed + packed,
                    'nominal_bits_per_eligible_weight': sum(r['bits'] * r['numel'] for r in recs) / numel,
                    'packed_bits_per_eligible_weight': packed * 8 / numel})
    else:
        out['nominal_bits_per_eligible_weight'] = 16.0 #pruned weights are still stored as dense fp16 matrices
    return out


def compress(model, cfg, name, spec, calib, units, res):
    #the condition's compression, in place on a fresh fp16 copy -> per-matrix records and extra files to save
    method = spec['method']
    recs, extra = [], {}
    if method in ('magnitude', 'wanda'):
        recs = prune_model(model, cfg, calib, method, uniform_zeros([(n, m.weight.numel()) for n, _, _, m in units], spec['sparsity']))
    elif method == 'wanda_24':
        recs = prune_model(model, cfg, calib, 'wanda_24')
    elif method == 'wanda_alloc':
        sel = load_json(res / 'selection' / 'selected.json')[name]
        recs = prune_model(model, cfg, calib, 'wanda', sel['zeros'])
        extra['allocation'] = {k: v for k, v in sel.items() if k != 'zeros'}
    elif method in ('rtn', 'awq'):
        recs, search, fold, _ = quantize_model(model, cfg, calib, {n: spec['bits'] for n, *_ in units}, awq=method == 'awq')
        extra.update({'awq_search': search, 'fold_check': fold})
    elif method == 'awq_mixed':
        sel = load_json(res / 'selection' / 'selected.json')[name]
        recs, search, fold, _ = quantize_model(model, cfg, calib, sel['bits'], awq=True)
        extra.update({'awq_search': search, 'fold_check': fold, 'allocation': {k: v for k, v in sel.items() if k != 'bits'},
                      'bits': sel['bits']})
    return recs, extra


def verify_scoring(model, cfg, windows, requests):
    #batched padded scoring must agree with one-sequence-at-a-time scoring (same code path, batch 1)
    seqs = [w['token_ids'] for w in windows[:8]] + [r['ids'] for r in requests[:8]]
    starts = [1] * min(8, len(windows)) + [r['start'] for r in requests[:8]]
    batched, _ = score_sequences(model, seqs, starts, cfg['nll_batch'])
    single = [score_sequences(model, [s], [st], 1)[0][0] for s, st in zip(seqs, starts)]
    return {'max_abs_diff_logprob_sum': max(abs(a - b) for a, b in zip(batched, single)),
            'max_rel_diff': max(abs(a - b) / max(abs(b), 1e-9) for a, b in zip(batched, single)), 'sequences': len(seqs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    ap.add_argument('--condition', required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    spec = cfg['conditions'][args.condition]
    res = repo_path(cfg['results_dir'])
    out = res / 'conditions' / args.condition
    if (out / 'summary.json').exists():
        print(f'[{args.condition}] already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    method = spec['method']

    tok = load_tokenizer(cfg)
    model = load_model(cfg)
    struct = structure(model, cfg)
    units = eligible(model, cfg)
    calib, calib_rows = token_block(cfg, 'calibration')
    dev, _ = token_block(cfg, 'development')

    #---- compression (timed, includes the calibration pass) ----
    torch.cuda.reset_peak_memory_stats()
    cuda_sync()
    t = wall_timer()
    recs, extra = compress(model, cfg, args.condition, spec, calib, units, res)
    cuda_sync()
    compression_s = t()
    compression_peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f'[{args.condition}] compressed in {compression_s:.1f} s', flush=True)

    summary = {'condition': args.condition, **spec, 'model': cfg['model'], 'revision': model_revision(cfg),
               'tokenizer_revision': model_revision(cfg), 'dtype': str(next(model.parameters()).dtype),
               'attn_implementation': model.config._attn_implementation, #pytorch sdpa, which picks its own kernel
               'compression_s': compression_s if method != 'none' else 0.0,
               'compression_peak_allocated_gb': compression_peak if method != 'none' else None,
               **storage(model, cfg, struct, recs, method)}
    if recs:
        pd.DataFrame(recs).to_csv(out / 'matrices.csv', index=False)
        summary['calib_rel_out_err_mean'] = sum(r['rel_out_err'] for r in recs) / len(recs)
        #pooled over every eligible matrix -> sum of squared output errors / sum of squared reference outputs
        summary['calib_rel_out_err_pooled'] = sum(r['out_err'] for r in recs) / sum(r['out_ref'] for r in recs)
    for k, v in extra.items():
        save_json(out / f'{k}.json', v)
    if 'fold_check' in extra and extra['fold_check']:
        summary['fold_rel_err_max'] = max(f['rel_err_fold_fp16'] for f in extra['fold_check'])

    #---- evaluation ----
    torch.cuda.reset_peak_memory_stats()
    t = wall_timer()
    summary['calib_nll'] = mean_nll(model, calib, cfg['nll_batch'])
    summary['dev_nll'] = mean_nll(model, dev, cfg['nll_batch'])
    for suite in cfg['ppl_suites']:
        windows = ppl_windows(cfg, suite)
        stats, per_window = perplexity(model, windows, cfg['nll_batch'])
        summary[suite] = stats
        pd.DataFrame(per_window).to_csv(out / f'ppl_{suite}.csv', index=False)
        print(f'[{args.condition}] {suite}: N={stats["N"]} nll={stats["mean_nll"]:.5f} ppl={stats["ppl"]:.4f}', flush=True)
    n_hs = None if spec['hellaswag'] == 'full' else cfg['hellaswag_diagnostic']
    docs = hellaswag_docs(cfg, n_hs)
    requests = hellaswag_requests(tok, docs)
    hs, hs_rows = hellaswag(model, docs, requests, cfg['hellaswag_batch'])
    summary['hellaswag'] = {**hs, 'subset': spec['hellaswag'], 'task': 'hellaswag (lm-eval v1.0 format), zero-shot',
                            'prompt': "query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()); "
                                      "continuation = ' ' + preprocess(ending); acc_norm = loglik / len(ending chars)"}
    write_jsonl(out / 'hellaswag.jsonl', hs_rows)
    print(f'[{args.condition}] hellaswag n={hs["n"]} acc={hs["acc"]:.4f} acc_norm={hs["acc_norm"]:.4f}', flush=True)
    summary['evaluation_s'] = t()
    summary['evaluation_peak_allocated_gb'] = torch.cuda.max_memory_allocated() / 1024 ** 3

    if args.condition == 'base':
        #step 1 checks on the unchanged model -> enumeration, tied weights, batched vs single scoring
        save_json(out / 'structure.json', struct)
        summary['scoring_check'] = verify_scoring(model, cfg, ppl_windows(cfg, 'wikitext2'), requests)
        print(f'[base] scoring check {summary["scoring_check"]}', flush=True)

    summary['latency'] = latency(model, cfg)
    summary['calibration_rows'] = calib_rows
    summary['env'] = env_info()
    save_json(out / 'summary.json', summary)
    print(f'[{args.condition}] done')


if __name__ == '__main__':
    main()
