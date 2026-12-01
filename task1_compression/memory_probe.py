from __future__ import annotations

import argparse

import torch

from common.utils import gpu_name, load_yaml
from task1_compression.data import hellaswag_docs, hellaswag_requests, ppl_windows, token_block
from task1_compression.evaluate import mean_nll, score_sequences
from task1_compression.model import eligible, load_model, load_tokenizer
from task1_compression.prune import prune_model, uniform_zeros
from task1_compression.quantize import quantize_model

#worst-case peak gpu memory at the config's throughput settings, with every batch full (the smoke test never fills
#one) -> scoring 128 x 512 calibration tokens, every wikitext-2 window, the longest hellaswag batch, one wanda pass and
#one awq pass over all 128 calibration sequences. used only to size nll_batch / hellaswag_batch / calib_chunk for a card,
#writes nothing to results


def peak(tag, fn):
    G = 1024 ** 3
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    print(f'PEAK {tag}: allocated {torch.cuda.max_memory_allocated() / G:.1f} GB, '
          f'reserved {torch.cuda.max_memory_reserved() / G:.1f} GB', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    print(f'gpu {gpu_name()}, nll_batch {cfg["nll_batch"]}, hellaswag_batch {cfg["hellaswag_batch"]}, '
          f'calib_chunk {cfg["calib_chunk"]}', flush=True)
    model, tok = load_model(cfg), load_tokenizer(cfg)
    print(f'weights only: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB', flush=True)
    calib, _ = token_block(cfg, 'calibration')
    peak(f'nll batch {cfg["nll_batch"]} x 512 (calibration, all 128)', lambda: mean_nll(model, calib, cfg['nll_batch']))
    w = ppl_windows(cfg, 'wikitext2')
    peak('perplexity windows wikitext2 (all)',
         lambda: score_sequences(model, [x['token_ids'] for x in w], [1] * len(w), cfg['nll_batch']))
    reqs = sorted(hellaswag_requests(tok, hellaswag_docs(cfg)), key=lambda r: -len(r['ids']))[:cfg['hellaswag_batch']]
    print('longest hellaswag request tokens', len(reqs[0]['ids']), flush=True)
    peak(f'hellaswag longest batch of {cfg["hellaswag_batch"]}',
         lambda: score_sequences(model, [r['ids'] for r in reqs], [r['start'] for r in reqs], cfg['hellaswag_batch']))
    units = [(n, m.weight.numel()) for n, _, _, m in eligible(model, cfg)]
    peak(f'wanda 50% sequential pass (128 x 512, chunk {cfg["calib_chunk"]})',
         lambda: prune_model(model, cfg, calib, 'wanda', uniform_zeros(units, 0.5)))
    del model
    torch.cuda.empty_cache()
    model = load_model(cfg)
    peak(f'awq 4-bit pass (128 x 512, chunk {cfg["calib_chunk"]})',
         lambda: quantize_model(model, cfg, calib, {n: 4 for n, _ in units}, awq=True))


if __name__ == '__main__':
    main()
