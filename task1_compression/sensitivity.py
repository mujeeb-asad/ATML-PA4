from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from common.utils import cuda_sync, env_info, load_yaml, repo_path, save_json, set_seed, wall_timer
from task1_compression.calibrate import INPUT_OF, input_sq_norms, layerwise
from task1_compression.data import token_block
from task1_compression.evaluate import mean_nll
from task1_compression.model import eligible, load_model, projection
from task1_compression.prune import magnitude_score, prune_rows, row_counts, wanda_score
from task1_compression.quantize import effective_weight, quantize_model

#sensitivity probes for p3 and q3, computed on the 128 calibration sequences only (no development or test data) ->
#  0. p3 block influence (shortgpt): bi_l = mean over calibration tokens of 1 - cos(block input, block output) on the
#     dense model, fp32. its own file, run when missing, so it was added after the other probes without redoing them
#  1. dense statistics pass: wanda score distributions per projection, owl outlier ratios per block (a diagnostic, not
#     a p3 candidate measure), magnitude vs wanda mask overlap at each sparsity, activation outlier spread per input
#  2. p3 isolated probes: wanda-prune one block alone at the target sparsity, calibration nll increase
#  3. q3 probes: awq search at uniform b in {2, 3, 4, 8} (scales + relative output error per projection), then swap
#     one projection alone for its quantized version, calibration nll increase
#every probe starts from the unchanged weights, which are copied back after it

HIST_BINS = np.linspace(-10, 3, 131) #log10 of |w| and of the wanda score


def dense_statistics(model, cfg, ids):
    sq_store, proj_rows, block_rows, hists = {}, [], [], {}
    ms = cfg['p3']['owl_m_diagnostic']

    def process(i, layer, X, h, out_dense):
        sq = {k: input_sq_norms(v) for k, v in X.items()}
        block_scores = []
        for p in cfg['projections']:
            W = projection(layer, p).weight.data
            sqn = sq[INPUT_OF[p]]
            sq_store[f'{i}.{p}'] = sqn.cpu()
            score = wanda_score(W, sqn)
            mag = magnitude_score(W)
            block_scores.append(score.flatten())
            norm = sqn.sqrt()
            row = {'name': f'{i}.{p}', 'layer': i, 'proj': p, 'numel': W.numel(),
                   'score_mean': float(score.mean()), 'score_max_over_mean': float(score.max() / score.mean()),
                   'act_norm_max_over_median': float(norm.max() / norm.median()),
                   'act_norm_top1pct_share': float(norm.sort().values[-max(1, len(norm) // 100):].sum() / norm.sum())}
            for m in ms:
                row[f'outlier_ratio_m{m}'] = float((score > m * score.mean()).float().mean())
            #how much the two rankings disagree -> share of wanda's pruned weights that magnitude would also prune
            for s in (0.25, 0.5, 0.75):
                k = row_counts(W.shape[0], round(s * W.numel()))
                dm = prune_rows(W.clone(), mag, k)
                dw = prune_rows(W.clone(), score, k)
                row[f'mask_overlap_s{int(s * 100)}'] = float((dm & dw).sum() / dw.sum())
                #the activation-weighted importance each rule removes, as a share of the matrix total
                row[f'removed_score_share_mag_s{int(s * 100)}'] = float(score[dm].sum() / score.sum())
                row[f'removed_score_share_wanda_s{int(s * 100)}'] = float(score[dw].sum() / score.sum())
                del dm, dw
            hists[f'{i}.{p}'] = (np.histogram(torch.log10(mag.flatten() + 1e-12).cpu().numpy(), HIST_BINS)[0],
                                 np.histogram(torch.log10(score.flatten() + 1e-12).cpu().numpy(), HIST_BINS)[0])
            proj_rows.append(row)
        allscores = torch.cat(block_scores)
        brow = {'layer': i}
        for m in ms:
            #owl's layerwise outlier ratio -> share of the block's scores above m x the block's mean score
            brow[f'outlier_ratio_m{m}'] = float((allscores > m * allscores.mean()).float().mean())
        block_rows.append(brow)
        return []

    layerwise(model, ids, cfg, process, propagate='dense')
    return sq_store, pd.DataFrame(proj_rows), pd.DataFrame(block_rows), hists


@torch.no_grad()
def block_influence(model, cfg, ids):
    #shortgpt's block influence on the dense residual stream. a block whose output points the same way as its input
    #(cos near 1, bi near 0) changes the representation little. the first token is a massive-activation sink in qwen,
    #so the mean without it is saved next to the measure as a diagnostic
    rows = []

    def process(i, layer, X, h, out_dense):
        cos = torch.nn.functional.cosine_similarity(h.float(), out_dense.float(), dim=-1) #[n, L]
        rows.append({'layer': i, 'block_influence': float((1 - cos).mean()),
                     'block_influence_no_first_token': float((1 - cos[:, 1:]).mean())})
        return []

    layerwise(model, ids, cfg, process, propagate='dense')
    return pd.DataFrame(rows)


@torch.no_grad()
def p3_isolated(model, cfg, ids, sq_store, base_nll):
    rows = []
    for S in cfg['p3']['targets']:
        for i, layer in enumerate(model.model.layers):
            saved = {}
            for p in cfg['projections']:
                W = projection(layer, p).weight.data
                saved[p] = W.clone()
                prune_rows(W, wanda_score(W, sq_store[f'{i}.{p}'].to(W.device)), row_counts(W.shape[0], round(S * W.numel())))
            nll = mean_nll(model, ids, cfg['nll_batch'])
            for p in cfg['projections']:
                projection(layer, p).weight.data.copy_(saved[p])
            rows.append({'target': S, 'layer': i, 'calib_nll': nll, 'delta_nll': nll - base_nll})
            print(f'[sensitivity] p3 S={S} block {i}: dnll {nll - base_nll:+.5f}', flush=True)
    return pd.DataFrame(rows)


@torch.no_grad()
def q3_probes(model, cfg, ids, base_nll):
    units = eligible(model, cfg)
    err_rows, probe_rows, search_rows = [], [], []
    for b in cfg['q3']['bits']:
        recs, search, _, scales = quantize_model(model, cfg, ids, {n: b for n, *_ in units}, awq=True, apply=False,
                                                 keep_scales=True)
        for r in recs:
            err_rows.append({'bits': b, **{k: r[k] for k in ('name', 'layer', 'proj', 'rel_out_err', 'out_err', 'packed_bytes')}})
        for s in search:
            search_rows.append({'bits': b, **{k: s[k] for k in ('layer', 'group', 'alpha', 'loss_best', 'loss_rtn')}})
        for n, i, p, m in units:
            W0 = m.weight.data.clone()
            m.weight.data.copy_(effective_weight(W0, b, cfg['group_size'], scales[n]))
            nll = mean_nll(model, ids, cfg['nll_batch'])
            m.weight.data.copy_(W0)
            probe_rows.append({'bits': b, 'name': n, 'layer': i, 'proj': p, 'calib_nll': nll, 'delta_nll': nll - base_nll})
        print(f'[sensitivity] q3 probes at {b} bits done', flush=True)
    return pd.DataFrame(err_rows), pd.DataFrame(probe_rows), pd.DataFrame(search_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task1.yaml')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'sensitivity'
    todo_bi, todo_probes = not (out / 'block_influence.csv').exists(), not (out / 'done.json').exists()
    if not (todo_bi or todo_probes):
        print('[sensitivity] already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg['seed'])
    model = load_model(cfg)
    ids, rows = token_block(cfg, 'calibration')

    if todo_bi:
        t = wall_timer()
        bi = block_influence(model, cfg, ids)
        cuda_sync()
        bi.to_csv(out / 'block_influence.csv', index=False)
        save_json(out / 'block_influence_meta.json', {'time_s': t(), 'calibration_rows': rows, 'env': env_info()})
        print('[sensitivity] block influence', [round(x, 4) for x in bi.block_influence], flush=True)
    if not todo_probes:
        return
    timing = {}

    t = wall_timer()
    base_nll = mean_nll(model, ids, cfg['nll_batch'])
    timing['base_nll_s'] = t()

    t = wall_timer()
    sq_store, proj_stats, block_stats, hists = dense_statistics(model, cfg, ids)
    cuda_sync()
    timing['dense_statistics_s'] = t()
    proj_stats.to_csv(out / 'projection_stats.csv', index=False)
    block_stats.to_csv(out / 'block_outlier_ratios.csv', index=False)
    np.savez_compressed(out / 'score_histograms.npz', bins=HIST_BINS, names=np.array(list(hists)),
                        magnitude=np.stack([h[0] for h in hists.values()]), wanda=np.stack([h[1] for h in hists.values()]))

    t = wall_timer()
    p3 = p3_isolated(model, cfg, ids, sq_store, base_nll)
    timing['p3_isolated_s'] = t()
    p3.to_csv(out / 'p3_isolated_loss.csv', index=False)

    t = wall_timer()
    q3_err, q3_probe, q3_search = q3_probes(model, cfg, ids, base_nll)
    timing['q3_probes_s'] = t()
    q3_err.to_csv(out / 'q3_output_error.csv', index=False)
    q3_probe.to_csv(out / 'q3_isolated_loss.csv', index=False)
    q3_search.to_csv(out / 'q3_awq_search.csv', index=False)

    save_json(out / 'done.json', {'base_calib_nll': base_nll, 'calibration_rows': rows, 'timing_s': timing,
                                  'probes': {'p3_isolated': len(p3), 'q3_isolated': len(q3_probe)}, 'env': env_info()})
    print('[sensitivity] done', timing)


if __name__ == '__main__':
    main()
