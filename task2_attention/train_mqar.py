from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common.utils import cuda_sync, env_info, load_json, load_yaml, repo_path, save_json, set_seed
from task2_attention.mqar import KS, N_CLASSES, REGIMES, MQARModel, frozen, n_params, predict, summarise, train_stream

#one mqar training run -> (attention method, training K, training regime, seed), the fixed protocol from the manual:
#AdamW (peak lr 8e-4, weight decay 0.01), batch 32, 4,500 updates, 200 warm-up updates then linear decay to 15% of
#peak, global grad-norm clip 1.0, development evaluation and a checkpoint at updates 500 .. 4,500. the final checkpoint
#is evaluated on all nine frozen test sets (K x regime), and dense models also with test-time-only controls
#(the W = 64 window mask, and top-64 content selection). writes results/task2_attention/mqar/runs/<run>_s<seed>/


def stream_path(cfg, K, regime):
    return repo_path(cfg['data_dir']) / f'mqar_train_K{K}_{regime}.npz'


def prepare(cfg):
    #every training stream any run needs, generated once (deterministic generator) and checked example by example;
    #the frozen development and test files are re-checked and compared with the generator's own output
    need = {(r['k'], r['regime']) for r in cfg['runs'].values()}
    if 'b3' in cfg: #the b3 curriculum reads both of its streams
        need |= {(cfg['b3']['k'], cfg['b3']['first_regime']), (cfg['b3']['k'], cfg['b3']['then_regime'])}
    need = sorted(need)
    n = cfg['mqar']['batch'] * cfg['mqar']['updates']
    out = repo_path(cfg['data_dir'])
    out.mkdir(parents=True, exist_ok=True)
    for K, regime in need:
        p = stream_path(cfg, K, regime)
        if p.exists():
            continue
        arr = train_stream(K, regime, n)
        np.savez_compressed(p, **arr)
        print(f'[mqar] wrote {p.name}: {n} checked training examples', flush=True)
    from task2_attention.mqar import check_record, make_example
    checks = {}
    for split in ('development', 'test'):
        _, rows = frozen(split)
        for r in rows:
            check_record(r)
        #the frozen files must be exactly what the supplied generator produces for their ids
        same = 0
        for r in rows:
            g = make_example(r['split'], r['K'], r['regime'], int(r['id'].rsplit('-', 1)[1]))
            same += all(g[k] == r.get(k) for k in g) #every field the generator produces
        checks[split] = {'records': len(rows), 'invariants_ok': len(rows), 'identical_to_generator': same}
    save_json(repo_path(cfg['results_dir']) / 'mqar' / 'data_checks.json',
              {**checks, 'train_streams': [f'K{K}_{regime}' for K, regime in need], 'train_examples_each': n})
    print('[mqar] data checks', checks, flush=True)


def run_spec(cfg, name):
    #b1 / b2 runs come straight from the config. b3 runs are named b3_sw<switch> -> the dilated_k16 spec plus a
    #curriculum (first_regime for updates 1 .. switch, then_regime afterwards); 'regime' stays the final stream
    if name in cfg['runs']:
        return dict(cfg['runs'][name])
    b3 = cfg['b3']
    assert name.startswith('b3_sw'), f'unknown run {name}'
    switch = int(name[len('b3_sw'):])
    assert switch in b3['switch_candidates'], f'switch {switch} is not a b3 candidate'
    return {'attn': b3['attn'], 'k': b3['k'], 'regime': b3['then_regime'],
            'curriculum': {'first_regime': b3['first_regime'], 'switch': switch}}


def lr_at(u, m):
    #update u = 1 .. updates -> linear warm-up to the peak, then linear decay to final_lr_frac x peak at the last update
    if u <= m['warmup']:
        return m['lr'] * u / m['warmup']
    frac = (u - m['warmup']) / (m['updates'] - m['warmup'])
    return m['lr'] * (1 - (1 - m['final_lr_frac']) * frac)


def evaluate_all(model, sets, m, device, override=None):
    model.set_override(override)
    rows = []
    for (K, regime), arr in sets.items():
        correct, loss = predict(model, arr, m['eval_batch'], device)
        rows.append({'eval_K': K, 'eval_regime': regime, 'loss': loss, **summarise(correct, arr)})
    model.set_override(None)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task2.yaml')
    ap.add_argument('--run', help='run name from the config')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--prepare', action='store_true', help='generate and check the training streams only')
    ap.add_argument('--no-test', action='store_true', help='train and score development only (b3 candidates before selection)')
    ap.add_argument('--test-only', action='store_true', help='score the saved final checkpoint on the test sets (b3, after selection)')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.prepare:
        prepare(cfg)
        return
    spec, m = run_spec(cfg, args.run), cfg['mqar']
    run_id = f'{args.run}_s{args.seed}'
    out = repo_path(cfg['results_dir']) / 'mqar' / 'runs' / run_id
    ckpt_dir = repo_path(cfg['outputs_dir']) / 'mqar' / run_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.test_only:
        test_only(cfg, spec, m, run_id, out, ckpt_dir, device)
        return
    if (out / 'summary.json').exists():
        print(f'[{run_id}] already done')
        return
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(stream_path(cfg, spec['k'], spec['regime']))
    train = {k: data[k] for k in data.files}
    cur = spec.get('curriculum')
    if cur:
        #b3 -> updates 1 .. switch read the first_regime stream at the same example indices, the rest the final stream
        first = np.load(stream_path(cfg, spec['k'], cur['first_regime']))
        first = {k: first[k] for k in first.files}
    dev, _ = frozen('development')

    set_seed(args.seed) #initialisation; the data stream is identical for every seed and method
    model = MQARModel(m, spec['attn']).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2] #biases and norm gains, as in pa3
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': m['weight_decay']},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=m['lr'], betas=tuple(m['adam_betas']))

    curve, dev_rows, window = [], [], []
    B = m['batch']
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cuda_sync()
    t0 = time.perf_counter()
    train_time = 0.0
    for u in range(1, m['updates'] + 1):
        ts = time.perf_counter()
        model.train()
        sl = slice((u - 1) * B, u * B) #examples (u - 1) * 32 .. u * 32 - 1 of the stream
        src = first if cur and u <= cur['switch'] else train #b3 curriculum: the near stream first, then the mixed one
        tok = torch.from_numpy(src['tokens'][sl]).to(device)
        qp = torch.from_numpy(src['qpos'][sl]).to(device)
        ans = torch.from_numpy(src['answer'][sl]).to(device)
        logits = model(tok, qp)
        loss = F.cross_entropy(logits.reshape(-1, N_CLASSES), ans.reshape(-1)) #mean over the B x K query positions
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), m['clip'])
        lr = lr_at(u, m)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.step()
        cuda_sync()
        train_time += time.perf_counter() - ts
        window.append((loss.item(), float((logits.argmax(-1) == ans).float().mean()), float(gnorm)))
        if u % m['log_every'] == 0:
            w = np.array(window)
            curve.append({'update': u, 'train_loss': w[:, 0].mean(), 'train_acc': w[:, 1].mean(), 'grad_norm': w[:, 2].mean(),
                          'lr': lr, 'nonfinite_loss': int((~np.isfinite(w[:, 0])).sum())})
            window = []
        if u in m['checkpoints']:
            for r in evaluate_all(model, dev, m, device):
                dev_rows.append({'update': u, **r})
            torch.save(model.state_dict(), ckpt_dir / f'u{u}.pt')
            own = [r for r in dev_rows if r['update'] == u and r['eval_K'] == spec['k'] and r['eval_regime'] == spec['regime']][0]
            print(f'[{run_id}] update {u}: train loss {curve[-1]["train_loss"]:.4f}, dev acc ({spec["k"]}, {spec["regime"]}) {own["acc"]:.4f}', flush=True)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None

    if not args.no_test:
        test_rows = test_rows_for(model, spec, m, device)
        pd.DataFrame(test_rows).to_csv(out / 'test.csv', index=False)

    pd.DataFrame(curve).to_csv(out / 'curve.csv', index=False)
    pd.DataFrame(dev_rows).to_csv(out / 'dev.csv', index=False)
    save_json(out / 'summary.json', {'run': args.run, 'seed': args.seed, **spec, 'params': n_params(model),
                                     'updates': m['updates'], 'train_seconds': train_time, 'wall_seconds_incl_dev_eval': wall,
                                     'ms_per_update': 1000 * train_time / m['updates'], 'peak_allocated_mb': peak,
                                     'final_train_loss': curve[-1]['train_loss'], 'test_evaluated': not args.no_test,
                                     'env': env_info()})
    print(f'[{run_id}] done in {wall:.0f} s', flush=True)


def test_rows_for(model, spec, m, device):
    #the final checkpoint on all nine test sets, plus the test-time controls for dense models
    test, _ = frozen('test')
    rows = [{'control': 'none', **r} for r in evaluate_all(model, test, m, device)]
    if spec['attn'] == 'dense':
        for name, ov in (('test-time window mask W=64', ('window', m['window'])), ('test-time top-64 selection', ('topk', m['topk']))):
            rows += [{'control': name, **r} for r in evaluate_all(model, test, m, device, ov)]
    return rows


def test_only(cfg, spec, m, run_id, out, ckpt_dir, device):
    #b3 after selection -> the run already trained with --no-test; its update-4,500 checkpoint is scored on the test sets
    if (out / 'test.csv').exists():
        print(f'[{run_id}] test already done')
        return
    s = load_json(out / 'summary.json')
    model = MQARModel(m, spec['attn']).to(device)
    model.load_state_dict(torch.load(ckpt_dir / f'u{m["updates"]}.pt', map_location=device))
    pd.DataFrame(test_rows_for(model, spec, m, device)).to_csv(out / 'test.csv', index=False)
    s['test_evaluated'] = True
    s['test_evaluated_after_selection'] = True
    save_json(out / 'summary.json', s)
    print(f'[{run_id}] test scored from u{m["updates"]}.pt', flush=True)


if __name__ == '__main__':
    main()
