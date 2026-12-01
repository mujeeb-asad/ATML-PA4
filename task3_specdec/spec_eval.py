from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from common.utils import append_jsonl, cuda_sync, env_info, load_yaml, read_jsonl, repo_path, save_json
from task3_specdec.merge import merged_draft, unmerged_draft
from task3_specdec.models import chat_ids, eos_ids, load_model, load_tokenizer, test_set
from task3_specdec.sampler import HFStepper, speculative, target_only

#steps 2 and 6 -> timed exact speculative decoding vs target-only generation, batch 1, temperature 1, top-p 1.
#  primary    120 prompts x gamma {2, 4} x 2 repetitions, 64-token cap, stop at eos. every speculative run has an
#             adjacent target-only run on the same prompt; which of the two goes first alternates with prompt and
#             repetition, and the draft order is reversed in the second repetition (counterbalancing). the same
#             sampling seed per (prompt, repetition) for every draft
#  throughput first 24 gsm8k prompts, exactly 64 new tokens ignoring eos (timing only)
#  cost       isolated single decode steps of draft and target and one target verification of gamma + 1 tokens,
#             at several prompt lengths (warm, synchronised, many reps) -> c and v_gamma for the cost model
#  unmerged   one adapter kept unmerged (lora wrapper) on the throughput prompts at gamma 4 and in the step costs
#each round is split by synchronised timers into draft proposal, target verification, acceptance / residual sampling
#and cache rollback; prefill and the remaining host time are kept separately. peak allocated memory per run


def sync():
    torch.cuda.synchronize()


def draft_model(cfg, name):
    if name == 'original':
        return load_model(cfg, 'draft')
    if name.startswith('unmerged:'):
        return unmerged_draft(cfg, name.split(':', 1)[1])
    return merged_draft(cfg, name)


def one(mode, target, draft, ids, gamma, cap, eos, seed, stop):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    if mode == 'spec':
        new, st = speculative(HFStepper(target), HFStepper(draft), ids, gamma, cap, eos, gen, stop_at_eos=stop, sync=sync)
    else:
        new, st = target_only(HFStepper(target), ids, cap, eos, gen, stop_at_eos=stop, sync=sync)
    st['peak_allocated_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
    st.pop('logp_target', None)
    times = st.pop('times')
    return new, {**st, **{f't_{k}': v for k, v in times.items()}}


@torch.no_grad()
def step_costs(cfg, target, drafts, tok, prompts):
    #isolated costs -> one decode step (1 new token on a cached prompt) and one verification pass (gamma + 1 tokens)
    rows = []
    base = chat_ids(tok, prompts[0]['text'] + ' ' + ' '.join(p['text'] for p in prompts[1:20]))
    for L in cfg['cost_lengths']:
        ids = base[:L]
        for name, model in [('target', target)] + list(drafts.items()):
            for n_new in ([1] + [g + 1 for g in cfg['gammas']] if name == 'target' else [1]):
                st = HFStepper(model)
                st.feed(ids, keep=1)
                times = []
                for r in range(cfg['cost_warmup'] + cfg['cost_reps']):
                    sync()
                    t = time.perf_counter()
                    st.feed(ids[-n_new:], keep=n_new) #n_new more tokens on top of the cached prompt
                    sync()
                    if r >= cfg['cost_warmup']:
                        times.append((time.perf_counter() - t) * 1000)
                    st.crop(L)
                tt = torch.tensor(times)
                rows.append({'model': name, 'prompt_tokens': L, 'tokens_fed': n_new, 'mean_ms': float(tt.mean()),
                             'std_ms': float(tt.std()), 'median_ms': float(tt.median()), 'reps': len(times)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/task3.yaml')
    ap.add_argument('--drafts', nargs='+', required=True)
    ap.add_argument('--worker', default='0')
    ap.add_argument('--unmerged', default=None, help='run id whose adapter is also timed unmerged')
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = repo_path(cfg['results_dir']) / 'spec'
    out.mkdir(parents=True, exist_ok=True)
    runs_f = out / f'runs_worker{args.worker}.jsonl'
    done = {(r['phase'], r['draft'], r['gamma'], r['rep'], r['id'], r['mode']) for r in read_jsonl(runs_f)} if runs_f.exists() else set()
    tok = load_tokenizer(cfg)
    prompts = test_set(cfg)
    prompts = prompts[:cfg['limit_test']] if cfg['limit_test'] else prompts
    math24 = [p for p in prompts if p['domain'] == 'math'][:cfg['throughput_prompts']]

    t = time.perf_counter()
    target = load_model(cfg, 'target')
    eos = set(eos_ids(tok, target))
    setup = {'target_load_s': time.perf_counter() - t}
    drafts = {}
    for d in args.drafts + ([f'unmerged:{args.unmerged}'] if args.unmerged else []):
        t = time.perf_counter()
        drafts[d] = draft_model(cfg, d)
        setup[f'{d}_load_s'] = time.perf_counter() - t
    #warm the paths once (kernels, allocator) before any timed run, and time that warm-up separately
    t = time.perf_counter()
    for d, m in drafts.items():
        one('spec', target, m, chat_ids(tok, prompts[0]['text']), 4, 8, eos, 1, True)
    one('target', target, None, chat_ids(tok, prompts[0]['text']), None, 8, eos, 1, True)
    setup['warmup_s'] = time.perf_counter() - t

    def run(phase, d, gamma, rep, p, mode, stop, cap):
        key = (phase, d, gamma, rep, p['id'], mode)
        if key in done:
            return
        seed = 900_000 + 1000 * rep + prompts.index(p) #common to every draft and to the paired target-only run
        new, st = one(mode, target, drafts.get(d), chat_ids(tok, p['text']), gamma, cap, eos, seed, stop)
        append_jsonl(runs_f, {'phase': phase, 'draft': d, 'gamma': gamma, 'rep': rep, 'id': p['id'], 'workload': p['workload'],
                              'mode': mode, 'seed': seed, 'new_ids': new, **st})

    main_drafts = list(args.drafts)
    for rep in range(cfg['reps']):
        order = main_drafts if rep == 0 else main_drafts[::-1]
        for d in order:
            for gamma in (cfg['gammas'] if rep == 0 else cfg['gammas'][::-1]):
                for i, p in enumerate(prompts):
                    modes = ('spec', 'target') if (i + rep) % 2 == 0 else ('target', 'spec')
                    for mode in modes:
                        run('primary', d, gamma, rep, p, mode, True, cfg['speed_cap'])
                print(f'[spec {args.worker}] primary rep {rep} {d} gamma {gamma} done', flush=True)
        for d in order:
            for gamma in cfg['gammas']:
                for i, p in enumerate(math24):
                    for mode in (('spec', 'target') if (i + rep) % 2 == 0 else ('target', 'spec')):
                        run('throughput', d, gamma, rep, p, mode, False, cfg['speed_cap'])
    if args.unmerged:
        d = f'unmerged:{args.unmerged}'
        for i, p in enumerate(math24[:cfg['unmerged_prompts']]):
            for mode in (('spec', 'target') if i % 2 == 0 else ('target', 'spec')):
                run('unmerged', d, 4, 0, p, mode, False, cfg['speed_cap'])
    cost_f = out / f'step_costs_worker{args.worker}.csv'
    if not cost_f.exists():
        pd.DataFrame(step_costs(cfg, target, drafts, tok, prompts)).to_csv(cost_f, index=False)
    save_json(out / f'worker{args.worker}_meta.json', {'drafts': args.drafts, 'unmerged': args.unmerged, 'setup_s': setup,
                                                        'gpu': torch.cuda.get_device_name(0), 'env': env_info()})
    print(f'[spec {args.worker}] done', flush=True)


if __name__ == '__main__':
    main()
