from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm

#the report's figures, drawn only from saved results (results/task*/ and results/report/ from report_stats.py).
#nothing is rerun. one pdf per figure in results/report/, sized for the neurips text width (5.5 in)
#colour -> one fixed hue per method in the same order everywhere; line style is a second encoding (fp16 solid, fp32
#dashed; gamma 2 circles, gamma 4 squares), so nothing relies on colour alone

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'results'
OUT = RES / 'report'
T1, T2, T3 = RES / 'task1_compression', RES / 'task2_attention', RES / 'task3_specdec'
load_json = lambda p: json.loads(Path(p).read_text())

SLOT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
WIDTH = 5.5
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'legend.fontsize': 6,
    'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.3, 'lines.markersize': 3.5,
    'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
PROJ = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def tag(ax, s):
    ax.set_title(s, loc='left', fontweight='bold')


#---- task 1 ----

def task1_quality():
    s = pd.read_csv(T1 / 'summary_table.csv').set_index('condition')
    base = s.loc['base']
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.8))
    ax = axes[0]
    for (m, label), c, mk in zip([('magnitude', 'P1 magnitude'), ('wanda', 'P2 Wanda'), ('wanda_alloc', 'P3 nonuniform Wanda')],
                                 SLOT, ['o', 's', 'D']):
        g = s[s.method == m].sort_values('achieved_sparsity')
        ax.plot(g.achieved_sparsity, g.wikitext2_ppl, marker=mk, color=c, label=label)
    ax.plot(s.loc['p2_24', 'achieved_sparsity'], s.loc['p2_24', 'wikitext2_ppl'], '^', color=SLOT[3], label='Wanda 2:4')
    ax.axhline(base.wikitext2_ppl, color=INK2, ls='--', lw=0.8, label='FP16 base')
    ax.set(yscale='log', xlabel='eligible-weight sparsity', ylabel='WikiText-2 perplexity', xticks=[0.25, 0.5, 0.75])
    ax.legend(loc='upper left')
    tag(ax, '(a) pruning')
    ax = axes[1]
    for (m, label), c, mk in zip([('rtn', 'Q1 uniform'), ('awq', 'Q2 AWQ-style'), ('awq_mixed', 'Q3 mixed')], SLOT[4:], ['o', 's', 'D']):
        g = s[s.method == m].sort_values('packed_total_bytes')
        ax.plot(g.packed_total_bytes / 1e9, g.wikitext2_ppl, marker=mk, color=c, label=label)
    ax.plot(base.dense_fp16_total_bytes / 1e9, base.wikitext2_ppl, '*', color=INK, ms=6, label='FP16 base')
    ax.set(yscale='log', xlabel='total packed bytes (GB, with metadata)', ylabel='WikiText-2 perplexity')
    ax.set_yticks([16, 20, 25, 30, 40])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc='upper right')
    tag(ax, '(b) quantization')
    ax = axes[2]
    fam = {'magnitude': ('P1', SLOT[0], 'o'), 'wanda': ('P2', SLOT[1], 's'), 'wanda_alloc': ('P3', SLOT[2], 'D'),
           'wanda_24': ('2:4', SLOT[3], '^'), 'rtn': ('Q1', SLOT[4], 'o'), 'awq': ('Q2', SLOT[5], 's'), 'awq_mixed': ('Q3', SLOT[6], 'D')}
    for m, (label, c, mk) in fam.items():
        g = s[s.method == m]
        x, y = g.calib_nll - base.calib_nll, g.wikitext2_nll - base.wikitext2_nll
        keep = (x > 0) & (y > 0)
        ax.plot(x[keep], y[keep], mk, color=c, label=label, ls='none')
    lim = [1e-4, 20]
    ax.plot(lim, lim, ':', color=INK2, lw=0.8)
    ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='calibration $\\Delta$NLL (nats)', ylabel='WikiText-2 $\\Delta$NLL (nats)')
    ax.legend(ncol=2, loc='upper left', handletextpad=0.2, columnspacing=0.6)
    tag(ax, '(c) calibration vs held-out NLL')
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / 'fig_task1_quality.pdf')
    plt.close(fig)


def task1_alloc():
    sel = load_json(T1 / 'selection' / 'selected.json')
    sens = T1 / 'sensitivity'
    bi = pd.read_csv(sens / 'block_influence.csv').set_index('layer').block_influence
    iso = pd.read_csv(sens / 'p3_isolated_loss.csv')
    q_iso = pd.read_csv(sens / 'q3_isolated_loss.csv')
    fig = plt.figure(figsize=(WIDTH, 2.45))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1, 1], height_ratios=[1, 1], hspace=0.75, wspace=0.42)
    L = np.arange(28)
    mm = lambda v: (v - v.min()) / (v.max() - v.min())
    #(a) p3 sensitivity (min-max normalised, the quantity both rules read) and the selected block sparsities
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(L, mm(bi.to_numpy()), 'o-', color=SLOT[0], ms=1.8, lw=0.9, label='block influence')
    for S, c in ((0.5, SLOT[5]), (0.75, SLOT[1])):
        v = iso[iso.target == S].sort_values('layer').delta_nll.to_numpy()
        ax.plot(L, mm(v), 's-', color=c, ms=1.8, lw=0.9, label=f'isolated loss, {int(S * 100)}%')
    ax.set(ylabel='normalised', ylim=(-0.05, 1.05))
    ax.set_xticklabels([])
    ax.legend(fontsize=5.2, loc='upper right')
    tag(ax, '(a) P3 sensitivity')
    ax = fig.add_subplot(gs[1, 0])
    for S, key, c, label in [(0.5, 'p3_s50', SLOT[0], '50%: block infl., $\\lambda$ 0.08'),
                             (0.75, 'p3_s75', SLOT[1], '75%: isolated, $\\lambda$ 0.16')]:
        ax.plot(L, sel[key]['block_sparsity'], 'o-', color=c, ms=1.8, lw=0.9, label=label)
        ax.axhline(S, color=c, ls='--', lw=0.6)
    for b in (0.10, 0.85):
        ax.axhline(b, color=INK2, ls=':', lw=0.6)
    ax.set(xlabel='block', ylabel='block sparsity', ylim=(0.05, 0.9))
    ax.legend(fontsize=5, loc='lower center', handlelength=1.2)
    tag(ax, 'P3 selected allocation')
    grid = lambda d: np.array([[d[f'{l}.{p}'] for l in L] for p in PROJ], float)
    ylab = [p.replace('_proj', '') for p in PROJ]
    #(b) q3 sensitivity at 3 bits
    ax = fig.add_subplot(gs[:, 1])
    q3 = q_iso[q_iso.bits == 3].set_index('name').delta_nll.clip(lower=1e-5).to_dict()
    im = ax.imshow(grid(q3), aspect='auto', cmap='magma_r', norm=LogNorm(1e-4, 1e-1))
    ax.set(yticks=range(7), yticklabels=ylab, xlabel='block')
    ax.grid(False)
    cb = fig.colorbar(im, cax=ax.inset_axes([0, -0.3, 1, 0.045]), orientation='horizontal')
    cb.set_label('isolated calibration NLL increase at 3 bits', fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4)
    tag(ax, '(b) Q3 sensitivity')
    #(c) q3 bit maps
    cmap = ListedColormap([SLOT[7], SLOT[3], SLOT[2], SLOT[0]])
    norm = BoundaryNorm([1.5, 2.5, 3.5, 6, 9], cmap.N)
    axs = []
    for i, (key, title) in enumerate([('q3_b4', '(c) Q3 bits, 4-bit budget'), ('q3_b3', 'Q3 bits, 3-bit budget')]):
        ax = fig.add_subplot(gs[i, 2])
        im = ax.imshow(grid(sel[key]['bits']), aspect='auto', cmap=cmap, norm=norm)
        ax.set(yticks=range(7), yticklabels=ylab)
        ax.tick_params(axis='y', labelsize=5)
        ax.grid(False)
        if i == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('block')
        tag(ax, title)
        axs.append(ax)
    cb = fig.colorbar(im, cax=axs[1].inset_axes([0, -0.72, 1, 0.1]), ticks=[2, 3, 4, 8], orientation='horizontal')
    cb.set_label('bits per weight', fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4)
    fig.savefig(OUT / 'fig_task1_alloc.pdf')
    plt.close(fig)


#---- task 2 ----

IMPL = {'dense': ('dense', SLOT[0]), 'tiled': ('tiled (Python)', SLOT[1]), 'sdpa': ('SDPA', SLOT[2])}


def task2_attn():
    tim = pd.read_csv(T2 / 'part_a' / 'timing.csv')
    acc = pd.read_csv(T2 / 'part_a' / 'accuracy.csv')
    fb = tim[(tim['mode'] == 'forward+backward') & (tim.status == 'ok')]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.72))
    for impl, (label, c) in IMPL.items():
        for dt, ls in (('float16', '-'), ('float32', '--')):
            g = fb[(fb.impl == impl) & (fb.dtype == dt)].sort_values('L')
            kw = dict(color=c, ls=ls, marker='o' if dt == 'float16' else 's', ms=2.5,
                      label=f'{label} {"FP16" if dt == "float16" else "FP32"}')
            axes[0].plot(g.L, g.mean_ms, **kw)
            axes[1].plot(g.L, g.peak_allocated_mb, **kw)
            a = acc[(acc.impl == impl) & (acc.dtype == dt) & (acc.status == 'ok')].sort_values('L')
            if not (impl == 'dense' and dt == 'float32'): #the reference itself (error 0)
                axes[2].plot(a.L, a.dq_rel_fro, **kw)
    for ax, (yl, t) in zip(axes, [('fwd + bwd time (ms)', '(a) latency'), ('peak allocated (MiB)', '(b) memory'),
                                  ('relative error of dQ', '(c) gradient error')]):
        ax.set(xscale='log', yscale='log', xlabel='sequence length L', ylabel=yl, xticks=[256, 1024, 4096, 8192])
        ax.set_xticklabels(['256', '1k', '4k', '8k'])
        tag(ax, t)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=5.6, bbox_to_anchor=(0.5, -0.04), columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / 'fig_task2_attn.pdf')
    plt.close(fig)


ROWS = [('dense_k4', 'none'), ('dense_k8', 'none'), ('dense_k16', 'none'), ('dense_k16_near', 'none'),
        ('dense_k16', 'test-time window mask W=64'), ('window_k4_near', 'none'), ('window_k8_near', 'none'),
        ('window_k16_near', 'none'), ('window_k16_mixed', 'none'), ('linear_k4', 'none'), ('linear_k8', 'none'),
        ('linear_k16', 'none'), ('dilated_k4', 'none'), ('dilated_k16', 'none'), ('b3_sw1000', 'none')]
NAMES = {'dense': 'dense', 'window': 'window', 'linear': 'linear', 'dilated': 'local/dilated', 'b3': 'B3 curriculum'}


def task2_mqar():
    t = pd.read_csv(T2 / 'mqar' / 'test_summary.csv')
    mix = t[t.eval_regime == 'mixed']
    bins = ['acc_d0_32_mean', 'acc_d32_64_mean', 'acc_d64_128_mean', 'acc_d128_256_mean']
    grid, labels = [], []
    for run, ctrl in ROWS:
        r = mix[(mix.run == run) & (mix.control == ctrl)].set_index('eval_K')
        grid.append([r.loc[K, b] for K in (4, 8, 16) for b in bins])
        x = r.iloc[0]
        regime = 'near then mixed' if run.startswith('b3') else x.train_regime
        label = f'{NAMES[run.split("_")[0]]}, K={x.train_K}, {regime}'
        labels.append(label + (' + test W=64' if ctrl != 'none' else ''))
    grid = np.array(grid)
    fig = plt.figure(figsize=(WIDTH, 3.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.5, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    im = ax.imshow(grid, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f'{grid[i, j]:.2f}', ha='center', va='center', fontsize=4.6, color='w' if grid[i, j] < 0.6 else 'k')
    ax.set(yticks=range(len(labels)), yticklabels=labels,
           xticks=range(12), xticklabels=[f'{lo}-{hi}' for _ in range(3) for lo, hi in ((0, 32), (32, 64), (64, 128), (128, 256))])
    ax.tick_params(axis='both', labelsize=5.4)
    for j in (3.5, 7.5):
        ax.axvline(j, color='w', lw=1.5)
    for j, K in zip((1.5, 5.5, 9.5), (4, 8, 16)):
        ax.text(j, -0.9, f'evaluated at K = {K}', ha='center', fontsize=6)
    ax.set_xlabel('source-query distance bin (positions); mixed test sets')
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label('accuracy (mean of 3 seeds)', fontsize=6)
    tag(ax, '(a)')
    ax.title.set_position((-0.33, 1.0))
    #(b) training loss at K = 16
    cur = pd.read_csv(T2 / 'mqar' / 'curves.csv')
    ax = fig.add_subplot(gs[1, 0])
    spec = [('dense_k16', 'dense mixed', SLOT[0], '-'), ('dense_k16_near', 'dense near', SLOT[0], '--'),
            ('window_k16_near', 'window near', SLOT[1], '--'), ('window_k16_mixed', 'window mixed', SLOT[1], '-'),
            ('dilated_k16', 'local/dilated mixed', SLOT[6], '-'), ('b3_sw1000', 'B3 (near then mixed)', SLOT[2], '-')]
    for run, label, c, ls in spec:
        g = cur[cur.run == run].groupby('update').train_loss.mean()
        ax.plot(g.index, g.values, color=c, ls=ls, lw=1, label=label)
    for seed, g in cur[cur.run == 'linear_k16'].groupby('seed'):
        ax.plot(g['update'], g.train_loss, color=SLOT[3], lw=0.8, label='linear mixed (each seed)' if seed == 6304 else None)
    ax.axhline(np.log(16), color=INK2, ls=':', lw=0.7)
    ax.text(4600, np.log(16) * 0.55, 'ln 16', fontsize=5.3, va='center')
    ax.set(yscale='log', xlabel='update', ylabel='training loss (K = 16)', ylim=(1e-4, 8), xlim=(0, 5000))
    ax.legend(fontsize=5.2, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.3), columnspacing=0.8, handlelength=1.4)
    tag(ax, '(b) learning curves, K = 16')
    #(c) b3 development curves
    dev = pd.read_csv(T2 / 'mqar' / 'dev_curves.csv')
    dev = dev[(dev.eval_K == 16) & (dev.eval_regime == 'mixed')]
    ax = fig.add_subplot(gs[1, 1])
    for run, label, c in [('dilated_k16', 'baseline (mixed only)', SLOT[6]), ('b3_sw1000', 'switch 1000 (selected)', SLOT[2]),
                          ('b3_sw2000', 'switch 2000', SLOT[3]), ('b3_sw3000', 'switch 3000', SLOT[1])]:
        m = dev[dev.run == run].groupby('update').acc.agg(['mean', 'min', 'max'])
        ax.plot(m.index, m['mean'], 'o-', color=c, ms=2.5, lw=1, label=label)
        ax.fill_between(m.index, m['min'], m['max'], color=c, alpha=0.2, lw=0)
    ax.axhline(1 / 16, color=INK2, ls=':', lw=0.7)
    ax.set(xlabel='update', ylabel='dev accuracy', ylim=(0, 1))
    ax.legend(fontsize=5.4, loc='center right')
    tag(ax, '(c) B3 development selection')
    fig.savefig(OUT / 'fig_task2_mqar.pdf')
    plt.close(fig)


def task2_masks():
    #aligned generations for the 8 prompts fixed in configs/task2.yaml (kv_mask_save_ids): per prompt, one strip per
    #policy showing which context positions stay fp16 (eviction: retained; hybrid: its fp16 selection), the gold evidence
    #span in red, and each policy's greedy output to the right (green right, red wrong)
    rows = [json.loads(line) for line in (T2 / 'kv' / 'selection_masks.jsonl').open()]
    gold = {}
    for line in (T2 / 'kv' / 'per_prompt.jsonl').open():
        r = json.loads(line)
        gold[r['id']] = r['code']
    order = ['KV-2048-start-0-00', 'KV-4096-start-0-00', 'KV-2048-middle-0-00', 'KV-4096-middle-0-00',
             'KV-2048-middle-8-00', 'KV-4096-middle-8-00', 'KV-2048-end-0-00', 'KV-4096-end-0-00']
    methods = [('evict_sink_recent', 'sink + recent', SLOT[1]), ('evict_question', 'question-aware', SLOT[0]),
               ('hybrid', 'hybrid FP16', SLOT[2])]
    by = {(r['id'], r['method']): r for r in rows}
    fig, axes = plt.subplots(4, 2, figsize=(WIDTH, 3.4), gridspec_kw={'hspace': 0.75, 'wspace': 0.55})
    for ax, pid in zip(axes.T.flat, order):
        L = by[(pid, 'evict_question')]['L_ctx']
        ev = by[(pid, 'evict_question')]['evidence']
        img = np.ones((len(methods), L, 3))
        for i, (m, _, c) in enumerate(methods):
            kept = np.array(by[(pid, m)]['kept'])
            img[i, kept] = matplotlib.colors.to_rgb(c)
        ax.imshow(img, aspect='auto', interpolation='nearest', extent=(0, L, len(methods) - 0.5, -0.5))
        lo, hi = min(ev), max(ev) + 1
        pad = max(0, (L * 0.006 - (hi - lo)) / 2) #keep the span visible at print width
        ax.axvspan(lo - pad, hi + pad, color='#e34948', alpha=0.35, lw=0)
        ax.axvline((lo + hi) / 2, color='#e34948', lw=0.6, ymin=0.0, ymax=1.0)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([lab for _, lab, _ in methods], fontsize=5)
        ax.set_xticks([0, L])
        ax.set_xticklabels(['0', f'{L:,}'], fontsize=5)
        ax.tick_params(length=1.5, pad=1)
        ax.grid(False)
        ax.set_title(f'{pid.replace("KV-", "")}  (gold {gold[pid]})', fontsize=5.8, loc='left', pad=2)
        for i, (m, _, _) in enumerate(methods):
            out = by[(pid, m)]['output'].strip() or '(empty)'
            ok = out.startswith(gold[pid]) or gold[pid] in out[:8]
            ax.text(1.02, i, out[:8], transform=ax.get_yaxis_transform(), va='center', fontsize=5.2,
                    color='#008300' if ok else '#e34948', family='monospace')
    fig.text(0.5, 0.005, 'context position (tokens); red band: gold evidence span; coloured ticks: positions kept in FP16',
             ha='center', fontsize=5.8)
    fig.savefig(OUT / 'fig_task2_masks.pdf')
    fig.savefig(OUT / 'fig_task2_masks.png', dpi=200)
    plt.close(fig)


#---- task 3 ----

DRAFTS = {'original': ('original', INK2), 'off_policy_s6304': ('off 6304', SLOT[0]), 'off_policy_s6305': ('off 6305', SLOT[4]),
          'on_policy_s6304': ('on 6304', SLOT[1]), 'on_policy_s6305': ('on 6305', SLOT[3])}


def task3():
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.35))
    axes = axes.flatten()
    ax = axes[0]
    for run in ('off_policy_s6304', 'off_policy_s6305', 'on_policy_s6304', 'on_policy_s6305'):
        u = pd.read_csv(T3 / 'distill' / run / 'updates.csv')
        k = u.kl_per_token.rolling(10, min_periods=1).mean()
        ax.plot(u.tokens.cumsum() / 1000, k, color=DRAFTS[run][1], lw=0.9, ls='-' if 'off' in run else '--', label=DRAFTS[run][0])
    ax.set(yscale='log', xlabel='teacher-scored tokens (thousands)', ylabel='KL$(p_T\\|q)$ per token', ylim=(0.075, 0.6))
    ax.set_yticks([0.1, 0.2, 0.3, 0.5])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(fontsize=5.4, ncol=2, loc='upper center')
    tag(ax, '(a) distillation')
    ax = axes[1]
    bm = pd.read_csv(OUT / 't3_bank_vs_measured.csv')
    for _, r in bm.iterrows():
        ax.plot(r.expected_acceptance_teacher_pure, r.measured_accepted_per_examined, 'o' if r.gamma == 2 else 's',
                color=DRAFTS[r.draft][1], mfc='none' if r.gamma == 4 else DRAFTS[r.draft][1])
    lim = [0.855, 0.89]
    ax.plot(lim, lim, ':', color=INK2, lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel='expected acceptance, teacher bank', ylabel='measured acceptance')
    for d, (label, c) in DRAFTS.items():
        ax.plot([], [], 'o', color=c, label=label)
    ax.legend(fontsize=5.2, loc='upper left', ncol=2, columnspacing=0.6)
    tag(ax, '(b) bank vs trajectory')
    ax = axes[2]
    ci = pd.read_csv(T3 / 'spec_ratio_ci.csv')
    ci = ci[ci.phase == 'primary']
    for i, d in enumerate(DRAFTS):
        for g, off, mk in ((2, -0.15, 'o'), (4, 0.15, 's')):
            r = ci[(ci.draft == d) & (ci.gamma == g)].iloc[0]
            ax.errorbar(i + off, r.speed_ratio_mean, yerr=[[r.speed_ratio_mean - r.speed_ratio_lo], [r.speed_ratio_hi - r.speed_ratio_mean]],
                        fmt=mk, color=DRAFTS[d][1], mfc='none' if g == 4 else DRAFTS[d][1], ms=3, capsize=1.5, lw=0.8)
    ax.axhline(1, color=INK, lw=0.8)
    ax.set(xticks=range(5), ylabel='speed ratio')
    ax.set_xticklabels([v[0] for v in DRAFTS.values()], fontsize=6)
    ax.plot([], [], 'o', color=INK2, label='$\\gamma$ = 2')
    ax.plot([], [], 's', color=INK2, mfc='none', label='$\\gamma$ = 4')
    ax.legend(fontsize=5.4, loc='lower left')
    tag(ax, '(c) measured speed')
    ax = axes[3]
    ss = pd.read_csv(T3 / 'spec_summary.csv')
    ss = ss[(ss.phase == 'primary') & (ss.workload == 'all')].set_index(['draft', 'gamma'])
    parts = [('prefill_s', 'prefill'), ('draft_s', 'draft proposal'), ('verify_s', 'target verification'),
             ('accept_s', 'accept/residual'), ('rollback_s', 'rollback/advance'), ('host_s', 'host')]
    cols = [SLOT[6], SLOT[1], SLOT[0], SLOT[2], SLOT[3], SLOT[4]]
    bars = [('original', 2), ('original', 4), ('on_policy_s6304', 2), ('on_policy_s6304', 4)]
    for i, key in enumerate(bars):
        r, bottom = ss.loc[key], 0.0
        for (col, label), c in zip(parts, cols):
            ax.bar(i, r[col], bottom=bottom, color=c, width=0.65, label=label if i == 0 else None)
            bottom += r[col]
        ax.plot([i - 0.38, i + 0.38], [r.target_s] * 2, color=INK, lw=1.2, label='target-only' if i == 0 else None)
    ax.set(xticks=range(4), ylabel='time per request (s)', ylim=(0, 2.0), xlim=(-0.5, 6.6))
    ax.set_xticklabels([f'{"orig." if d == "original" else "on"}\n$\\gamma$ {g}' for d, g in bars], fontsize=6)
    ax.legend(fontsize=5.2, loc='center right', handlelength=1)
    ax.grid(axis='x', visible=False)
    tag(ax, '(d) time per request')
    fig.tight_layout(w_pad=1.2, h_pad=1.4)
    fig.savefig(OUT / 'fig_task3.pdf')
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    task1_quality()
    task1_alloc()
    task2_attn()
    task2_mqar()
    task2_masks()
    task3()
    print('[make_figures] done')
