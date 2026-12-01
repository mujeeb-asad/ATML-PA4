# ATML PA4

Code, configs, logs and results for EE-5102/CS-6304 Programming Assignment 4 (Fall 2026). The analysis is in the separate PDF report; this repository has everything needed to reproduce its numbers.

## Repository layout

```text
configs/            base.yaml (seed) and one config per task, every reported setting lives here
common/             small shared helpers (config, json/jsonl io, seeding, timing, environment record)
datasets/           the course data repository (git submodule, atml-pa4-datasets), with the staff setup scripts
task1_compression/
    model.py          fp16 model loading, eligible projection enumeration, tied-weight and parameter checks
    data.py           calibration / development blocks, perplexity windows, hellaswag in lm-eval format
    evaluate.py       one scorer for perplexity, calibration nll and hellaswag; batch-1 latency and memory protocol
    calibrate.py      block-by-block calibration engine (captured projection inputs, output errors)
    prune.py          magnitude, wanda, 2:4, per-row masking, sequential pruning pipeline
    quantize.py       group-wise asymmetric quantizer, bit packing, awq-style scale search and folding
    allocate.py       p3 sparsity rule with exact zero matching, q3 byte-budget bit allocation
    sensitivity.py    calibration-only probes (score distributions, owl ratios, isolated losses, output errors)
    select_alloc.py   p3 / q3 candidate selection on the development set
    run_condition.py  one condition end to end (compression + shared evaluation)
    analysis.py       summary table, paired bootstrap intervals, budget checks, qualitative cases
    task1.ipynb       thin driver: runs the scripts in order, then builds the tables and figures
task2_attention/
    ops.py            dense, tiled (online softmax) and sdpa causal attention, sdpa backend detection
    part_a.py         a1 to a3: accuracy vs the fp32 reference, tiles, causality, edge cases, backends, timing / memory
    mqar.py           mqar data (frozen files, supplied generator, extra invariant checks) and the 2-block model
    train_mqar.py     one mqar run (fixed protocol), development checkpoints, test evaluation and test-time controls
    mqar_resources.py positions / pairs / state bytes at T = 256, forward-only operator sweep
    kvcache.py        kv quantizer, both group layouts, bit packing, byte accounting, eviction, residual rule
    part_c.py         c1 to c5 quality runs: fp16 reference checks, two eviction rules, two int4 layouts, hybrid
    kv_bench.py       c5 packed encode / decode and decode-step benchmark
    b3.py             b3 intervention: plan, development-only candidates, selection, test of the selected switch, comparison
    kv_int4_diag.py   post-hoc diagnostic of the int4 token-wise collapse (single-factor controls, key statistics)
    analysis.py       mqar and kv tables, paired bootstrap
    task2.ipynb       thin driver, then the tables and figures
task3_specdec/
    models.py         pinned target / draft, the chat format, prompt sets, answer scoring, lora wrapper and merging
    sampler.py        exact speculative sampling (one loop for the toy and the real models) and target-only sampling
    toy.py            markov chi-square validation (100,000 sequences) with the wrong-residual negative control
    checks.py         tokenizer / template agreement, split-prefill equivalence, cache consistency after rollback
    pool.py           frozen teacher-response pool (off-policy), split over two gpus
    distill.py        one distillation run (off- or on-policy), exact 256-token updates, full logs
    merge.py          adapters merged into fresh fp16 drafts, merged vs unmerged logit check
    banks.py          staff / speculative / own-student prefix banks with the staff position rule
    dist_metrics.py   forward / reverse kl, tv, greedy agreement, expected acceptance on common prefixes
    spec_eval.py      timed speculative vs target-only benchmark, step costs, unmerged-adapter timing
    accuracy.py       standalone answer quality of every model
    analysis.py       tables, bootstrap intervals, cost model, break-even
    qualitative.py    aligned matched-prompt cases decoded from the saved outputs (fixed selection rule)
    launch.py         two-gpu stage runner (one process per card)
    task3.ipynb       tables and figures from the saved results
run_kaggle.py       the runner used for task 3 (kaggle t4 x2): packages the code, pushes stage kernels, pulls results
run_modal.py        the runner used for tasks 1 and 2 (Modal, fixed GPU type per task)
deviations.md       every deviation from the manual and the open choices it leaves
report/             the pdf report's latex sources, report_stats.py (numbers no task script saves) and make_figures.py
results/            machine-readable per-condition and per-example results, tables, figures; taskN_executed.ipynb
                    are the executed notebooks
```

## Setup

```bash
git clone --recurse-submodules <this repository>
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python datasets/scripts/setup_data.py --public    # fixed public selections, pins hugging face commits
```

## Reproducing Task 1

```bash
modal run --detach run_modal.py --cpu --cmd "python datasets/scripts/setup_data.py --public"
modal run --detach run_modal.py --task task1 --smoke    # every code path on a few examples
modal run --detach run_modal.py --task task1            # the reported run
```

Without Modal, run the scripts in the order of `task1_compression/task1.ipynb` from the repository root.

## Reproducing Task 2

```bash
modal run --detach run_modal.py --task task2 --smoke     # every code path on tiny settings, under /pa4/smoke
modal run --detach run_modal.py --task task2 --parallel  # parts a, b (b1, b2) and c in parallel l4 containers, then the notebook
modal run --detach run_modal.py --b3 --smoke             # the b3 chain at smoke sizes
modal run --detach run_modal.py --b3                     # b3: plan, candidates, selection, test, comparison, tables
modal run --detach run_modal.py --gpu L4 --cmd "python -m task2_attention.kv_int4_diag --per-cell 2"   # post-hoc diagnostic
modal run --detach run_modal.py --task task2             # the notebook again: every script finds its work done, tables and figures
```

Without Modal, run the scripts in the order of `task2_attention/task2.ipynb`. Every script skips work already on disk.

## Reproducing Task 3

Task 3 ran on Kaggle (two T4 GPUs) through the Kaggle CLI:

```bash
python run_kaggle.py upload                                           # code and the data task 3 reads, as a private dataset
python run_kaggle.py push --name t3-smoke --stages setup distill eval analysis --smoke
python run_kaggle.py push --name t3-setup --stages setup              # checks, sampler validation, prefix banks, teacher pool
python run_kaggle.py push --name t3-distill --stages distill --after t3-setup
python run_kaggle.py push --name t3-rest --stages eval analysis --after t3-setup t3-distill
python run_kaggle.py pull --name t3-rest                              # results merged into results/
python -m task3_specdec.qualitative                                   # aligned cases from the saved outputs (cpu)
```

On a machine with two GPUs, `python -m task3_specdec.launch --stages setup distill eval analysis` runs the same stages directly. `task3_specdec/task3.ipynb` builds the tables and figures from `results/`.

## Report numbers

```bash
python report/report_stats.py     # paired intervals and checks the report quotes that no task script saves
python report/make_figures.py     # the report's figures, from saved results only
```

## Attribution

- `datasets/` is the course data repository, used unchanged.
- `task1_compression/data.py`: `hs_preprocess` and the query/continuation construction reproduce the lm-evaluation-harness `hellaswag` task (MIT licence), and `encode_pair` reproduces its `HFLM._encode_pair` token split, so that `acc` and `acc_norm` follow the harness convention.
- The Wanda scoring and sequential pipeline follow the Wanda reference implementation (Sun et al.); the AWQ scale candidates and normalisation follow AutoAWQ (Lin et al.); the outlier-ratio measure and its linear allocation follow OWL (Yin et al.); the block-influence measure follows ShortGPT (Men et al.). These are reimplemented, not copied.
- `task2_attention/mqar.py` calls the staff MQAR generator (`datasets/scripts/mqar_generator.py`) unchanged. The channel-wise-key / token-wise-value layout follows KIVI (Liu et al.) and the question-aware eviction score is a simplified fixed policy inspired by SnapKV (Li et al.), both reimplemented. `part_c.py` imports `apply_rotary_pos_emb` and `repeat_kv` from Hugging Face transformers (Apache 2.0).
- `task3_specdec/banks.py` reproduces the prompts, 192-token cap, chat format and position rule of the staff prefix-bank script (`datasets/scripts/setup_data.py --prefix-banks`), which cannot run under the pinned transformers version (`deviations.md`, Task 3, 1.1).
