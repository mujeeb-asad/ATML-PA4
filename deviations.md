# Deviations and reporting details

A factual record of where the runs differ from the PA4 manual, the open choices the manual leaves to us, and the measured numbers behind each choice. The manual asks the report to state "implementation constraints and deviations, including unsupported kernels, memory exhaustion, unsuccessful training, numerical failures and evaluation truncation"; everything under "Deviations" falls under that sentence. Open choices are not deviations: the manual leaves them to us and asks that they be specified.

## Setup

| Setting | Task 1 (compression) |
|---|---|
| GPU (Modal) | L4 (Ada, 24 GB), one card type for every reported Task 1 number; conditions may run in separate containers on separate physical cards of this type. The calibration-only sensitivity probes ran on an L40S (see section 1). |
| Container | 4 CPU cores, 16 GiB RAM |
| Software | torch 2.8.0 (cu128), transformers 4.57.1, huggingface_hub 0.36.2; exact versions saved in every `summary.json` (`env`) |
| Model | `Qwen/Qwen2.5-1.5B` base, commit from `datasets/data/local_source_revisions.json` (copied to `results/task1_compression/`) |
| Precision | FP16 weights and activations, PyTorch SDPA attention (`attn_implementation='sdpa'`); log-softmax for scoring in FP32 |
| Data | staff manifests prepared by `datasets/scripts/setup_data.py --public` (data repo pinned as a git submodule) |
| Seed | 6304 |

## Task 1

### 1. Deviations from the prescribed setup

None at the time of writing.

Card split within Task 1 (decided): the calibration-only sensitivity probes (`results/task1_compression/sensitivity/`, 56 P3 and 784 Q3 probes, 1,985 s in total) ran on an L40S and are kept. Every later Task 1 run (development selection, all 18 conditions, analysis) runs on L4s. Probe values do not depend on the card beyond FP16 rounding; the probe stage's time, part of the reported selection effort, is an L40S time and is labelled as such. `done.json` records the card. The 18 final conditions run in parallel, one L4 container each (`run_modal.py --task task1 --parallel`). Batch-1 decode is bound by the host CPU's kernel-launch speed, and the parallel containers landed on different hosts (decode about 1.35 s on some, 2.1 s on others, for identical dense FP16 work), so every condition's latency was re-timed one after another in a single L4 container (`latency_rerun.py`, base timed again at the end as a steadiness check). The reported latency is that same-host measurement; the parallel-run numbers stay in each `summary.json` as `latency_separate_hosts`. Quality, storage and memory are unaffected.

### 2. Open choices the manual leaves to us

#### 2.1 Order of work (selection before any held-out number)

The P3 and Q3 candidate sets and the selection criterion are fixed in `configs/task1.yaml`. The notebook runs the sensitivity probes (`sensitivity.py`, calibration set only) and the development selection (`select_alloc.py`, 32-sequence development set) before the first WikiText-2, C4 validation or HellaSwag evaluation of any model, including the FP16 baseline.

#### 2.2 Pruning pipeline

- Per output row: every row of a matrix loses the same number of weights (s x d_in is an integer for s in {0.25, 0.5, 0.75} and d_in in {1536, 8960}). Ties are broken by column index (stable sort).
- Magnitude, Wanda and 2:4 share one block-by-block pipeline (`calibrate.layerwise`, `propagate='compressed'`), following the Wanda reference code:
  - each block's inputs come from the already pruned earlier blocks;
  - all seven projections of a block are scored on inputs captured before any of them is pruned.
- Wanda's input norm ||X_j||_2 is taken over all 65,536 calibration tokens (128 x 512).
- Magnitude does not use the activations. It runs through the same pipeline only so that its layer-output errors are measured the same way.
- Layer-output error is per eligible matrix: ||X W_new^T - X W^T||_F^2 / ||X W^T||_F^2 on that matrix's calibration inputs, computed in FP32. Each condition also reports a pooled version (summed errors over summed reference energy).

#### 2.3 Quantizer conventions (identical for Q1, Q2, Q3)

| Item | Choice |
|---|---|
| Grouping | 128 consecutive input columns of one output row |
| Range | asymmetric min/max of the group, no clipping search |
| Scale | s = (w_max - w_min) / (2^b - 1), floored at 6.104e-5 (smallest normal FP16) and stored as FP16; the stored FP16 value is the one used to quantize |
| Zero-point | z = clip(round(-w_min / s), 0, 2^b - 1), stored as uint8 (1 byte) |
| Rounding | round half to even (`torch.round`) |
| Reconstruction | w_hat = s (clip(round(w / s) + z, 0, 2^b - 1) - z), held in FP16 for evaluation (fake quantization) |
| Packing | integer codes bit-packed little-endian, row-major. One group is 16 x b bytes, so groups are byte aligned and no padding occurs for d_in in {1536, 8960}. Every packed buffer is unpacked and compared to the codes. |
| Bytes per matrix | d_out x (d_in / 128) x (16 b + 3) |
| Uncompressed part | embedding (tied with the LM head, counted once), RMSNorm weights, q/k/v biases: 233,518,592 parameters in FP16, identical in every condition |

No low-bit or sparse kernel is used. Every latency and memory number is dense FP16 execution. Packed and sparse byte counts are storage figures, computed from the actual packed buffers or nonzero counts.

#### 2.4 AWQ-style scaling (Q2, Q3): what is and is not reproduced

Reproduced from Lin et al. and the AutoAWQ reference:
- Per-channel activation statistic mean |x| over the calibration tokens.
- Candidate scales s = (mean |x|)^alpha, normalised by sqrt(max(s) x min(s)).
- Grid search over alpha minimising the output MSE of the scaled and quantized projections on calibration inputs. The grid is 0.0 to 1.0 in steps of 0.1 (11 points); alpha = 0 gives s = 1, i.e. plain Q1.
- One shared scale for projections that read the same input (q/k/v; gate/up).
- Folding of the inverse scale into the preceding operation:
  - q/k/v: into the `input_layernorm` weight;
  - gate/up: into the `post_attention_layernorm` weight;
  - down: into the `up_proj` output rows;
  - o: into the `v_proj` output rows and bias.
- Block inputs taken from the FP16 model.

Not reproduced:
- AWQ's weight clipping search. It would change the quantizer, which the manual requires to be identical across Q1, Q2 and Q3.
- The loss on the output of the whole attention or MLP module. Ours uses each projection's own output.
- The packed INT4 kernels and inference engine.

GQA detail for o_proj:
- In Qwen2.5-1.5B, v_proj has 256 output channels (2 KV heads) while o_proj reads 1,536 (12 query heads).
- The o_proj scale is therefore tied across the 6 query heads that read each KV head: the statistic is averaged over them, giving one scale per (KV head, dimension).
- This makes folding into v_proj algebraically exact, so no compensating FP16 scales need to be stored (0 extra bytes).
- AutoAWQ skips o_proj scaling when the v_proj and o_proj shapes differ; we scale it with tied scales instead.
- Folding is checked before rounding on every block (`fold_check.json`: relative error of the block output on the first calibration chunk).

#### 2.5 P3: nonuniform Wanda

| Item | Choice |
|---|---|
| Ranking rule | Wanda, unchanged from P2 (same pipeline, same per-row masking) |
| Allocation unit | one transformer block (its seven projections share the block's sparsity) |
| Sensitivity measures (candidates) | (a) block influence (ShortGPT, Men et al. 2024): mean over the 65,536 calibration tokens of 1 - cos(block input, block output) on the FP16 model, in FP32; (b) isolated loss: calibration NLL increase when only that block is Wanda-pruned at the target sparsity |
| Normalisation | u_l = minmax(sens_l) in [0, 1]; both rules read the same u_l, so they differ only in the mapping |
| Rule (a), linear (OWL's rule) | s_l = S - lambda (2 u_l - 1), mean-centred to S; spread 2 lambda at any S; lambda in {0.04, 0.08, 0.12, 0.16, 0.20} |
| Rule (b), temperature | kept fraction 1 - s_l = (1 - S) exp(u_l / T) / mean_k exp(u_k / T); multiplicative in the kept fraction, spread about (1 - S) / T for evenly spread u; T in {0.5, 0.75, 1, 2, 4}, chosen so the spreads cover the linear grid's range at both targets |
| After either rule | clipped to [0.10, 0.85], one common shift (bisection) so the zeros total S x N, then rounded to whole weights with the leftover spread one weight per matrix |
| Design (sequential, fixed before any development score) | stage 1: both measures under the linear rule; per target, the measure whose best lambda has the lower development NLL wins. Stage 2: the winning measure under the temperature rule. 3 of the 4 measure x rule cells, 15 candidates per target. Round 1 used lambda {0.04, 0.08, 0.12} and T {1, 2, 4}; at S = 0.75 both best values were on a grid edge, so round 2 added lambda {0.16, 0.20} and T {0.5, 0.75} at both targets (development data only, round 1 candidates reused). Every scored candidate is kept (`selection/p3_candidates.csv`, per-sequence development NLL in `p3_dev_per_sequence.csv`) |
| Round 3 (design switched to factorial) | in rounds 1 and 2 the stage 1 measure gap was inside the 95% paired-bootstrap CI over the 32 development sequences at both targets (S = 0.50: -0.0037 [-0.0094, +0.0020]; S = 0.75: -0.0088 [-0.0222, +0.0051]), so the skipped cells were filled in (isolated loss x temperature at S = 0.50, T in {0.5, 0.75} for block influence x temperature at S = 0.75; 7 candidates). Every target then has all 4 cells with the same 5-value grids, 20 candidates per target |
| Final choice | lowest development NLL over every scored P3 candidate of that target; `selection/config_at_freeze.yaml` is the config the choice was frozen under, written together with `selected.json` before any held-out evaluation |
| OWL outlier ratio | computed in the dense statistics pass (m in {3, 5, 7, 10}) and kept as a diagnostic only; replaced as a candidate measure by block influence before any development score existed |
| Card | block influence was computed on an L4 after the L40S probe stage (`sensitivity/block_influence_meta.json`); development selection on an L4 |
| Selection | lowest development NLL of the actually pruned model; the uniform P2 model is scored on the same set as a reference and is not selectable |
| Budget match | eligible zeros of P3 equal those of P2 exactly (`budget_checks.csv`) |

#### 2.6 Q3: mixed precision

| Item | Choice |
|---|---|
| Quantizer | the Q2 AWQ-style quantizer, with bits per projection; the scale search uses each member's own bit width |
| Allocation unit | one eligible projection (196 units) |
| Bits | {2, 3, 4, 8} |
| Sensitivity measures (candidates) | (a) isolated loss: calibration NLL increase when only that projection is replaced by its AWQ-quantized version at b bits, for every b; (b) output error: the projection's relative calibration output error at b bits |
| Rule | minimise the summed sensitivity subject to eligible packed bytes not exceeding uniform Q2 at 4 (or 3) bits. Solved with a Lagrangian sweep over a byte price, then greedy upgrades by sensitivity drop per extra byte that still fit. |
| Selection | lowest development NLL of the actually quantized model; uniform Q2 is scored as a reference |
| Budget match | total packed bytes (with metadata and the FP16 part) of Q3 are no larger than Q2's (`budget_checks.csv`) |

#### 2.7 Evaluation details

- **Perplexity:** the supplied windows are used as is. Every window is scored independently, its first token is context only, and each condition reports N, mean NLL and perplexity.
- **HellaSwag:**
  - Format: the lm-evaluation-harness `hellaswag` task (version 1.0): its `preprocess`, query `activity_label: ctx_a + ' ' + ctx_b.capitalize()`, continuation `' ' + ending`, and its context/continuation token split.
  - Metrics: `acc_norm` divides the summed log-likelihood by the ending's character count.
  - Scoring: our own scorer, not the harness.
- **Scoring check on the baseline:** batched padded scoring is compared with batch-1 scoring (`scoring_check` in `conditions/base/summary.json`).
- **Latency:**
  - Batch 1, prompt ids drawn with seed 6304 from ordinary text-token ids, identical for every condition.
  - Prefill is one forward over 512 or 2,048 tokens that also builds the KV cache.
  - Decode is 64 greedy single-token steps after an untimed 512-token prefill.
  - Each condition gets 3 warm-up and 10 timed repetitions, each between CUDA synchronisations; the unit is ms.
- **Peak memory:** `torch.cuda.max_memory_allocated` during the timed repetitions of each latency phase, and separately during compression and during evaluation.
- **Sparse storage estimate:** 1 mask bit per eligible weight plus 16 bits per nonzero, each matrix's mask padded to whole bytes. Reported next to dense FP16.

#### 2.8 Throughput settings (not fixed by the manual, identical for every condition)

These change only speed, memory, and FP16 rounding order. They are not deviations. Sizing: a full-batch probe (peak allocated, measured on an RTX PRO 6000; allocation does not depend on the card) gave weights 2.9 GB, scoring 32 x 512 tokens 26.0 GB, the 128 longest HellaSwag sequences (137 tokens) 27.6 GB, the Wanda pass 9.3 GB, the AWQ pass 6.8 GB. The FP16 and FP32 full-vocabulary logits (151,936 entries per token) dominate and scale with the batch, so the two scoring batches were halved for the L4's 24 GB. Measured on the L4 at the halved settings (`task1_compression/memory_probe.py`, peak allocated / reserved): scoring 16 x 512 14.5 / 14.8 GB, the 64 longest HellaSwag sequences 15.2 / 15.6 GB, the Wanda pass 9.3 / 11.6 GB, the AWQ pass 6.8 / 8.1 GB.

Scoring check (FP16 rounding of batch shape): on the smoke baselines, batched padded scoring and batch-1 scoring differed by at most 0.055 nats (RTX PRO 6000), 0.22 nats (L40S) and 0.085 nats (L4) in a sequence's summed log-likelihood (relative 1.7e-3, 2.2e-3 and 9.9e-4) over 14 sequences. The reported run records its own value in `conditions/base/summary.json`.

| Setting | Value |
|---|---|
| Sequences per block forward in calibration passes | 32 |
| Sequences per scoring forward (calibration, development, perplexity windows) | 16 |
| Sequences per HellaSwag scoring forward | 64 |
| Calibration tokens per FP32 error matmul | 16,384 |

### 3. Limitations to state with the results

- Isolated probes measure one block or projection at a time and miss interactions once many units are compressed.
- Quantization errors interact across blocks.
- Zeros and fake-quantized FP16 weights run through dense kernels, so no latency or VRAM saving follows from them.
- The 2:4 condition is a quality and representation study only; no sparse tensor core is used.

## Task 2

| Setting | Value |
|---|---|
| GPU (Modal) | L4 (Ada, 24 GB) for all three parts; parts and runs may use separate containers on separate cards of this type |
| Container | 4 CPU cores, 16 GiB RAM |
| Software | as Task 1; every result file records its environment |
| Part C model | `Qwen/Qwen2.5-1.5B-Instruct`, commit from the revision lock (`model_target`), FP16, SDPA |

### 1. Deviations from the prescribed setup

None at the time of writing.

### 2. Open choices the manual leaves to us

#### 2.1 Part A: exact attention operators

- **Inputs:** Q, K, V and the upstream gradient dO drawn from N(0, 1) with seed 6304, at B = 2, H = 4, d = 64. Every implementation and dtype sees the same tensors, and errors are measured against dense attention in FP32 on those tensors.
- **Dense:** explicit QK^T / sqrt(d) in the input dtype, a boolean causal mask, softmax with the row maximum subtracted, then multiplication by V.
- **Tiled:**
  - Query tiles × key tiles of 128 (the tile sweep also uses 32, 64 and 256), with the online-softmax update from the manual.
  - The running max, normaliser and accumulator are kept in FP32 for both dtypes (as FlashAttention does), and the output is cast back.
  - Key tiles lying entirely above the diagonal are skipped.
  - The forward pass holds one Bq × Bk score tile at a time. The backward pass is plain autograd, which stores every tile's intermediates, so its memory grows like the dense one. It is a correct reference of the algorithm, not a fused or memory-saving kernel.
- **SDPA:** the backend PyTorch dispatches by default is identified from the CUDA kernel names in a profiler trace. Each backend (flash, efficient, cuDNN, math) is also forced in turn, and whether it runs is recorded per dtype.
- **Edge cases:**
  - Q and K scaled by 1, 10 and 30, which produces extreme scores.
  - Rows whose every allowed key is masked (the first 16 keys of one batch element). For these, dense and tiled return 0 by convention; SDPA's output is recorded as it is.
- **Causality check:** every key and value after position t is perturbed, and outputs at or before t must not change.
- **Timing:** 3 warm-up and 10 timed repetitions, each between CUDA synchronisations. Forward-only runs under `no_grad`; forward + backward is a separate row. Peak allocated and reserved memory are reset before each condition's repetitions. Out-of-memory and unsupported conditions stay in the tables as rows.

#### 2.2 Part B: MQAR

- **Model:**
  - 2 pre-norm blocks with LayerNorm, d = 128, 4 heads of 32, and q/k/v/o projections without bias.
  - MLP 128 → 512 → 128 with GELU; learned token embeddings plus fixed sinusoidal positions; a final LayerNorm.
  - A linear head to the 64 value classes (ids 128 to 191). The loss is cross-entropy at the K query positions only.
  - 436,800 trainable parameters, identical for every attention operator.
- **Optimiser:** AdamW as prescribed. Weight decay applies to matrices only, with biases and norm gains excluded (the PA3 convention). Training is in FP32.
- **Data:**
  - Every run trains on the first 144,000 examples (4,500 × 32) of the supplied generator's training stream for its (K, regime), in index order.
  - The stream is identical across methods and seeds; the seed changes only the initialisation.
  - The frozen development (2,304) and test (9,216) files are checked against the generator's invariants plus the manual's extra ones (value ids only in value slots, keys only in key slots and query positions, filler elsewhere), and compared field by field with the generator's own output for their ids.
- **Evaluation:**
  - At updates 500 to 4,500, every development set (all K × regime) is scored and a checkpoint is saved.
  - The final checkpoint (update 4,500) is scored on all nine test sets: accuracy over all supervised query positions and per distance bin, using the stored source positions.
- **Attention variants:**
  - Window: j in [i − 63, i].
  - Local/dilated: 2 local heads plus 2 dilated heads at offsets {0, 4, ..., 252}.
  - Both run as an explicit dense boolean mask through SDPA. This is a correctness implementation that still does the full T × T score work.
  - Linear (ELU + 1, eps = 1e-6) materialises the prefix sums S [B, H, T, d, d], which is exact; a decoder would keep only the running state.
- **Test-time controls on dense models:**
  - The W = 64 mask (required).
  - Top-64 content selection (added for research question 2's "content-selected positions"). Each query keeps its 64 highest causal scores, computed after all scores, so the quadratic work remains.
- **Resource sweep:** the attention operator alone on fixed random q, k, v (B = 8, H = 4, d = 32, FP32), at T in {256, 1024, 4096, 8192}. The bytes each implementation materialises are recorded.
- **B3 intervention: a reachable-first curriculum for the local/dilated model at K = 16** (`task2_attention/b3.py`, `configs/task2.yaml` `b3`).
  - Motivation (B1/B2): `dilated_k16` and `window_k16_mixed` stay near the 1/K level even on near queries, while `window_k16_near` learns near queries by update 1,000 and `dense_k16` (mixed) only by update 2,000. In the mixed stream only about 21% of queries have d <= 64, the distances the local heads read directly.
  - Intervention: updates 1 to `switch` take their batches from the K = 16 near stream (same example indices), the rest from the baseline's own mixed stream. Model, optimiser, schedule, 4,500 updates, seeds and test sets are those of `dilated_k16`: 0 extra parameters (436,800), 0 extra persistent state, the same attended positions per query.
  - Development selection, fixed before training: `switch` in {1000, 2000, 3000}, the highest mean over the three seeds of development accuracy on (K = 16, mixed) at update 4,500, ties to the earlier switch. Candidates are trained with `--no-test`; only the selected switch is scored on the test sets afterwards (`--test-only` from the update-4,500 checkpoints). `mqar/b3/plan.json` (rule and prediction, with the time written) precedes `selection.json`, which precedes any B3 test file.
  - Prediction (in `plan.json`, written before training): near accuracy to at least 0.90; far accuracy at most about 0.25 to 0.32, assuming only queries with (d - 1) divisible by 4 are readable by a dilated head; mixed between 0.21 and 0.41 plus chance. The far ceiling in this prediction assumed one-hop access; over two layers a pair's information can first move 0 to 3 positions with a local head and then be read by an aligned dilated head, so every distance has a path. `mqar/b3/reach.csv` therefore splits accuracy into one-hop classes (local, aligned, unaligned) rather than reachability limits.

#### 2.3 Part C: KV cache

- **Prompt split:**
  - The supplied tokenizer's chat template is applied to the case's `user_text`. The template adds Qwen's default system message, and that is kept.
  - The context runs up to the first token that reaches into `QUESTION_BEGIN`. The suffix is the question plus the template tail that opens the assistant turn.
- **Evidence tokens:** context tokens whose character spans overlap the gold evidence span. Used for evaluation only; no policy sees them.
- **Shared flow per prompt:**
  1. One FP16 prefill of the full prompt.
  2. Each policy copies the first L_ctx cached positions and compresses them. This is the budget point.
  3. The suffix is fed on top: the logical rotary positions continue at L_ctx while the physical cache grows.
  4. Teacher-forced gold code on a copy of that cache, then free-running greedy generation (at most 16 new tokens).
- **FP16 reference:** the same split path, checked against one full forward (logits) and against `generate()` (tokens) on every prompt (C1).
- **Budget:** the manual's M_4(L_ctx) for the INT4 channel-wise reference. Both INT4 layouts' context bytes, counted from their packed buffers, are asserted equal to it.
- **Retention:**
  - One position set shared by every layer and head, stored as a bitmask of ceil(L_ctx / 8) bytes and counted in the eviction and hybrid totals.
  - Shared retention makes "evidence retained" one number per prompt.
- **Question-aware score:** the suffix tokens' query projections, rotated to their positions, give FP32 masked attention over the cached rotated keys. A context position's importance is its probability summed over layers, query heads and suffix queries. This is a simplified fixed policy inspired by SnapKV: no pooling and no per-head selection.
- **Eviction:**
  - The 8 sink and 64 most recent context positions are always kept.
  - Sink-plus-recent fills the remaining budget with the most recent other positions; question-aware fills it with the highest scores.
  - Both keep the largest count whose FP16 bytes plus the bitmask fit the budget.
- **Quantizer:**
  - Groups of 64, min/max, FP16 scale, and an FP16 offset equal to the group minimum (no integer zero-point).
  - Codes are round-to-nearest and bit-packed.
  - Channel layout: keys grouped along 64 tokens per channel, values along 64 features per token. Token layout: both along features.
  - Only complete 64-token blocks are quantized. For the INT4 layouts, the suffix and generated tokens join the FP16 residual and are quantized once 64 accumulate.
- **Hybrid:**
  - Sink + recent + highest-scored positions stay FP16. The other positions, in order, form complete 64-position groups at INT2 in the channel layout, and the last (count mod 64) of them stay FP16.
  - The FP16 count is the largest whose total bytes (FP16 payload, INT2 payload and metadata, the residual, the bitmask) fit the budget; every candidate count is checked, because the bytes are not monotone in it.
- **Decode-time tokens:** for eviction and hybrid, suffix and generated tokens stay FP16. Their bytes are reported separately (`decode_component_bytes`) and inside the total live bytes.
- **Metrics:**
  - Exact match of the first five-digit number in the decoded output.
  - Gold-code NLL over its digit tokens, teacher-forced.
  - Post-prefill KL(FP16 || policy) at the first answer position.
  - Mean KL along the teacher-forced positions.
  - Relative reconstruction error of K and V over the context.
  - Fraction of evidence tokens kept in FP16.
  - Times for compression, suffix prefill and decode, with the shared context prefill and scoring times reported separately.
  - Peak allocated memory.
- **Benchmark (C5):**
  - A real cache from a prefill of fixed random ids, at batch 1 and 8 and contexts 2,048 and 4,096.
  - Measured: INT4 channel/token packing, unpacking with dequantization, and one decode step on the FP16 cache vs the same step after unpacking. 3 warm-up and 10 timed repetitions.

### 3. Limitations to state with the results

- Eviction happens after a full FP16 prefill, so it does not lower the prefill's peak memory.
- Quantized values are dequantized into the FP16 cache before SDPA, so packed bytes are a storage figure; allocated GPU memory is reported separately.

### 4. Post-hoc diagnostic: the INT4 token-wise collapse

INT4 token-wise (keys and values grouped along features) scored 0 / 180 with degenerate repetitive outputs. After seeing this, `task2_attention/kv_int4_diag.py` checked whether it is an implementation error or a property of the method on this model. It is not a reported condition and changes no budget comparison. On the first two cases of every cell (36 prompts), through the unchanged Part C path plus single-factor controls (`results/task2_attention/kv/int4_diagnostic/`):

| Control | Exact match | Post-prefill KL |
|---|---|---|
| Part C `int4_token`, reproduced | 0 / 36 | 5.09 |
| keys token INT4, values FP16 | 0 / 36 | 4.91 |
| values token INT4, keys FP16 | 36 / 36 | 0.0004 |
| keys token INT8 (same grouping and code path) | 36 / 36 | 0.004 |
| keys token INT4 in groups of 32 / 16 features | 0 / 36 | 5.88 / 5.71 |
| keys token INT4, each head's 4 largest channels in FP16 | 0 / 36 | 4.92 |
| keys token INT4 after removing each channel's mean over the context | 36 / 36 | 0.007 |
| keys channel INT4 (Part C `int4_channel` layout) | 36 / 36 | 0.001 |

The keys alone cause it; the same code works at 8 bits, so grouping and packing are not at fault. Smaller groups and keeping outlier channels in FP16 do not help, while removing the per-channel mean does. On average 57% of the key energy (99.9% in layer 0) is a per-channel offset that is nearly constant over tokens. Attention is unchanged by a constant added to every score, so the useful signal is the small token-varying part. A token-wise group's range is set by the offsets, and its INT4 error is 19% of the token-varying part (median over layers and heads; 6.0 times it in layer 0) against 6.4% for the channel layout, and the score error is 0.27 of the score spread against 0.07.

## Task 3

| Setting | Value |
|---|---|
| Platform | Kaggle, two Tesla T4 (15 GB each), 4 CPU cores, 31 GB RAM, one card type for all of Task 3 |
| Software | Python 3.13 (Kaggle image), torch 2.8.0+cu126, transformers 4.57.1, huggingface_hub 0.36.2. Modal runs used Python 3.11 and torch 2.8.0+cu128. Every result file records its environment. |
| Models | `Qwen/Qwen2.5-1.5B-Instruct` (target, teacher) and `Qwen/Qwen2.5-0.5B-Instruct` (draft, student), commits from the revision lock, FP16, SDPA |
| Two GPUs | Each stage runs two job queues, one process per card (`task3_specdec/launch.py`). Each distillation run trains on one card. Each draft's speculative runs and their paired target-only runs share one card and one process. |

### 1. Deviations from the prescribed setup

#### 1.1 Reference prefix banks rebuilt in our code

The supplied `datasets/scripts/setup_data.py --prefix-banks` cannot run with the pinned transformers 4.57.1. It passes `generator=` to `model.generate()`, which raises `ValueError: The following model_kwargs are not used by the model: ['generator']`. The run log is kept in the Kaggle smoke output.

`task3_specdec/banks.py --kind reference` rebuilds the teacher and original-draft banks with the script's prompts (the 120 held-out prompts in the same order), 192-token cap, chat format and position rule (`random.Random(f'PA4-banks-v1:6304:{prompt_id}:{bank}')`, 8 + 8 + 16 + 16 positions). Two things differ from the script:
- **Seeds:** generation is batched, 30 prompts per call, with one recorded seed per batch. The script's per-prompt generator seeds cannot be honoured in this transformers version.
- **Two sampling variants:**
  - *Staff settings* (banks `teacher`, `original_draft`): temperature 1, top-p 1 and top-k 0 as the script sets them, and the checkpoints' `generation_config.json` `repetition_penalty: 1.1` left on, as the script's call would have sampled.
  - *Pure* (banks `teacher_pure`, `original_draft_pure`): every default off, the plain temperature-1 softmax the manual describes.
- **Primary variant (decided): the pure banks.** The exact-speculative bank samples the plain temperature-1 target law, so it can only be compared with a teacher bank drawn from that same law. Against `teacher_pure`, every consistency metric differs from the speculative bank by an interval that contains 0 (expected acceptance 0.8891 vs 0.8868, difference -0.0023 [-0.0132, 0.0084]); against the staff-settings `teacher` bank, four of six metrics differ (expected acceptance +0.0213 [0.0076, 0.0361], `results/task3_specdec/dist_consistency.csv`). The report uses `teacher_pure` and `original_draft_pure` as the primary teacher and original-draft banks, and reports the staff-settings banks alongside as the variant the staff script would have produced.

### 2. Open choices the manual leaves to us

- **Prompt format:**
  - The tokenizer's chat template with its default system message. The user turn is the raw GSM8K question or short-form instruction, and the generation prompt is opened.
  - Training, banks, accuracy and timing all use this same format, which is also the staff banks' format. Qwen2.5 has no thinking mode.
  - The two tokenizers are checked to give identical ids, chat text and template ids on all 120 test prompts and 20 training prompts.
- **Sampling:** temperature 1 and top-p 1, with top-k and the repetition penalty explicitly off (`PURE_SAMPLING` in `models.py`). This overrides the checkpoints' `generation_config.json` defaults (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1). EOS is either id in `generation_config.eos_token_id`.
- **Prompt schedule:**
  - Each category walks a permutation of its prompts seeded by the training seed, restarting when exhausted.
  - The next presentation comes from the category whose teacher-scored tokens are furthest behind its quota.
  - Both methods at one seed walk the same per-category order. How the two categories interleave can differ, because response lengths differ.
- **Teacher pool:** one teacher response per training prompt (all 800), generated once and shared by both seeds. Off-policy training cycles through it as prompts repeat. Generation is batched (32 prompts, one recorded seed per batch) and split across the two cards; the summed generation time is charged to off-policy training.
- **Update bucketing:**
  - Every optimizer update holds exactly 256 teacher-scored tokens, except the last (64 of the 40,000).
  - A response crossing a bucket boundary is split: its later tokens are scored by a fresh student forward after the update.
  - Each update's loss is its summed token KL divided by its own token count.
  - The learning rate is constant at 3e-4, since the manual sets no schedule. AdamW uses betas (0.9, 0.999) with weight decay 0.01 on the adapter matrices.
- **Objective:** KL(p_teacher || q_student) at every scored response prefix, over the full 151,936-entry vocabulary, in FP32. The prefix before an EOS token is supervised like any other.
- **LoRA:**
  - Our own wrapper: A is kaiming-uniform, B is zero, with A seeded by the training seed (identical initialisation for both methods at a seed).
  - Applied to q/k/v/o of all 24 layers, 1,081,344 parameters.
  - Merged as W + (alpha / r) B A, computed in FP32 and stored in FP16.
  - Merged checkpoints are rebuilt from the saved adapters whenever a later Kaggle kernel needs them; this is deterministic, and the merge time is measured.
- **On-policy rollouts:** one response at a time from the student at its current weights, batch 1, no gradient. The seed is the training seed × 1,000,003 + the presentation index.
- **Sampler:**
  - Batch 1, so the manual's padding check does not arise.
  - Both models prefill all but the last prompt token. Each round's proposal length is min(gamma, tokens left − 1); the last token of a capped response is one target step.
  - Validated on the Markov toy at 100,000 sequences:
    - required: gamma 2 on length-3 sequences, and the wrong-residual control;
    - also: gamma 1; gamma 4 on length-4 sequences (81 outcomes); a draft equal to the target; an EOS symbol;
    - on the real models: split-prefill equivalence, and cache consistency after rollbacks (a full forward reproduces every committed token's target log-probability).
- **Timed benchmark:**
  - Every speculative run has an adjacent target-only run on the same prompt and card. Which goes first alternates with prompt and repetition, and the draft (and gamma) order is reversed in the second repetition.
  - The sampling seed is shared per (prompt, repetition) across drafts.
  - Phase timers synchronise the GPU around each phase, which adds the same kind of overhead to both methods.
  - Card split: card 0 runs the original draft and both seed-6304 students, card 1 both seed-6305 students. Speed ratios are paired within a card.
- **Cost model:**
  - Isolated decode-step and verification-pass costs at prompt lengths 128, 256 and 512 (3 warm-up, 20 timed repetitions).
  - c = draft step / target step, and v_gamma = (gamma + 1)-token target pass / target step.
  - The projected speedup uses alpha = accepted / examined proposals from the primary benchmark. The break-even alpha is found on a 1e-5 grid.
- **Banks:**
  - The staff script gives the teacher and original-draft banks.
  - Our exact sampler gives the speculative bank (target + original draft, gamma 4, seed 6304 + 10007 j + 7 for prompt j).
  - Each merged student gives its own-rollout bank (batched, 30 prompts, one seed per batch).
  - All use the staff position rule, and records keep the producing checkpoint.
- **Distribution metrics:** token-weighted means over saved prefixes, computed from one forward per (bank, prompt) on the longest saved prefix.
- **Answer quality:**
  - Sampling as above, batched, two repetitions, seeds shared by all six models.
  - GSM8K answer: the last `\boxed{}` content, otherwise the last number in the response.
  - Short form: correct means the trimmed output equals the answer (case-insensitive for months). Compliant means the output is exactly one item of the requested format: a month name, an integer, or two upper-case letters.
- **Unmerged timing:** the off-policy seed-6304 adapter kept as a wrapper, at gamma 4 on the 24 throughput prompts, plus its isolated step cost.
