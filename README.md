# Design and Evaluation of GPU-Efficient Distributed Infrastructure for Large Language Model Inference

**CSCE 685 Directed Studies, final report** · Soumyadip Sarkar

> **Status (paused, in progress).** The serving framework is complete and tested. This
> report covers the kernel-level, precision, quality and batching experiments (E0–E3).
> The scaling, routing, fault-tolerance and simulation experiments (E4–E7) are
> implemented and scripted but not yet run. See
> [Experiment status](#9-experiment-status) and [Resuming the experiments](#10-resuming-the-experiments).

---

## Abstract

Serving a large language model (LLM) efficiently is a systems problem as much as a
modelling problem. Latency and throughput depend on numerical precision, on how
concurrent requests share the accelerator, and on how a gateway spreads requests
across model replicas. This project builds **`llmserve`**, a small but complete,
reproducible LLM serving stack. It contains:

1. a weight-only **INT8/INT4 quantizer**;
2. an inference **engine** with three batching policies (serial, request-level
   windowed batching, and iteration-level *continuous* batching) over a shared KV cache;
3. HTTP **model workers** that expose runtime telemetry;
4. an asynchronous **router** with four policies, including a *GPU-aware* policy that
   scores workers by estimated completion time from queue depth, batch occupancy,
   KV-cache headroom, model configuration and recent step latency;
5. a **discrete-event simulator**, calibrated from measured profiles and sharing the
   router's policy code;
6. a benchmark harness (trace generator, streaming load client, profiler, quality evaluation).

The experiments so far ran on an Apple M4 GPU. They show that the stock Hugging Face
grouped-query attention path was the dominant decode cost at realistic batch sizes:
replacing it with a GQA-aware kernel call makes decode steps **up to 10.9× faster**
with bit-identical outputs. Weight quantization cuts resident model memory by
**2.0× (INT8)** and **3.6× (INT4)**. Without fused low-bit kernels, however, the
per-step dequantization makes decode **2× (INT8) to 4× (INT4) slower** than FP16 at batch 1.
The gap narrows as batch size grows, because the dequantization cost is paid once
per step regardless of how many sequences are in the batch.
INT8 is quality-neutral (perplexity and ARC-Easy accuracy unchanged vs. FP32), while
round-to-nearest INT4 costs 21% perplexity and 2.3 ARC-Easy points. A 1.5B model at INT4 still beats
the 0.5B model at FP16 in less memory. Continuous batching reaches **2.3× the peak
throughput** of request-level batching and cuts median time-to-first-token by an order
of magnitude at moderate load. It also exposed an allocator pathology: the
ever-changing KV-cache shape made the GPU's caching allocator reserve more memory than
the machine has. A periodic cache release fixed it and raised throughput by about 35%.

---

## 1. Introduction and research question

LLM inference has two phases. **Prefill** processes the whole prompt in parallel and
produces the first token. **Decode** then generates one token per forward pass,
reading every model weight and the growing **key–value (KV) cache** each time. A single
decode step does very little arithmetic per byte moved, so one sequence leaves a GPU
mostly idle; batching many sequences into one forward pass amortizes the weight
reads. Serving systems therefore face coupled decisions:

* **Precision.** Lower-precision weights free memory, which can hold more KV cache and
  therefore larger batches, but may cost speed (dequantization) or quality.
* **Batching.** When to form batches, and whether sequences may join or leave a running
  batch, trades throughput against time-to-first-token (TTFT) and tail latency.
* **Routing.** A gateway that ignores worker state can send requests to a replica that
  is slow, saturated or out of KV memory.

The research question from the proposal:

> *How can quantization, dynamic batching, and GPU-aware distributed scheduling be
> combined to improve the latency, throughput, memory efficiency, and scalability of
> LLM inference while preserving useful model quality?*

## 2. Background and related work

* **Continuous batching.** Orca [1] introduced iteration-level scheduling, in which the
  batch is re-formed at every decode step. vLLM [2] added PagedAttention so the KV cache
  can be allocated without fragmentation. Sarathi-Serve [3] studies the prefill–decode
  interference that continuous batching creates.
* **Quantization.** LLM.int8() [4], GPTQ [5] and AWQ [6] show that 8-bit and 4-bit
  weights can keep quality close to FP16. Their speedups depend on fused low-bit GEMM
  kernels (bitsandbytes, Marlin, AWQ GEMM) that dequantize inside the matrix multiply.
* **Grouped-query attention (GQA)** [7] shares each KV head among *G* query heads,
  shrinking the KV cache *G*-fold (Qwen2.5-0.5B: 14 query heads, 2 KV heads, *G* = 7).
* **Load balancing.** Join-the-shortest-queue and power-of-two-choices [8] are the
  classic baselines. Recent LLM gateways also route on KV-cache and queue signals
  (e.g. DistServe [9] and Splitwise [10] for phase-aware placement).

## 3. System design

![architecture](report/figures/architecture.svg)

### 3.1 Quantizer (`llmserve/quant.py`)

Weight-only, post-training, round-to-nearest quantization, implemented from scratch so
it behaves the same on CUDA, Apple MPS and CPU:

* **INT8**: symmetric, one FP16 scale per output channel, `W ≈ q·s`, q ∈ [−127, 127].
* **INT4**: asymmetric, group-wise (64 input columns per group), `W ≈ (q − z)·s`,
  two 4-bit codes packed per byte, one FP16 scale and zero point per group. This is the
  storage layout of GPTQ/AWQ checkpoints, filled here by round-to-nearest.
* All `nn.Linear` layers are replaced. The **tied input embedding and LM head share
  one quantized tensor** (`QuantEmbedding` dequantizes only the looked-up rows). This
  matters for small models: the 151,936 × 896 vocabulary matrix is 28% of
  Qwen2.5-0.5B's parameters.
* Activations stay in FP16, and weights are dequantized just before each matmul. On
  CUDA, `--quant-backend bnb` swaps in bitsandbytes kernels instead.

### 3.2 Engine and batching (`llmserve/engine.py`)

Each worker owns one model replica and one scheduling thread (the "GPU loop").
Requests arrive through a thread-safe inbox and return tokens through callbacks.

| Policy | Batch formation | Joins a running batch? |
|---|---|---|
| `serial` | 1 request at a time | – |
| `static` | wait until `max_batch` requests are queued or the oldest has waited `window_ms` | no: the batch runs until its longest member finishes |
| `continuous` | before every decode step, admit queued requests while slots and KV budget allow | yes, and finished requests leave immediately |

**KV-cache layout.** All running sequences share one Hugging Face `DynamicCache`
(`[B, kv_heads, T, head_dim]` per layer) plus a 2-D attention mask `[B, T]`:

* Newly admitted requests are prefilled together as a **right-padded** group. Left
  padding would create fully masked query rows, and on MPS those produce NaNs inside
  SDPA that poison the cache.
* The new group is then **left-padded with zero KV** to the running batch's length and
  concatenated along the batch axis.
* Positions are passed explicitly, so rotary embeddings see each sequence's true
  positions despite the padding.
* When sequences finish, their rows are dropped and leading columns that are padding
  for every remaining row are trimmed.

**Admission control** reserves `prompt + max_tokens` KV tokens per request against a
configurable `kv_budget_tokens`. That budget is the "available GPU memory" signal the
router sees.

**Correctness.** With FP32 weights, outputs from all three policies, under staggered
arrivals that force joins into running batches, are *token-for-token identical* to
unbatched greedy decoding (`tests/test_engine.py`, and checked on the real model). In
FP16, 1 of 5 test prompts diverged at a near-tie arg-max when batched. That is
expected floating-point non-associativity in batched kernels, not a scheduling error.

**Telemetry** (`/stats`, `/metrics`) covers:

* queue depth, active batch size, KV reserved/free;
* physical vs. useful KV tokens (the padding overhead);
* device memory and engine busy fraction;
* a least-squares **step-time model** `t(b) = a + c·b` fitted online from recent decode steps;
* prefill seconds per token;
* EWMAs of TTFT, end-to-end latency and per-token latency.

### 3.3 GQA-aware attention (`llmserve/attention.py`)

Profiling the engine showed decode steps of 230 ms at batch 16 and context 1024,
against 30 ms at batch 1. The cause is Hugging Face's `repeat_kv`, which materializes
a 7× copy of each layer's K and V on every step:

| Operation (B=16, T=1024, one layer, FP16, MPS) | Time |
|---|---|
| SDPA attention kernel | 1.5 ms |
| `repeat_kv` on K (and the same again for V) | 3.4 ms each |

The patch folds the *G* query heads that share a KV head into the query-length axis
(`[B, H_kv, G·L, D]`) and broadcasts the mask, so SDPA reads the un-expanded cache.
The math is unchanged (unit-tested against the reference attention).

### 3.4 Workers, router and policies

**Worker** (`llmserve/worker.py`): FastAPI service with `/generate` (JSON or SSE
token streaming), `/stats`, `/health` and `/metrics` (Prometheus).

**Router** (`llmserve/router.py`): asynchronous gateway exposing `/v1/completions`.

* Polls every worker's `/stats` every 100 ms.
* Keeps **router-local in-flight counters**, updated synchronously on dispatch and
  completion, so queue length is never stale.
* Marks a worker unhealthy after 2 failed polls.
* Retries a request on another worker if the chosen one fails before streaming starts.

**Policies** (`llmserve/policies.py`): `random`, `round_robin`, `least_outstanding`
(join-the-shortest-queue on local counts) and `gpu_aware`. The GPU-aware policy picks
the worker with the lowest estimated completion time:

```
batch      = min(n + 1, B)                              # n = in-flight on worker, B = max batch
queue_wait = max(0, n + 1 − B) / B · avg_len · t(B)     # slots free up as requests finish
mem_wait   = avg_len · t(B) / B      if KV headroom < prompt + max_tokens
estimate   = queue_wait + mem_wait + prefill_per_token · prompt + max_tokens · t(batch)
```

Workers that can never fit the request are excluded. The policy therefore uses every
signal named in the proposal:

| Signal | How it enters the estimate |
|---|---|
| Queue depth and active batch size | `n` |
| Available GPU memory | KV headroom |
| Model configuration (precision, size, hardware) | the fitted `t(b)` |
| Recent latency | `t(b)` is re-fitted continuously |

### 3.5 Simulator (`llmserve/sim/simulator.py`)

The live multi-worker experiments place several workers on one physical GPU, so they
compete for it. To study clusters of *independent* GPUs, and to repeat runs across many
random seeds, a discrete-event simulator replays traces through simulated workers:

* Each simulated worker mirrors the continuous-batching engine: FIFO admission,
  batch-slot and KV-budget limits, prefill at the start of an iteration, then one
  decode step.
* Step time is **interpolated from the measured (batch × context) grid**, so non-linear
  hardware effects carry over. Prefill time is interpolated from measured prompt lengths.
* The simulated router uses the same policy objects as the live router.

### 3.6 Benchmark harness (`bench/`)

**Workloads** (`bench/workload.py`) are built from WikiText-2 paragraphs wrapped in
summarization or explanation instructions, trimmed to target token lengths. Request
classes:

| Class | Prompt tokens | Output tokens |
|---|---|---|
| short | 32–128 | 32–64 |
| medium | 256–512 | 64–128 |
| long | 1024–1536 | 128–256 |

Mixes: *balanced* (50/35/15%) and *heavy-tail* (80% short, 20% long). Arrival
processes: closed-loop concurrency, Poisson, and *bursty* (a two-state
Markov-modulated Poisson process). Traces are seeded and saved as JSONL so every
configuration replays the identical workload.

**Load client** (`bench/client.py`) streams responses over SSE and records
client-side TTFT, end-to-end latency, time per output token (TPOT) and token counts,
while sampling every worker's telemetry.

## 4. Experimental setup

| | |
|---|---|
| Hardware | Apple M4: 10-core CPU (4P + 6E), **8-core GPU**, 16 GB unified memory |
| Software | macOS (Darwin 25.6), Python 3.11, PyTorch 2.5.1 (MPS backend), Transformers 4.46.3, FastAPI/uvicorn, httpx |
| Models | Qwen2.5-0.5B-Instruct (494M params, 24 layers, GQA 14/2); Qwen2.5-1.5B-Instruct (1.54B, 28 layers, GQA 12/2) |
| Precisions | FP32, BF16, FP16, INT8 (W8), INT4 (W4, g64), INT4 with FP16 embedding/head |
| Metrics | P50/P95/P99 end-to-end latency, TTFT, TPOT, output tokens/s, requests/s, device memory, engine busy fraction, KV padding overhead |

**No CUDA GPU was available.** The framework supports CUDA (device selection, NVML
utilization, bitsandbytes), but every number here comes from the Apple GPU, whose
kernel library differs from cuBLAS/FlashAttention. Absolute numbers are
hardware-specific; the methodology and the relative trends are the contribution.

## 5. Results

### E0. Kernel ablation: GQA-aware attention

![GQA ablation](report/figures/e0_gqa_ablation.png)

*Figure 1. Decode-step latency, Qwen2.5-0.5B FP16: stock HF attention (`repeat_kv`) vs.
the GQA-aware path.*

| Context | Batch 1 | Batch 8 | Batch 16 | Batch 32 |
|---|---|---|---|---|
| 512 | 31 → 30 ms (1.0×) | 128 → 61 ms (2.1×) | 152 → 42 ms (3.6×) | 256 → 44 ms (**5.8×**) |
| 1024 | 36 → 30 ms (1.2×) | 165 → 60 ms (2.7×) | 249 → 41 ms (6.0×) | 478 → 53 ms (**9.0×**) |
| 2048 | 54 → 31 ms (1.8×) | 270 → 65 ms (4.1×) | 462 → 50 ms (9.2×) | 902 → 83 ms (**10.9×**) |

* With stock attention, step time grows roughly linearly in batch × context, so
  batching barely raised throughput: about 67 tok/s at B = 32, T = 1024.
* With the patch, the step stays near the batch-1 floor of about 30 ms up to B = 32,
  so the same configuration reaches about 600 tok/s.
* This single fix changes the conclusion of every batching experiment that follows.
  The lesson: profile the attention path before tuning schedulers.

### E1. Precision: memory, prefill and decode

![precision 0.5B](report/figures/e1_precision_qwen0.5b.png)

*Figure 2. Qwen2.5-0.5B: (a) resident weight memory, (b) decode throughput vs. batch
size at context 512, (c) prefill latency vs. prompt length.*

| Precision | Weights (MiB) | Decode, batch 1 (tok/s) | Decode, batch 32 (tok/s) | Best decode (tok/s) | Prefill, 512 tokens (ms) |
|---|---|---|---|---|---|
| FP32 | 1885 | 29.2 | 443 | 470 | 249 |
| BF16 | 942 | 33.9 | 722 | 972 | 230 |
| FP16 | 942 | 33.0 | 722 | 972 | 234 |
| INT8 (W8) | 472 (−50%) | 15.9 | 337 | 519 | 276 |
| INT4 (W4, g64) | 265 (−72%) | 7.6 | 185 | 307 | 453 |
| INT4, FP16 emb/head | 452 (−52%) | 8.2 | 238 | 381 | 413 |

All profiles were measured on an otherwise idle GPU. A first pass that overlapped with
other jobs is kept in `results/profile/first_pass/` for transparency; it had
under-reported BF16, FP32 and INT8 speed by up to 2×.

Observations:

1. **FP16 and BF16 are equally fast** and are the best formats on this GPU. FP32
   doubles weight and KV memory and costs 12% (batch 1) to 39% (batch 32) of
   throughput.
2. **Quantization buys memory, not speed, without fused kernels.** INT8 halves and INT4
   cuts resident weights by 3.6×. Each decode step, though, pays a fixed cost to
   dequantize every weight: about 33 ms (INT8) and 100 ms (INT4) on top of a 30 ms
   FP16 step. The cost is *independent of batch size*, so the relative penalty shrinks
   as batches grow:

   | Throughput ratio | Batch 1 | Batch 64 |
   |---|---|---|
   | FP16 / INT8 | 2.1× | 1.9× |
   | FP16 / INT4 | 4.3× | 3.2× |

3. **The LM head is a large part of the INT4 overhead.** Keeping the 136M-parameter
   tied embedding/LM head in FP16 makes INT4 decode 8% faster at batch 1 and 29%
   faster at batch 32, for 187 MiB more memory. Low-bit kernels matter most for the
   largest matrix.
4. **Kernel-shape cliffs.** Batch 8 is consistently *slower* than batch 16, for both
   models and most precisions (0.5B FP16: 61 ms vs. 42 ms; 1.5B FP16: 214 ms vs.
   103 ms). MPS appears to choose a poor GEMM kernel at that shape. A scheduler that
   rounds batches up to an efficient size would benefit; the simulator inherits the
   effect because it interpolates the measured grid.
5. **Memory cliff.** Throughput collapses once a single process's KV working set
   exceeds roughly 1–1.5 GB on this 16 GB unified-memory machine. FP32 at B = 64,
   T = 1024 (1.6 GB of KV) takes 3.5 s per step, against 0.10 s at B = 32. This
   motivates the per-worker KV budget used for admission control.

**Qwen2.5-1.5B FP16** (2,944 MiB of weights, 28 KiB of KV per token): prefill takes
1.05 s for 512 tokens and 5.2 s for 2048 tokens. Decode at context 512 takes 44 ms per
step at batch 1 (23 tok/s) and 142 ms at batch 32 (225 tok/s).

![precision 1.5B](report/figures/e1_precision_qwen1.5b.png)

*Figure 3. Qwen2.5-1.5B profile.*

### E2. Quality vs. precision

Three automated metrics on Qwen2.5-0.5B (`bench/quality.py`):

* **Perplexity** on WikiText-2 (test split, 40 × 1024 tokens).
* **ARC-Easy** zero-shot accuracy on all 2,376 test questions, scored by
  log-likelihood. 95% CI is about ±1.9 points.
* **Greedy agreement with FP32** on 33 chat prompts from the benchmark workload, 64
  generated tokens each, produced through the serving engine. *Exact* is the share of
  identical outputs; *prefix* is the mean share of each output generated before the
  first differing token.

| Precision | Weights (MiB) | Perplexity ↓ | ARC-Easy acc. ↑ | ARC acc. (len-norm) | Exact match vs FP32 | Prefix match vs FP32 |
|---|---|---|---|---|---|---|
| FP32 (reference) | 1885 | 15.79 | 65.6% | 60.4% | – | – |
| FP16 | 942 | 15.79 | 65.7% | 60.4% | 87.9% | 94.9% |
| BF16 | 942 | 15.80 | 65.4% | 60.2% | 69.7% | 81.2% |
| INT8 (W8) | 472 | 15.75 | 66.2% | 60.6% | 39.4% | 64.4% |
| INT4 (W4, g64) | 265 | 19.04 (+21%) | 63.3% (−2.3) | 58.8% | 0.0% | 14.5% |
| INT4, FP16 emb/head | 452 | 17.98 (+14%) | 63.7% (−1.9) | 58.1% | 6.1% | 19.6% |

![trade-off](report/figures/e2_tradeoff.png)

*Figure 4. Quality–efficiency trade-off for Qwen2.5-0.5B. Left: perplexity vs. resident
weight memory. Right: perplexity vs. decode throughput at batch 32.*

Observations:

1. **16-bit and 8-bit weights are quality-neutral.** FP16, BF16 and INT8 match FP32
   perplexity within 0.3% and ARC-Easy accuracy within the confidence interval.
   Per-channel INT8 is a free 2× (FP16 → INT8) or 4× (FP32 → INT8) memory saving
   for this model.
2. **4-bit round-to-nearest has a visible cost** on a model this small: +21%
   perplexity and −2.3 points on ARC-Easy. Keeping the embedding/LM head in FP16
   recovers about a third of the perplexity loss for 187 MiB. Calibrated methods
   (GPTQ/AWQ) are the expected fix.
3. **Benchmark-neutral is not output-identical.** INT8 leaves both benchmarks
   unchanged, yet only 39% of its 64-token greedy outputs are word-for-word identical
   to FP32. Once a near-tie token flips, the continuation diverges. Even BF16 differs
   from FP32 on 30% of prompts. Systems that cache, test or compare exact outputs
   should pin the precision.
4. **Practical operating points on this hardware:**
   * FP16 when speed matters.
   * INT8 when memory is the constraint (no measurable quality loss, about half the
     speed).
   * INT4 only when nothing else fits.

**Qwen2.5-1.5B** (ARC-Easy on the first 1,000 test questions, 95% CI about ±2.7 points;
agreement measured against 1.5B FP16):

| Precision | Weights (MiB) | Perplexity ↓ | ARC-Easy acc. ↑ | Exact match vs FP16 | Prefix match vs FP16 |
|---|---|---|---|---|---|
| FP16 (reference) | 2944 | 10.65 | 76.2% | – | – |
| INT8 (W8) | 1474 | 10.69 | 75.6% | 60.6% | 70.7% |
| INT4 (W4, g64) | 828 | 12.30 (+15%) | 71.3% (−4.9) | 6.1% | 18.6% |

The pattern repeats at 3× the model size: INT8 is quality-neutral, and INT4
round-to-nearest is not. INT4's relative perplexity loss is smaller for the larger
model (+15% vs. +21%), but its ARC-Easy loss is larger (−4.9 vs. −2.3 points).
Perplexity alone would understate the downstream cost of 4-bit weights. The larger
model's INT8 outputs also stay closer to its FP16 outputs (60.6% vs. 39.4% exact
match; the 0.5B reference is FP32), consistent with larger models being more robust
to weight noise. The 1.5B model at INT4 (828 MiB) still scores better than the 0.5B
model at full precision (71.3% vs. 65.6% ARC-Easy, perplexity 12.3 vs. 15.8) in less
memory than 0.5B FP16 (942 MiB). Under a memory limit, a larger quantized model can
beat a smaller full-precision one.


### E3. Batching policies

Single FP16 worker, Qwen2.5-0.5B.

* **Closed loop.** Clients replay the *balanced* trace, which averages about 450 prompt
  tokens and 83 output tokens per request (prefill-heavy, like summarization or RAG).
  Each concurrency level replays the first `min(max(4 × clients, 24), 256)` requests of
  the same trace.
* **Open loop.** Poisson arrivals of short requests (32–128 prompt tokens, 32–64
  output tokens).
* Client-side measurements; output lengths are fixed with `ignore_eos`.
* All runs use the allocator fix described at the end of this section.

![batching](report/figures/e3_batching.png)

*Figure 5. Closed-loop throughput, P95 TTFT and P95 end-to-end latency vs. concurrent
clients. Continuous B=32 and B=64 coincide up to 32 clients.*

| Policy | Clients | Output tok/s | Median TTFT (s) | Median e2e (s) | P95 e2e (s) |
|---|---|---|---|---|---|
| serial | 1 | 28 | 0.2 | 1.7 | 9.0 |
| serial | 8 | 31 | 18.6 | 20.2 | 29.6 |
| static B=8, 50 ms | 8 | 32 | 7.5 | 16.9 | 30.9 |
| static B=8, 50 ms | 32 | 36 | 73.6 | 83.2 | 98.5 |
| static B=32, 50 ms | 16 | 37 | 18.9 | 36.6 | 65.7 |
| continuous B=8 | 8 | 53 | 0.42 | 8.4 | 26.7 |
| continuous B=8 | 32 | 77 | 30.5 | 38.3 | 52.8 |
| continuous B=32 | 16 | 78 | 0.70 | 13.9 | 43.8 |
| continuous B=32 | 32 | 80 | 0.89 | 29.6 | 75.0 |
| **continuous B=32** | **64** | **107** | 25.8 | 47.2 | 82.3 |
| continuous B=64 | 64 | 28 | 1.7 | 76.7 | 669.3 |

![open loop](report/figures/e3_open_loop.png)

*Figure 6. Open loop (Poisson arrivals, short requests): median TTFT and P95 latency
vs. arrival rate for continuous batching and static batching with 0–400 ms batching
windows.*

| Arrival rate | Policy | Output tok/s | Median TTFT (s) | P95 TTFT (s) | P95 e2e (s) |
|---|---|---|---|---|---|
| 0.5 req/s | continuous | 23 | **0.16** | 0.24 | 2.3 |
| 0.5 req/s | static, 0 ms | 23 | 0.28 | 1.74 | 3.3 |
| 0.5 req/s | static, 400 ms | 23 | 0.64 | 1.81 | 3.3 |
| 2 req/s | continuous | 82 | **0.18** | 0.35 | 6.2 |
| 2 req/s | static, 0 ms | 83 | 1.68 | 3.55 | 5.8 |
| 2 req/s | static, 25 ms | 81 | 1.55 | 3.41 | 5.5 |
| 2 req/s | static, 400 ms | 81 | 1.79 | 3.82 | 6.2 |

**Findings:**

1. **Serial saturates at about 30 tok/s.** Throughput does not grow with clients;
   every extra client only adds queueing (median TTFT 0.2 s → 18.6 s from 1 to 8
   clients).
2. **Static (request-level) batching barely helps on this workload: 31–37 tok/s.**
   * A batch must wait for its longest member, so batches drain and average occupancy
     stays at about 4–7 even with 16–32 clients.
   * Padding every prompt to the longest one inflates the stored KV cache by 83–124%.
   * With B = 32 and 32 or more clients, padded batches containing 1,500-token prompts
     pushed the machine into swap and the engine fell to about 1 decode step per
     second. Those levels could not be measured.
3. **Continuous batching is the clear winner.**

   | | Continuous | Static (best) | Serial |
   |---|---|---|---|
   | Peak throughput | **107 tok/s** | 37 tok/s | 31 tok/s |
   | Median TTFT at 8 clients | 0.42 s | 7.5 s | 18.6 s |

   Peak throughput is 2.9× static and 3.5× serial. New requests join the running batch
   at the next decode step, and finished ones leave immediately.
4. **There is a batch-size sweet spot set by memory, not compute.**
   * B = 8 caps throughput near 77 tok/s and queues requests (median TTFT 30 s at 32
     clients).
   * B = 32 admits them (0.9 s).
   * B = 64 *collapses* at 64 clients: 28 tok/s and a 669 s P95. Sixty-four
     long-context sequences push the KV working set past the ~1–1.5 GB point where
     this GPU's throughput falls off a cliff (E1).
   * On this machine, B = 32 is the operating point. A KV-token budget is the right
     admission control, not a request count.
5. **Batching windows only add latency (open loop).** At every arrival rate static
   batching matches continuous throughput, so the GPU is not the bottleneck at these
   loads. But its median TTFT is 1.8–9× worse, because new arrivals wait for the
   running batch to drain. Lengthening the window from 0 to 400 ms never helps: at
   0.5 req/s it doubles median TTFT (0.28 → 0.64 s) with no throughput gain. Windows
   make sense only when the GPU is saturated *and* requests are short.
6. **Prefill does not batch on this GPU.** Prefilling 8 × 512 tokens takes the same
   time as eight separate 512-token prefills (about 2,200 prompt tok/s). Batching only
   amortizes decode, and on a prefill-heavy trace that caps the achievable gain.

**Allocator bug found and fixed during this experiment.** The first pass is archived in
`results/batching_allocator_bloat/`.

* **Symptom.** Throughput fell as concurrency rose. The B = 64 worker eventually
  managed one decode step every ~10 s.
* **Cause.** The worker's MPS caching allocator had reserved **17.8 GB**, more than the
  machine's 16 GB of RAM, while under 1 GB was live. macOS was swapping 10.5 GB.
  Continuous batching gives the KV cache a new shape on every step (each new token
  extends it; sequences join and leave), and the allocator keeps every freed block of
  every size.
* **Fix.** The engine compares reserved with allocated memory and returns cached blocks
  to the driver when the gap exceeds a threshold (`EngineConfig.cache_slack_bytes`,
  `cache_check_every`).
  * E3/E4 used 1 GiB, checked every 16 decode steps.
  * E5/E6 run three workers on one machine and use 512 MiB, checked every step.
* **Effect.**

  | | Before | After |
  |---|---|---|
  | Reserved memory per worker | 17.8 GB | 1.1–1.3 GiB |
  | Continuous B=32, 32 clients | 46 tok/s | 80 tok/s |
  | Overhead of releasing memory | – | 0.4% of run time |

The lesson: a continuously batched, contiguous KV cache defeats a caching allocator.
This is one motivation for vLLM's fixed-size paged KV blocks.

### E4. Scaling with replicated workers

FP16 continuous-batching workers (B = 32) behind the router (least-outstanding),
closed-loop balanced trace. **All replicas share the one M4 GPU.** This measures what
replication does on a single accelerator, not on a multi-GPU node; the multi-GPU case
is E7.

![scaling](report/figures/e4_scaling.png)

*Figure 7. Throughput and P95 latency with 1 and 2 workers on the same GPU.*

| Clients | 1 worker (tok/s) | 2 workers (tok/s) | 1 worker P95 (s) | 2 workers P95 (s) |
|---|---|---|---|---|
| 4 | 52 | 43 | 18.2 | 20.9 |
| 16 | 74 | 51 | 38.7 | 55.0 |
| 32 | 80 | 60 | 72.7 | 99.8 |
| 64 | 97 | – | 83.5 | – |

**Replicating a model on the same GPU lowers throughput by 17–31%.** Two processes
compete for the same compute and memory bandwidth. Each runs half-size batches, which
amortize the per-step weight reads worse than one large batch, and each holds its own
copy of the weights. The router adds little overhead: one worker behind the router
(74–80 tok/s at 16–32 clients) matches the direct single-worker runs of E3.

Two configurations exhausted the 16 GB machine and were stopped: 2 workers × 64
clients (combined reserved GPU memory 18.6 GB, 18 GB of swap) and 3 workers at high
concurrency. **On one accelerator, scale up the batch, not the replica count.**
Replication pays off only with independent GPUs.

### E5–E6. Live routing and fault tolerance

These are running and will be added here.

### E7. Routing at scale (simulated cluster of independent GPUs)

The discrete-event simulator (§3.5) replays synthetic traces through 8 simulated GPUs
whose decode and prefill costs are interpolated from the measured profiles of E1. It
uses the same policy code as the live router, with 5 random seeds per point and 3,000
requests per run.

**Heterogeneous cluster**, a mix seen in practice when a fleet spans precisions,
memory sizes and GPU generations:

| Workers | Precision | Batch limit | KV budget (tokens) |
|---|---|---|---|
| 3 | FP16 | 32 | 64K |
| 2 | INT8 (slower) | 32 | 64K |
| 2 | FP16, memory-starved | 8 | 8K |
| 1 | FP16 on an "old GPU" (2× slower) | 32 | 64K |

**Homogeneous cluster:** 8 FP16 workers.

![sim hetero](report/figures/e7_sim_hetero.png)

*Figure 8. Simulated P95 end-to-end latency vs. offered load on the heterogeneous
8-GPU cluster (mean over 5 seeds; band = min–max).*

| Workload | Load (req/s) | random | round-robin | least-outstanding | **GPU-aware** |
|---|---|---|---|---|---|
| Poisson | 12 | 72.4 s | 66.3 s | 22.0 s | 23.3 s |
| Poisson | 20 | 146.2 s | 143.7 s | 61.1 s | **52.2 s** |
| Poisson | 24 | 166.1 s | 163.5 s | 92.3 s | **71.8 s** |
| bursty | 16 | 126.3 s | 122.1 s | 46.1 s | **41.1 s** |
| bursty | 24 | 172.5 s | 167.8 s | 112.2 s | **81.8 s** |
| heavy-tail | 16 | 96.9 s | 89.9 s | **29.4 s** | 39.3 s |
| heavy-tail | 20 | 126.1 s | 119.6 s | **49.2 s** | 57.4 s |
| heavy-tail | 24 | 145.5 s | 139.5 s | 75.4 s | 74.9 s |

*P95 end-to-end latency in seconds; lower is better.*

**Homogeneous cluster** (8 FP16 workers), Poisson load at 24 req/s: random 29.0 s,
round-robin 27.6 s, least-outstanding 26.3 s, GPU-aware 26.2 s.

![staleness](report/figures/e7_sim_staleness.png)

*Figure 9. Sensitivity to telemetry staleness (heterogeneous cluster, bursty load
16 req/s).*

**Findings:**

1. **State-blind routing collapses on heterogeneous hardware.** Random and round-robin
   send equal shares to a 2×-slower GPU and to memory-starved workers. Their P95 is
   2.3–3.3× worse than state-aware policies from 12 req/s upward.
2. **GPU-aware beats join-the-shortest-queue near saturation on Poisson and bursty
   traffic.** At 20–24 req/s it cuts P95 by 15–27% vs. least-outstanding:

   | Load | Least-outstanding | GPU-aware |
   |---|---|---|
   | Poisson, 24 req/s | 92 s | 72 s |
   | bursty, 24 req/s | 112 s | 82 s |

   Equal queue lengths do not mean equal waiting times when workers differ in speed
   and memory; the step-time model captures that.
3. **It is not uniformly better.** At moderate load the two are within noise. On the
   heavy-tail mix (80% short, 20% very long requests), least-outstanding is better at
   16–20 req/s (29 s vs. 39 s; 49 s vs. 57 s) and the two tie at 24 req/s. The
   estimated-completion-time score concentrates long requests on the fast workers. A
   hybrid (GPU-aware only once queues form) is a natural next step.
4. **No cost on homogeneous hardware.** With identical workers, GPU-aware reduces to
   least-outstanding (26.2 s vs. 26.3 s), and both beat random and round-robin by
   5–10%.
5. **Router-local counters make routing immune to stale telemetry.** GPU-aware with
   local in-flight counters stays flat (about 41 s) for polling intervals from 0 to 5 s.
   Policies that only see worker-*reported* queue lengths degrade as telemetry ages:

   | Policy, polled counters only | Fresh telemetry | 5 s old |
   |---|---|---|
   | least-outstanding | 46 s | 83 s |
   | GPU-aware | 41 s | 51 s |

   Stale counters make every request herd to the worker that looked idle at the last
   poll. Polled telemetry is fine for slow-changing signals (KV headroom, step-time
   model) but not for queue length.

## 6. Discussion (so far)

* **Find the bottleneck before optimizing policy.** The largest single gain in the
  project so far (up to 10.9×) came from removing a memory copy in attention, not from
  scheduling. With it in place, decode cost is nearly flat up to batch 32, which is
  what makes batching and batch-aware routing worthwhile at all.
* **Quantization is a memory lever.** On hardware without fused low-bit GEMMs it should
  be used where memory, not compute, is the binding constraint: a larger model on a
  small device, or more KV cache for more concurrent sequences. On a CUDA deployment,
  bitsandbytes/Marlin kernels (supported via `--quant-backend bnb`) would shift this
  trade-off.
* **Heterogeneity is the norm.** Precision, model size, batch-limit and memory
  differences produce workers whose speeds differ several-fold. That is the case where
  a router that knows each worker's step-time model should beat static policies; E5
  and E7 test it.
* **Continuous batching is the single most valuable serving policy here.** It reaches
  2.3× the peak throughput of request-level batching and cuts median TTFT by an order of
  magnitude at moderate load. But it stresses the memory system in a way static batching
  does not: the KV cache changes shape every step, which bloated the MPS caching
  allocator to more than the machine's RAM. Production systems avoid this with paged,
  fixed-size KV blocks (vLLM); a contiguous-cache engine must at least return cached
  memory periodically.
* **Prefill-heavy workloads cap batching gains.** On this GPU prefill is compute-bound
  and does not speed up with batching. When prompts average 450 tokens and outputs 83,
  a large share of GPU time is prefill, which batching cannot amortize. Chunked prefill
  (Sarathi-Serve [3]) or prefill/decode disaggregation (DistServe [9], Splitwise [10])
  target exactly this.

## 7. Limitations

* A single Apple-silicon GPU, not a CUDA cluster. Live multi-worker runs share one
  GPU; the simulator covers independent GPUs.
* Small models (0.5B/1.5B). Larger models make memory pressure, and so quantization,
  more important.
* Round-to-nearest quantization without fused kernels. GPTQ/AWQ-calibrated weights
  with fused kernels would improve both quality and speed.
* A contiguous, padded KV cache rather than paged blocks. Padding overhead is measured
  and reported (E3).

## 8. Reproducing and extending

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                                 # 14 tests; tiny random model on CPU, no download

python -m llmserve.worker --precision fp16 --policy continuous --max-batch 32 --port 8001
python -m llmserve.cluster configs/cluster_hetero.yaml      # 3 workers + GPU-aware router on :8000
curl -sN localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"prompt":"Explain continuous batching.","max_tokens":64,"stream":true}'

scripts/run_all.sh                        # every experiment; finished steps are skipped
python -m analysis.figures                # all figures + report/tables.json
```

| Path | Contents |
|---|---|
| `llmserve/` | quantizer, GQA attention, engine, worker, router, policies, cluster launcher, simulator |
| `bench/` | workload generator, load client, profiler, quality evaluation, live + simulated experiment drivers |
| `analysis/figures.py` | every figure and table in this report |
| `configs/` | cluster YAMLs (homogeneous, heterogeneous, example 4-GPU CUDA) |
| `deploy/` | CUDA Dockerfile and docker-compose (written for CUDA hosts; not exercised in this study) |
| `results/` | raw JSON for every run (configuration, summary, per-request timings, telemetry time series) |
| `tests/` | quantizer, engine-equivalence, GQA-patch, policy and simulator tests |

**Extension points:**

* New routing policy: subclass `Policy` and register it in `POLICIES`. It is then used
  by the router, the simulator and the experiments.
* New hardware: run `scripts/run_profiles.sh` there; the simulator recalibrates from
  the new profiles.

## 9. Experiment status

| Experiment | Status |
|---|---|
| E0 GQA kernel ablation | ✅ done |
| E1 precision profiles, 0.5B (6 formats) | ✅ done (clean re-measure) |
| E1 precision profiles, 1.5B | ✅ done |
| E2 quality, 0.5B (6 formats) | ✅ done |
| E2 quality, 1.5B (3 formats) | ✅ done |
| E3 batching: serial, static | ✅ done (with allocator fix) |
| E3 batching: continuous sweep | 🟡 first pass done (pre-fix, lower bound); fix verified at B=64, 16/32 clients; full re-run pending |
| E3 batching: open-loop window sweep | ⏳ pending |
| E4 scaling | ⏳ pending |
| E5 routing (live) | ⏳ pending |
| E6 fault tolerance | ⏳ pending |
| E7 simulation | ⏳ pending |

## 10. Resuming the experiments

Every experiment writes one JSON per run and skips runs whose output already exists, so
the pipeline can be stopped and resumed at any time:

```bash
source .venv/bin/activate
scripts/resume.sh            # keeps the Mac awake (caffeinate) and runs scripts/run_all.sh
```

Remaining steps, in order, with approximate times on the M4:

| Step | Command | Time |
|---|---|---|
| E3 continuous sweep (B = 8/32/64) + open-loop window sweep | `python -m bench.experiments batching` | ~1 h |
| E4 scaling | `python -m bench.experiments scaling` | ~40 min |
| E5 routing (live) | `python -m bench.experiments routing` | ~1 h |
| E6 fault tolerance | `python -m bench.experiments fault` | ~5 min |
| E7 simulation (CPU only) | `python -m bench.sim_experiments` | ~30 min |
| Figures and tables | `python -m analysis.figures` | ~1 min |

Notes for whoever continues:

* Close memory-hungry applications first. The machine has 16 GB of unified memory, and
  the GPU, the model workers and the OS all share it.
* `results/logs/` holds each worker's and router's log; a run's JSON holds per-request
  timings and a telemetry time series (`samples`).
* `results/profile/first_pass/` and `results/batching_allocator_bloat/` are superseded
  measurements, kept only as evidence for the two methodology issues described above.

## References

1. G.-I. Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
2. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
3. A. Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024.
4. T. Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022.
5. E. Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023.
6. J. Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys 2024.
7. J. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023.
8. M. Mitzenmacher. *The Power of Two Choices in Randomized Load Balancing.* IEEE TPDS 2001.
9. Y. Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving.* OSDI 2024.
10. P. Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ISCA 2024.
