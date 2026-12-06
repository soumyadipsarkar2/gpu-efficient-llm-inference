# Design and Evaluation of GPU-Efficient Distributed Infrastructure for Large Language Model Inference: Technical Report

CSCE 685 Directed Studies

Soumyadip Sarkar

> This is the full technical write-up of the project, with every experiment, table and
> methodology note. The shorter course report is
> [`CSCE685_Final_Report.pdf`](CSCE685_Final_Report.pdf); the code is at
> https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference.

---

## Abstract

Serving a large language model (LLM) efficiently is as much a systems problem as a
modelling problem. Latency and throughput depend on numerical precision, on how
concurrent requests share the accelerator, and on how a gateway spreads requests
across model replicas. For this project I built `llmserve`, a small but complete LLM
serving stack. It has:

- a weight-only INT8/INT4 quantizer;
- an inference engine with serial, request-level (static) and iteration-level
  (continuous) batching over a shared KV cache;
- HTTP model workers that report runtime telemetry;
- an asynchronous router with four policies, one of them a GPU-aware policy that scores
  workers by estimated completion time;
- a discrete-event simulator calibrated from measured profiles;
- a benchmark harness.

I evaluated it on an Apple M4 GPU with Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct.

The largest single improvement came from the attention code rather than any serving
policy. The stock Hugging Face path copied the KV cache seven times per layer per
decode step, and replacing it with a grouped-query-aware call made decode steps up to
10.9x faster with identical outputs.

Weight quantization reduced model memory by 2x (INT8) and 3.6x (INT4). Without fused
low-bit kernels, however, it slowed decoding by roughly 2x and 4x at batch size 1.
INT8 had no measurable effect on perplexity or ARC-Easy accuracy, while round-to-nearest
INT4 increased perplexity by 15-21% and lowered ARC-Easy accuracy by 2-5 points. A 1.5B
model in INT4 still outperformed the 0.5B model in FP16 while using less memory.

Continuous batching reached 107 output tokens/s, 2.9x request-level batching and 3.5x
serial execution, with 9-44x lower median time to first token at moderate load. It also
exposed an allocator problem: reserved GPU memory grew to 17.8 GB while less than 1 GB
was in use. A periodic cache release fixed it.

In a simulated 8-GPU heterogeneous cluster, GPU-aware routing reduced P95 latency by
2.3-3.3x compared with random and round-robin routing, and by 15-27% compared with
join-the-shortest-queue near saturation on Poisson and bursty traffic. It matched
join-the-shortest-queue on a homogeneous cluster. When all workers shared one GPU,
however, the per-worker speed model was misleading and simple round-robin spreading did
better. In a fault-injection test the router stopped sending traffic to a crashed worker
within one polling interval; only the three requests already streaming from that worker
were lost.

---

## 1. Introduction and research question

LLM inference has two phases. Prefill processes the whole prompt in parallel and
produces the first token. Decode then generates one token per forward pass,
reading every model weight and the growing key-value (KV) cache each time. A single
decode step does very little arithmetic per byte moved, so one sequence leaves a GPU
mostly idle; batching many sequences into one forward pass amortizes the weight
reads. Serving systems therefore face coupled decisions:

* Precision. Lower-precision weights free memory, which can hold more KV cache and
  therefore larger batches, but may cost speed (dequantization) or quality.
* Batching. When to form batches, and whether sequences may join or leave a running
  batch, trades throughput against time-to-first-token (TTFT) and tail latency.
* Routing. A gateway that ignores worker state can send requests to a replica that
  is slow, saturated or out of KV memory.

The research question from the proposal:

> *How can quantization, dynamic batching, and GPU-aware distributed scheduling be
> combined to improve the latency, throughput, memory efficiency, and scalability of
> LLM inference while preserving useful model quality?*

## 2. Background and related work

* Continuous batching. Orca [1] introduced iteration-level scheduling, in which the
  batch is re-formed at every decode step. vLLM [2] added PagedAttention so the KV cache
  can be allocated without fragmentation. Sarathi-Serve [3] studies the prefill-decode
  interference that continuous batching creates.
* Quantization. LLM.int8() [4], GPTQ [5] and AWQ [6] show that 8-bit and 4-bit
  weights can keep quality close to FP16. Their speedups depend on fused low-bit GEMM
  kernels (bitsandbytes, Marlin, AWQ GEMM) that dequantize inside the matrix multiply.
* Grouped-query attention (GQA) [7] shares each KV head among *G* query heads,
  shrinking the KV cache *G*-fold (Qwen2.5-0.5B: 14 query heads, 2 KV heads, *G* = 7).
* Load balancing. Join-the-shortest-queue and power-of-two-choices [8] are the
  classic baselines. Recent LLM gateways also route on KV-cache and queue signals
  (e.g. DistServe [9] and Splitwise [10] for phase-aware placement).

## 3. System design

![architecture](figures/architecture.svg)

### 3.1 Quantizer (`llmserve/quant.py`)

Weight-only, post-training, round-to-nearest quantization, implemented from scratch so
it behaves the same on CUDA, Apple MPS and CPU:

* INT8: symmetric, one FP16 scale per output channel, `W ~ q * s`, q in [-127, 127].
* INT4: asymmetric, group-wise (64 input columns per group), `W ~ (q - z) * s`,
  two 4-bit codes packed per byte, one FP16 scale and zero point per group. This is the
  storage layout of GPTQ/AWQ checkpoints, filled here by round-to-nearest.
* All `nn.Linear` layers are replaced. The tied input embedding and LM head share
  one quantized tensor (`QuantEmbedding` dequantizes only the looked-up rows). This
  matters for small models: the 151,936 x 896 vocabulary matrix is 28% of
  Qwen2.5-0.5B's parameters.
* Activations stay in FP16, and weights are dequantized just before each matmul. On
  CUDA, `--quant-backend bnb` swaps in bitsandbytes kernels instead.

### 3.2 Engine and batching (`llmserve/engine.py`)

Each worker owns one model replica and one scheduling thread (the "GPU loop").
Requests arrive through a thread-safe inbox and return tokens through callbacks.

| Policy | Batch formation | Joins a running batch? |
|---|---|---|
| `serial` | 1 request at a time | - |
| `static` | wait until `max_batch` requests are queued or the oldest has waited `window_ms` | no: the batch runs until its longest member finishes |
| `continuous` | before every decode step, admit queued requests while slots and KV budget allow | yes, and finished requests leave immediately |

KV-cache layout. All running sequences share one Hugging Face `DynamicCache`
(`[B, kv_heads, T, head_dim]` per layer) plus a 2-D attention mask `[B, T]`:

* Newly admitted requests are prefilled together as a right-padded group. Left
  padding would create fully masked query rows, and on MPS those produce NaNs inside
  SDPA that poison the cache.
* The new group is then left-padded with zero KV to the running batch's length and
  concatenated along the batch axis.
* Positions are passed explicitly, so rotary embeddings see each sequence's true
  positions despite the padding.
* When sequences finish, their rows are dropped and leading columns that are padding
  for every remaining row are trimmed.

Admission control reserves `prompt + max_tokens` KV tokens per request against a
configurable `kv_budget_tokens`. That budget is the "available GPU memory" signal the
router sees.

Correctness. With FP32 weights, outputs from all three policies, under staggered
arrivals that force joins into running batches, are *token-for-token identical* to
unbatched greedy decoding (`tests/test_engine.py`, and checked on the real model). In
FP16, 1 of 5 test prompts diverged at a near-tie arg-max when batched. That is
expected floating-point non-associativity in batched kernels, not a scheduling error.

Telemetry (`/stats`, `/metrics`) covers:

* queue depth, active batch size, KV reserved/free;
* physical vs. useful KV tokens (the padding overhead);
* device memory and engine busy fraction;
* a least-squares step-time model `t(b) = a + c*b` fitted online from recent decode steps;
* prefill seconds per token;
* EWMAs of TTFT, end-to-end latency and per-token latency.

### 3.3 GQA-aware attention (`llmserve/attention.py`)

Profiling the engine showed decode steps of 230 ms at batch 16 and context 1024,
against 30 ms at batch 1. The cause is Hugging Face's `repeat_kv`, which materializes
a 7x copy of each layer's K and V on every step:

| Operation (B=16, T=1024, one layer, FP16, MPS) | Time |
|---|---|
| SDPA attention kernel | 1.5 ms |
| `repeat_kv` on K (and the same again for V) | 3.4 ms each |

The patch folds the *G* query heads that share a KV head into the query-length axis
(`[B, H_kv, G*L, D]`) and broadcasts the mask, so SDPA reads the un-expanded cache.
The math is unchanged (unit-tested against the reference attention).

### 3.4 Workers, router and policies

Worker (`llmserve/worker.py`): FastAPI service with `/generate` (JSON or SSE
token streaming), `/stats`, `/health` and `/metrics` (Prometheus).

Router (`llmserve/router.py`): asynchronous gateway exposing `/v1/completions`.

* Polls every worker's `/stats` every 100 ms.
* Keeps router-local in-flight counters, updated synchronously on dispatch and
  completion, so queue length is never stale.
* Marks a worker unhealthy after 2 failed polls.
* Retries a request on another worker if the chosen one fails before streaming starts.

Policies (`llmserve/policies.py`): `random`, `round_robin`, `least_outstanding`
(join-the-shortest-queue on local counts) and `gpu_aware`. The GPU-aware policy picks
the worker with the lowest estimated completion time:

```
batch      = min(n + 1, B)                              # n = in-flight on worker, B = max batch
queue_wait = max(0, n + 1 - B) / B * avg_len * t(B)     # slots free up as requests finish
mem_wait   = avg_len * t(B) / B      if KV headroom < prompt + max_tokens
estimate   = queue_wait + mem_wait + prefill_per_token * prompt + max_tokens * t(batch)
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
* Step time is interpolated from the measured (batch x context) grid, so non-linear
  hardware effects carry over. Prefill time is interpolated from measured prompt lengths.
* The simulated router uses the same policy objects as the live router.

### 3.6 Benchmark harness (`bench/`)

Workloads (`bench/workload.py`) are built from WikiText-2 paragraphs wrapped in
summarization or explanation instructions, trimmed to target token lengths. Request
classes:

| Class | Prompt tokens | Output tokens |
|---|---|---|
| short | 32-128 | 32-64 |
| medium | 256-512 | 64-128 |
| long | 1024-1536 | 128-256 |

Mixes: *balanced* (50/35/15%) and *heavy-tail* (80% short, 20% long). Arrival
processes: closed-loop concurrency, Poisson, and *bursty* (a two-state
Markov-modulated Poisson process). Traces are seeded and saved as JSONL so every
configuration replays the identical workload.

Load client (`bench/client.py`) streams responses over SSE and records
client-side TTFT, end-to-end latency, time per output token (TPOT) and token counts,
while sampling every worker's telemetry.

## 4. Experimental setup

| | |
|---|---|
| Hardware | Apple M4: 10-core CPU (4P + 6E), 8-core GPU, 16 GB unified memory |
| Software | macOS (Darwin 25.6), Python 3.11, PyTorch 2.5.1 (MPS backend), Transformers 4.46.3, FastAPI/uvicorn, httpx |
| Models | Qwen2.5-0.5B-Instruct (494M params, 24 layers, GQA 14/2); Qwen2.5-1.5B-Instruct (1.54B, 28 layers, GQA 12/2) |
| Precisions | FP32, BF16, FP16, INT8 (W8), INT4 (W4, g64), INT4 with FP16 embedding/head |
| Metrics | P50/P95/P99 end-to-end latency, TTFT, TPOT, output tokens/s, requests/s, device memory, engine busy fraction, KV padding overhead |

No CUDA GPU was available. The framework supports CUDA (device selection, NVML
utilization, bitsandbytes), but every number here comes from the Apple GPU, whose
kernel library differs from cuBLAS/FlashAttention. Absolute numbers are
hardware-specific; the methodology and the relative trends are the contribution.

## 5. Results

### E0. Kernel ablation: GQA-aware attention

![GQA ablation](figures/e0_gqa_ablation.png)

*Figure 1. Decode-step latency, Qwen2.5-0.5B FP16: stock HF attention (`repeat_kv`) vs.
the GQA-aware path.*

Each cell gives the decode-step time with stock attention / with the GQA-aware path,
and the speedup in parentheses.

| Context | Batch 1 | Batch 8 | Batch 16 | Batch 32 |
|---|---|---|---|---|
| 512 | 31 / 30 ms (1.0x) | 128 / 61 ms (2.1x) | 152 / 42 ms (3.6x) | 256 / 44 ms (5.8x) |
| 1024 | 36 / 30 ms (1.2x) | 165 / 60 ms (2.7x) | 249 / 41 ms (6.0x) | 478 / 53 ms (9.0x) |
| 2048 | 54 / 31 ms (1.8x) | 270 / 65 ms (4.1x) | 462 / 50 ms (9.2x) | 902 / 83 ms (10.9x) |

* With stock attention, step time grows roughly linearly in batch x context, so
  batching barely raised throughput: about 67 tok/s at B = 32, T = 1024.
* With the patch, the step stays near the batch-1 floor of about 30 ms up to B = 32,
  so the same configuration reaches about 600 tok/s.
* This single fix changes the conclusion of every batching experiment that follows.
  In practice, the attention path should be profiled before any scheduler tuning.

### E1. Precision: memory, prefill and decode

![precision 0.5B](figures/e1_precision_qwen0.5b.png)

*Figure 2. Qwen2.5-0.5B: (a) resident weight memory, (b) decode throughput vs. batch
size at context 512, (c) prefill latency vs. prompt length.*

| Precision | Weights (MiB) | Decode, batch 1 (tok/s) | Decode, batch 32 (tok/s) | Best decode (tok/s) | Prefill, 512 tokens (ms) |
|---|---|---|---|---|---|
| FP32 | 1885 | 29.2 | 443 | 470 | 249 |
| BF16 | 942 | 33.9 | 722 | 972 | 230 |
| FP16 | 942 | 33.0 | 722 | 972 | 234 |
| INT8 (W8) | 472 (-50%) | 15.9 | 337 | 519 | 276 |
| INT4 (W4, g64) | 265 (-72%) | 7.6 | 185 | 307 | 453 |
| INT4, FP16 emb/head | 452 (-52%) | 8.2 | 238 | 381 | 413 |

All profiles were measured on an otherwise idle GPU. A first pass that overlapped with
other jobs is kept in `results/profile/first_pass/` for transparency; it had
under-reported BF16, FP32 and INT8 speed by up to 2x.

Observations:

1. FP16 and BF16 are equally fast and are the best formats on this GPU. FP32
   doubles weight and KV memory and costs 12% (batch 1) to 39% (batch 32) of
   throughput.
2. Quantization buys memory, not speed, without fused kernels. INT8 halves and INT4
   cuts resident weights by 3.6x. Each decode step, though, pays a fixed cost to
   dequantize every weight: about 33 ms (INT8) and 100 ms (INT4) on top of a 30 ms
   FP16 step. The cost is *independent of batch size*, so the relative penalty shrinks
   as batches grow:

   | Throughput ratio | Batch 1 | Batch 64 |
   |---|---|---|
   | FP16 / INT8 | 2.1x | 1.9x |
   | FP16 / INT4 | 4.3x | 3.2x |

3. The LM head is a large part of the INT4 overhead. Keeping the 136M-parameter
   tied embedding/LM head in FP16 makes INT4 decode 8% faster at batch 1 and 29%
   faster at batch 32, for 187 MiB more memory. Low-bit kernels matter most for the
   largest matrix.
4. Kernel-shape cliffs. Batch 8 is consistently *slower* than batch 16, for both
   models and most precisions (0.5B FP16: 61 ms vs. 42 ms; 1.5B FP16: 214 ms vs.
   103 ms). MPS appears to choose a poor GEMM kernel at that shape. A scheduler that
   rounds batches up to an efficient size would benefit; the simulator inherits the
   effect because it interpolates the measured grid.
5. Memory cliff. Throughput collapses once a single process's KV working set
   exceeds roughly 1-1.5 GB on this 16 GB unified-memory machine. FP32 at B = 64,
   T = 1024 (1.6 GB of KV) takes 3.5 s per step, against 0.10 s at B = 32. This
   motivates the per-worker KV budget used for admission control.

Qwen2.5-1.5B FP16 (2,944 MiB of weights, 28 KiB of KV per token): prefill takes
1.05 s for 512 tokens and 5.2 s for 2048 tokens. Decode at context 512 takes 44 ms per
step at batch 1 (23 tok/s) and 142 ms at batch 32 (225 tok/s).

![precision 1.5B](figures/e1_precision_qwen1.5b.png)

*Figure 3. Qwen2.5-1.5B profile.*

### E2. Quality vs. precision

Three automated metrics on Qwen2.5-0.5B (`bench/quality.py`):

* Perplexity on WikiText-2 (test split, 40 x 1024 tokens).
* ARC-Easy zero-shot accuracy on all 2,376 test questions, scored by
  log-likelihood. 95% CI is about ±1.9 points.
* Greedy agreement with FP32 on 33 chat prompts from the benchmark workload, 64
  generated tokens each, produced through the serving engine. *Exact* is the share of
  identical outputs; *prefix* is the mean share of each output generated before the
  first differing token.

| Precision | Weights (MiB) | Perplexity | ARC-Easy acc. | ARC acc. (len-norm) | Exact match vs FP32 | Prefix match vs FP32 |
|---|---|---|---|---|---|---|
| FP32 (reference) | 1885 | 15.79 | 65.6% | 60.4% | - | - |
| FP16 | 942 | 15.79 | 65.7% | 60.4% | 87.9% | 94.9% |
| BF16 | 942 | 15.80 | 65.4% | 60.2% | 69.7% | 81.2% |
| INT8 (W8) | 472 | 15.75 | 66.2% | 60.6% | 39.4% | 64.4% |
| INT4 (W4, g64) | 265 | 19.04 (+21%) | 63.3% (-2.3) | 58.8% | 0.0% | 14.5% |
| INT4, FP16 emb/head | 452 | 17.98 (+14%) | 63.7% (-1.9) | 58.1% | 6.1% | 19.6% |

![trade-off](figures/e2_tradeoff.png)

*Figure 4. Quality-efficiency trade-off for Qwen2.5-0.5B. Left: perplexity vs. resident
weight memory. Right: perplexity vs. decode throughput at batch 32.*

Observations:

1. 16-bit and 8-bit weights are quality-neutral. FP16, BF16 and INT8 match FP32
   perplexity within 0.3% and ARC-Easy accuracy within the confidence interval.
   Per-channel INT8 is a free 2x (FP16 to INT8) or 4x (FP32 to INT8) memory saving
   for this model.
2. 4-bit round-to-nearest has a visible cost on a model this small: +21%
   perplexity and -2.3 points on ARC-Easy. Keeping the embedding/LM head in FP16
   recovers about a third of the perplexity loss for 187 MiB. Calibrated methods
   (GPTQ/AWQ) are the expected fix.
3. Benchmark-neutral is not output-identical. INT8 leaves both benchmarks
   unchanged, yet only 39% of its 64-token greedy outputs are word-for-word identical
   to FP32. Once a near-tie token flips, the continuation diverges. Even BF16 differs
   from FP32 on 30% of prompts. Systems that cache, test or compare exact outputs
   should pin the precision.
4. Practical operating points on this hardware:
   * FP16 when speed matters.
   * INT8 when memory is the constraint (no measurable quality loss, about half the
     speed).
   * INT4 only when nothing else fits.

Qwen2.5-1.5B (ARC-Easy on the first 1,000 test questions, 95% CI about ±2.7 points;
agreement measured against 1.5B FP16):

| Precision | Weights (MiB) | Perplexity | ARC-Easy acc. | Exact match vs FP16 | Prefix match vs FP16 |
|---|---|---|---|---|---|
| FP16 (reference) | 2944 | 10.65 | 76.2% | - | - |
| INT8 (W8) | 1474 | 10.69 | 75.6% | 60.6% | 70.7% |
| INT4 (W4, g64) | 828 | 12.30 (+15%) | 71.3% (-4.9) | 6.1% | 18.6% |

The pattern repeats at 3x the model size: INT8 is quality-neutral, and INT4
round-to-nearest is not. INT4's relative perplexity loss is smaller for the larger
model (+15% vs. +21%), but its ARC-Easy loss is larger (-4.9 vs. -2.3 points).
Perplexity alone would understate the downstream cost of 4-bit weights. The larger
model's INT8 outputs also stay closer to its FP16 outputs (60.6% vs. 39.4% exact
match; the 0.5B reference is FP32), consistent with larger models being more robust
to weight noise. The 1.5B model at INT4 (828 MiB) still scores better than the 0.5B
model at full precision (71.3% vs. 65.6% ARC-Easy, perplexity 12.3 vs. 15.8) in less
memory than 0.5B FP16 (942 MiB). Under a memory limit, a larger quantized model can
beat a smaller full-precision one.


### E3. Batching policies

Single FP16 worker, Qwen2.5-0.5B.

* Closed loop. Clients replay the *balanced* trace, which averages about 450 prompt
  tokens and 83 output tokens per request (prefill-heavy, like summarization or RAG).
  Each concurrency level replays the first `min(max(4 x clients, 24), 256)` requests of
  the same trace.
* Open loop. Poisson arrivals of short requests (32-128 prompt tokens, 32-64
  output tokens).
* Client-side measurements; output lengths are fixed with `ignore_eos`.
* All runs use the allocator fix described at the end of this section.

![batching](figures/e3_batching.png)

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
| continuous B=32 | 64 | **107** | 25.8 | 47.2 | 82.3 |
| continuous B=64 | 64 | 28 | 1.7 | 76.7 | 669.3 |

![open loop](figures/e3_open_loop.png)

*Figure 6. Open loop (Poisson arrivals, short requests): median TTFT and P95 latency
vs. arrival rate for continuous batching and static batching with 0-400 ms batching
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

Observations:

1. Serial saturates at about 30 tok/s. Throughput does not grow with clients;
   every extra client only adds queueing (median TTFT 0.2 s to 18.6 s from 1 to 8
   clients).
2. Static (request-level) batching barely helps on this workload: 31-37 tok/s.
   * A batch must wait for its longest member, so batches drain and average occupancy
     stays at about 4-7 even with 16-32 clients.
   * Padding every prompt to the longest one inflates the stored KV cache by 83-124%.
   * With B = 32 and 32 or more clients, padded batches containing 1,500-token prompts
     pushed the machine into swap and the engine fell to about 1 decode step per
     second. Those levels could not be measured.
3. Continuous batching is the clear winner.

   | | Continuous | Static (best) | Serial |
   |---|---|---|---|
   | Peak throughput | 107 tok/s | 37 tok/s | 31 tok/s |
   | Median TTFT at 8 clients | 0.42 s | 7.5 s | 18.6 s |

   Peak throughput is 2.9x static and 3.5x serial. New requests join the running batch
   at the next decode step, and finished ones leave immediately.
4. There is a batch-size sweet spot set by memory, not compute.
   * B = 8 caps throughput near 77 tok/s and queues requests (median TTFT 30 s at 32
     clients).
   * B = 32 admits them (0.9 s).
   * B = 64 *collapses* at 64 clients: 28 tok/s and a 669 s P95. Sixty-four
     long-context sequences push the KV working set past the ~1-1.5 GB point where
     this GPU's throughput falls off a cliff (E1).
   * On this machine, B = 32 is the operating point. A KV-token budget is the right
     admission control, not a request count.
5. Batching windows only add latency (open loop). At every arrival rate static
   batching matches continuous throughput, so the GPU is not the bottleneck at these
   loads. But its median TTFT is 1.8-9x worse, because new arrivals wait for the
   running batch to drain. Lengthening the window from 0 to 400 ms never helps: at
   0.5 req/s it doubles median TTFT (0.28 to 0.64 s) with no throughput gain. Windows
   make sense only when the GPU is saturated *and* requests are short.
6. Prefill does not batch on this GPU. Prefilling 8 x 512 tokens takes the same
   time as eight separate 512-token prefills (about 2,200 prompt tok/s). Batching only
   amortizes decode, and on a prefill-heavy trace that caps the achievable gain.

Allocator bug found and fixed during this experiment. The first pass is archived in
`results/batching_allocator_bloat/`.

* Symptom. Throughput fell as concurrency rose. The B = 64 worker eventually
  managed one decode step every ~10 s.
* Cause. The worker's MPS caching allocator had reserved 17.8 GB, more than the
  machine's 16 GB of RAM, while under 1 GB was live. macOS was swapping 10.5 GB.
  Continuous batching gives the KV cache a new shape on every step (each new token
  extends it; sequences join and leave), and the allocator keeps every freed block of
  every size.
* Fix. The engine compares reserved with allocated memory and returns cached blocks
  to the driver when the gap exceeds a threshold (`EngineConfig.cache_slack_bytes`,
  `cache_check_every`).
  * E3/E4 used 1 GiB, checked every 16 decode steps.
  * E5/E6 run three workers on one machine and use 512 MiB, checked every step.
* Effect.

  | | Before | After |
  |---|---|---|
  | Reserved memory per worker | 17.8 GB | 1.1-1.3 GiB |
  | Continuous B=32, 32 clients | 46 tok/s | 80 tok/s |
  | Overhead of releasing memory | - | 0.4% of run time |

A continuously batched, contiguous KV cache works against a caching allocator.
This is one motivation for vLLM's fixed-size paged KV blocks.

### E4. Scaling with replicated workers

FP16 continuous-batching workers (B = 32) behind the router (least-outstanding),
closed-loop balanced trace. All replicas share the one M4 GPU. This measures what
replication does on a single accelerator, not on a multi-GPU node; the multi-GPU case
is E7.

![scaling](figures/e4_scaling.png)

*Figure 7. Throughput and P95 latency with 1 and 2 workers on the same GPU.*

| Clients | 1 worker (tok/s) | 2 workers (tok/s) | 1 worker P95 (s) | 2 workers P95 (s) |
|---|---|---|---|---|
| 4 | 52 | 43 | 18.2 | 20.9 |
| 16 | 74 | 51 | 38.7 | 55.0 |
| 32 | 80 | 60 | 72.7 | 99.8 |
| 64 | 97 | - | 83.5 | - |

Replicating a model on the same GPU lowers throughput by 17-31%. Two processes
compete for the same compute and memory bandwidth. Each runs half-size batches, which
amortize the per-step weight reads worse than one large batch, and each holds its own
copy of the weights. The router adds little overhead: one worker behind the router
(74-80 tok/s at 16-32 clients) matches the direct single-worker runs of E3.

Two configurations exhausted the 16 GB machine and were stopped: 2 workers x 64
clients (combined reserved GPU memory 18.6 GB, 18 GB of swap) and 3 workers at high
concurrency. On one accelerator, scale up the batch, not the replica count.
Replication pays off only with independent GPUs.

### E5. Live routing on a heterogeneous pool

Three workers behind the router: A (FP16, B = 32), B (INT8, B = 32, about 2x
slower per step) and C (FP16, B = 8, KV budget 8,192 tokens). The traffic is 120
requests at 1 req/s, Poisson, bursty or heavy-tail. Every (traffic, policy) run starts
a *fresh* cluster.

A first pass reused one cluster for all policies. Swap grew from 4 to 14 GB across it,
and results degraded in run order, so it is archived in `results/routing_drift/` and
not used.

All three workers share the one M4 GPU.

![live routing](figures/e5_routing_hetero.png)

*Figure 8. Live routing, median and P95 end-to-end latency per policy and traffic
pattern (heterogeneous pool, one shared GPU).*

| Traffic | Policy | Median e2e (s) | P95 e2e (s) | P95 TTFT (s) | Requests to A / B / C |
|---|---|---|---|---|---|
| Poisson | random | 52.6 | 114.1 | 40.8 | 39 / 38 / 43 |
| Poisson | round-robin | **39.8** | **89.8** | **31.4** | 40 / 40 / 40 |
| Poisson | least-outstanding | 55.7 | 132.7 | 94.3 | 41 / 34 / 45 |
| Poisson | GPU-aware | 72.1 | 138.6 | 55.6 | 59 / 37 / 24 |
| bursty | random | **42.0** | **90.5** | 31.5 | 39 / 38 / 43 |
| bursty | round-robin | 54.6 | 110.3 | 68.0 | 40 / 40 / 40 |
| bursty | least-outstanding | 60.1 | 111.5 | 52.4 | 36 / 41 / 43 |
| bursty | GPU-aware | 60.9 | 126.1 | **27.8** | 58 / 40 / 22 |
| heavy-tail | random | 47.9 | **114.1** | 68.8 | 39 / 38 / 43 |
| heavy-tail | round-robin | 50.9 | 125.0 | 38.9 | 40 / 40 / 40 |
| heavy-tail | least-outstanding | 42.3 | 125.1 | 37.7 | 44 / 37 / 39 |
| heavy-tail | GPU-aware | **39.6** | 117.2 | **19.9** | 54 / 38 / 28 |

Observations:

1. The router behaves as designed. GPU-aware routing sends the most traffic to the
   fast FP16 worker A (54-59 of 120) and the least to the memory-starved worker C. Its
   P95 TTFT is best on bursty and heavy-tail traffic.
2. But on one shared GPU it does not lower end-to-end latency.
   * It is best only on the median for heavy-tail traffic, and worst on Poisson.
   * Round-robin, the simplest policy, is best on Poisson.
   * Live differences between policies are of the same order as run-to-run noise:
     random on Poisson gave 74 s P95 in the archived first pass and 114 s here.
3. Why. The three workers are not independent servers; they are three processes on
   one GPU.
   * At these batch sizes a decode step is dominated by Python and kernel-launch
     overhead on the CPU. Spreading requests across all three processes (round-robin)
     uses three CPU dispatch threads in parallel.
   * GPU-aware routing reads A's fast recent steps as spare capacity. Those steps are
     fast *because* B and C are idle, so it concentrates load on A and queues there.
   * A per-worker step-time model is the right abstraction for independent GPUs (E7)
     and the wrong one for co-located workers. A co-location-aware score (sharing one
     device-level load term) is the fix.

### E6. Fault tolerance

Three FP16 workers behind the GPU-aware router, 100 short requests at 1.5 req/s.
Worker W2 is killed 20 s into the run.

![fault](figures/e6_fault.png)

*Figure 9. Per-request latency over time when worker W2 crashes (SIGKILL) at t = 20 s;
failed requests are marked x.*

| Kill mode | Succeeded | Failed | Retries | Requests after the kill |
|---|---|---|---|---|
| SIGTERM (graceful shutdown) | 100 / 100 | 0 | 0 | W0: 30, W1: 38, W2: 0 |
| SIGKILL (crash) | 97 / 100 | 3 | 0 | W0: 39, W1: 29, W2: 0 |

* Graceful shutdown loses nothing. The server stops accepting connections but lets
  W2's in-flight streams finish (they completed up to 9 s after the signal). The
  router marks W2 unhealthy after two failed polls (at most 200 ms) and sends all new
  traffic to W0/W1.
* A crash loses only the requests that were mid-stream on the dead worker (3 of
  100, "peer closed connection"). A request whose stream has started cannot be retried
  transparently without resending the prompt. No request was ever *dispatched* to the
  dead worker, so the router's connect-failure retry path was never needed.
* Production systems close the remaining gap by having the client or gateway re-issue
  the prompt on a broken stream, at the cost of duplicate generation.

### E7. Routing at scale (simulated cluster of independent GPUs)

The discrete-event simulator (Section 3.5) replays synthetic traces through 8 simulated GPUs
whose decode and prefill costs are interpolated from the measured profiles of E1. It
uses the same policy code as the live router, with 5 random seeds per point and 3,000
requests per run.

Heterogeneous cluster, a mix seen in practice when a fleet spans precisions,
memory sizes and GPU generations:

| Workers | Precision | Batch limit | KV budget (tokens) |
|---|---|---|---|
| 3 | FP16 | 32 | 64K |
| 2 | INT8 (slower) | 32 | 64K |
| 2 | FP16, memory-starved | 8 | 8K |
| 1 | FP16 on an "old GPU" (2x slower) | 32 | 64K |

Homogeneous cluster: 8 FP16 workers.

![sim hetero](figures/e7_sim_hetero.png)

*Figure 10. Simulated P95 end-to-end latency vs. offered load on the heterogeneous
8-GPU cluster (mean over 5 seeds; band = min-max).*

| Workload | Load (req/s) | random | round-robin | least-outstanding | GPU-aware |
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

Homogeneous cluster (8 FP16 workers), Poisson load at 24 req/s: random 29.0 s,
round-robin 27.6 s, least-outstanding 26.3 s, GPU-aware 26.2 s.

![staleness](figures/e7_sim_staleness.png)

*Figure 11. Sensitivity to telemetry staleness (heterogeneous cluster, bursty load
16 req/s).*

Observations:

1. State-blind routing collapses on heterogeneous hardware. Random and round-robin
   send equal shares to a 2x-slower GPU and to memory-starved workers. Their P95 is
   2.3-3.3x worse than state-aware policies from 12 req/s upward.
2. GPU-aware beats join-the-shortest-queue near saturation on Poisson and bursty
   traffic. At 20-24 req/s it cuts P95 by 15-27% vs. least-outstanding:

   | Load | Least-outstanding | GPU-aware |
   |---|---|---|
   | Poisson, 24 req/s | 92 s | 72 s |
   | bursty, 24 req/s | 112 s | 82 s |

   Equal queue lengths do not mean equal waiting times when workers differ in speed
   and memory; the step-time model captures that.
3. It is not uniformly better. At moderate load the two are within noise. On the
   heavy-tail mix (80% short, 20% very long requests), least-outstanding is better at
   16-20 req/s (29 s vs. 39 s; 49 s vs. 57 s) and the two tie at 24 req/s. The
   estimated-completion-time score concentrates long requests on the fast workers. A
   hybrid (GPU-aware only once queues form) is a natural next step.
4. No cost on homogeneous hardware. With identical workers, GPU-aware reduces to
   least-outstanding (26.2 s vs. 26.3 s), and both beat random and round-robin by
   5-10%.
5. Router-local counters make routing immune to stale telemetry. GPU-aware with
   local in-flight counters stays flat (about 41 s) for polling intervals from 0 to 5 s.
   Policies that only see worker-*reported* queue lengths degrade as telemetry ages:

   | Policy, polled counters only | Fresh telemetry | 5 s old |
   |---|---|---|
   | least-outstanding | 46 s | 83 s |
   | GPU-aware | 41 s | 51 s |

   Stale counters make every request herd to the worker that looked idle at the last
   poll. Polled telemetry is fine for slow-changing signals (KV headroom, step-time
   model) but not for queue length.

Simulator validation. Replaying the open-loop traces of E3 (continuous, B = 32)
through the simulator and comparing with the live measurements:

| Arrival rate | Throughput sim / real | TPOT sim / real | Median e2e sim / real | Median TTFT sim / real |
|---|---|---|---|---|
| 0.5 req/s | 22.7 / 22.7 tok/s | 32 / 31 ms | 1.52 / 1.63 s | 0.05 / 0.16 s |
| 1 req/s | 44.7 / 44.8 tok/s | 35 / 40 ms | 1.60 / 2.06 s | 0.06 / 0.16 s |
| 2 req/s | 86.0 / 82.2 tok/s | 48 / 93 ms | 2.36 / 4.38 s | 0.07 / 0.18 s |

* Throughput agrees within 5% at every rate.
* Per-token latency agrees at low load but is underestimated about 2x at 2 req/s.
  The cost model comes from isolated decode steps; the real engine also pays per-step
  overheads that grow with batch size (KV concatenation, mask growth, padding, allocator
  releases).
* TTFT is consistently about 0.1 s low, because HTTP, tokenization and SSE
  overheads are not modelled.

So the simulator's *absolute* latencies are optimistic under load. The policy
comparisons rest on *relative* differences between policies sharing the same cost
model, which this bias affects much less.

## 6. Discussion

The research question was how quantization, dynamic batching and GPU-aware scheduling
can be combined to improve latency, throughput, memory efficiency and scalability
without giving up model quality. On this hardware the three techniques address
different bottlenecks, and the results suggest an order in which to apply them.

The kernel path comes first. The 10.9x gain from removing the KV copy in attention was
larger than anything the scheduling work produced, and until decode cost is close to
flat in batch size there is little for batching to amortize.

Continuous batching comes next. It gave 2.9x the throughput of request-level batching
and 9-44x lower median time to first token. The best batch limit was set by memory
rather than compute: B = 32 worked well, while B = 64 pushed the KV working set past
the point where this GPU slows down sharply and throughput collapsed. A KV-token
admission budget is therefore a better control than a fixed request count.

Quantization is best treated as a way to save memory, not time, at least without fused
low-bit kernels. INT8 halves the weights at no measurable quality cost but slows decode
by about 2x here. The saved memory is worth spending where memory is the constraint,
for example on a larger model (1.5B in INT4 beat 0.5B in FP16 in less memory) or on a
larger KV budget. On CUDA, fused kernels (`--quant-backend bnb`) should remove most of
the speed penalty.

Routing needs live state and a cost model that matches the hardware. With independent,
heterogeneous GPUs, state-blind policies were 2.3-3.3x worse at P95, and
estimated-completion-time routing improved on join-the-shortest-queue by a further
15-27% near saturation without hurting homogeneous clusters. Two details mattered.
First, the router has to count its own in-flight requests, because queue lengths polled
from workers go stale and cause herding. Second, the cost model must know whether
workers share a device: on one shared GPU, spreading requests evenly beat sending them
to the apparently fastest worker.

For this machine and the 0.5B model, a reasonable operating point is FP16 weights,
continuous batching with B = 32 and a KV-token budget, and one worker per GPU. That gave
80 tokens/s with sub-second median time to first token at 32 concurrent users, and up to
107 tokens/s at 64 users with some queueing. INT8 is worth using only when memory is the
limiting factor.

A few observations are likely to hold on other hardware as well:

- A contiguous KV cache that changes shape every step works against a caching
  allocator (here 17.8 GB reserved for under 1 GB live). Paged KV blocks, as in vLLM, or
  a periodic cache release are needed.
- Prefill does not batch on a compute-bound device, so prompt-heavy traffic limits what
  batching can gain. Chunked prefill and prefill/decode disaggregation address this.
- Quantization that leaves benchmark scores unchanged can still change outputs: INT8
  altered 61% of 64-token greedy completions while matching FP32 on perplexity and
  ARC-Easy.
- Long benchmark sessions on a shared machine drift; swap grew from 4 GB to 14 GB during
  one routing session. Starting fresh processes for each configuration, or randomizing
  run order, is needed for fair comparisons.

## 7. Conclusion and future work

This project produced a reproducible LLM serving stack with a quantizer, a batching
engine, telemetry-reporting workers, a state-aware router, fault handling and a
calibrated simulator, and used it to measure how these parts interact on a single
Apple-silicon GPU. The main conclusion is about ordering:

1. make the kernels efficient;
2. batch continuously, within a KV-memory budget;
3. use quantization to trade speed for memory where memory is short;
4. route on live state, with a cost model that reflects how workers share hardware.

Every number in this report can be regenerated with the scripts in the repository.

The most useful next steps, roughly in order:

1. Run the system on CUDA GPUs with fused INT8/INT4 kernels (bitsandbytes or Marlin) and
   one worker per GPU. This would check the simulated routing results on real
   independent devices.
2. Replace the contiguous KV cache with fixed-size pages. This removes the 83-124%
   padding overhead and the allocator problem.
3. Add chunked prefill, so long prompts do not stall decoding for other requests.
4. Make the router co-location-aware (a shared load term for workers on the same
   device), and fall back to join-the-shortest-queue when queues are short.
5. Use calibrated quantization (GPTQ or AWQ) to recover most of the INT4 quality loss.

## 8. Limitations

* One Apple-silicon GPU, no CUDA. The framework supports CUDA (device selection,
  NVML utilization, bitsandbytes kernels), but every number here comes from MPS. Its
  kernel library, memory system (unified, swappable) and dispatch overheads differ from
  a datacenter GPU's, so absolute numbers do not transfer. The method and the relative
  trends are the contribution.
* Live multi-worker experiments share one GPU (E4-E6). Independent-GPU behaviour is
  studied only in simulation (E7). The simulator matches live throughput within 5% but
  underestimates per-token latency about 2x at higher load.
* Small models (0.5B and 1.5B). Larger models make memory pressure, and so
  quantization and KV budgeting, more important.
* Round-to-nearest quantization, no fused low-bit kernels. GPTQ/AWQ calibration and
  fused GEMMs would change both the quality and the speed results.
* Contiguous, padded KV cache rather than paged blocks.
* Statistics. Live experiments are single runs (simulations use 5 seeds). On a shared
  laptop, run-to-run variation in live routing P95 is large (up to ~50%), so small live
  differences between policies are not significant.
* Untested deployment files. The Docker and docker-compose files in `deploy/` were
  written for CUDA hosts and not exercised (no Docker on the test machine).

## 9. Reproducing and extending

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

Extension points:

* New routing policy: subclass `Policy` and register it in `POLICIES`. It is then used
  by the router, the simulator and the experiments.
* New hardware: run `scripts/run_profiles.sh` there; the simulator recalibrates from
  the new profiles.

## 10. Experiment status

| Experiment | Status | Raw results |
|---|---|---|
| E0 GQA kernel ablation | Done | `results/profile/qwen0.5b_fp16*.json` |
| E1 precision profiles (0.5B x 6 formats, 1.5B x 3) | Done | `results/profile/` |
| E2 quality (0.5B x 6, 1.5B x 3) | Done | `results/quality/` |
| E3 batching, closed and open loop | Done | `results/batching/` |
| E4 scaling (1-2 workers on one GPU) | Done (2 workers at 64 clients and 3 workers exhausted memory) | `results/scaling/` |
| E5 live routing (heterogeneous pool, 3 traffic patterns x 4 policies) | Done | `results/routing/` |
| E6 fault tolerance (SIGTERM and SIGKILL) | Done | `results/fault/` |
| E7 simulated routing, validation, staleness | Done | `results/sim/` |

Superseded runs kept as evidence for the methodology issues described above:

* `results/profile/first_pass/`: profiles that overlapped with other jobs.
* `results/batching_allocator_bloat/`: batching runs before the allocator fix.
* `results/routing_drift/`: live routing runs with a shared, drifting cluster.

## 11. Re-running the experiments

Every experiment writes one JSON per run and skips runs whose output already exists.
To reproduce from scratch, delete the corresponding `results/` folder first.

```bash
source .venv/bin/activate
scripts/resume.sh            # keeps the Mac awake (caffeinate) and runs scripts/run_all.sh
```

| Step | Command | Time on the M4 |
|---|---|---|
| E0/E1 profiles | `scripts/run_profiles.sh` | ~1.5 h |
| E2 quality | `scripts/run_quality.sh` | ~2 h |
| E3 batching | `python -m bench.experiments batching` | ~1.5 h |
| E4 scaling | `python -m bench.experiments scaling` | ~20 min |
| E5 live routing | `python -m bench.experiments routing` | ~45 min |
| E6 fault tolerance | `python -m bench.experiments fault` | ~5 min |
| E7 simulation (CPU only) | `python -m bench.sim_experiments` | ~5 min |
| Figures and tables | `python -m analysis.figures` | ~1 min |

Notes for anyone continuing this work:

* Close memory-hungry applications first. The machine has 16 GB of unified memory,
  shared by the GPU, the model workers and the OS. Watch `sysctl vm.swapusage`; swap
  growth was the main source of slowdowns.
* `results/logs/` holds each worker's and router's log. Each run's JSON holds its
  configuration, a summary, per-request timings, and a telemetry time series
  (`samples`).
* `report/tables.json` contains every number quoted in this report.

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
