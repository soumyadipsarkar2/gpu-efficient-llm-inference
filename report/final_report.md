<p class="repo">GitHub repository: <a href="https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference">https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference</a></p>

# Design and Evaluation of GPU-Efficient Distributed Infrastructure for Large Language Model Inference

<p class="sub">CSCE 685 Directed Studies, Final Report<br>Soumyadip Sarkar<br>December 2026</p>

## Abstract

This project studies how three techniques affect the cost of serving a large language
model: weight quantization, request batching and GPU-aware request routing. I built a
small serving system, `llmserve`, with an INT8/INT4 weight quantizer, an inference engine
with serial, request-level and continuous batching, HTTP model workers that report their
runtime state, a router with four load-balancing policies, and a discrete-event simulator
calibrated from measurements. All experiments ran on an Apple M4 GPU with Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct.

The largest gain came from the attention code: avoiding a key-value cache copy made
decode steps up to 10.9x faster. INT8 weights halved memory with no measurable quality
loss, but without fused kernels both INT8 and INT4 decoded more slowly than FP16.
Continuous batching reached 107 tokens/s, 2.9x request-level batching and 3.5x serial
execution, and exposed an allocator problem that I fixed.

In a simulated heterogeneous cluster, GPU-aware routing reduced P95 latency by
2.3-3.3x compared with random and round-robin routing, and by 15-27% compared with
join-the-shortest-queue near saturation. On a single shared GPU it did not help. All
code, raw results and scripts are in the repository above.

## 1. Introduction

Serving an LLM has two phases with different costs. Prefill processes the whole prompt
in one pass and produces the first output token. Decode then generates one token per
forward pass, and each pass reads all of the model weights and the growing key-value
(KV) cache. A single decode step does little arithmetic per byte of memory read, so a GPU
serving one request at a time is mostly idle. Serving systems therefore make three
linked decisions: what numerical precision to store the weights in, how to group
concurrent requests into batches, and how to spread requests across model replicas.

The research question of the proposal was: how can quantization, dynamic batching and
GPU-aware distributed scheduling be combined to improve the latency, throughput, memory
efficiency and scalability of LLM inference while preserving useful model quality?

To answer it I built the serving system described in Section 3 and ran eight groups of
experiments (E0 to E7):

| Experiment | Question |
|---|---|
| E0 | Is there a kernel-level bottleneck in decoding? |
| E1 | How do numerical formats trade memory against speed? |
| E2 | How do they affect model quality? |
| E3 | How do the batching policies compare? |
| E4 | Does adding replicas help? |
| E5 | How do the routing policies compare on live workers? |
| E6 | How does the system behave when a worker fails? |
| E7 | How do the routing policies compare on a larger simulated cluster? |

This report summarizes the design, the main results, and what someone continuing the
work needs to know. A longer write-up with every table is in
`report/technical_report.md` in the repository.

## 2. Background

Orca [1] introduced iteration-level ("continuous") batching, where the batch is rebuilt
at every decode step so that new requests can join and finished ones can leave. vLLM [2]
added paged KV-cache allocation, and Sarathi-Serve [3] studies the interference between
prefill and decode within a batch.

LLM.int8() [4], GPTQ [5] and AWQ [6] show that 8-bit and 4-bit weights can preserve most
of the quality of FP16. Their speedups come from fused low-bit matrix-multiply kernels.

Grouped-query attention (GQA) [7] lets several query heads share one key-value head;
Qwen2.5-0.5B has 14 query heads and 2 KV heads. For load balancing,
join-the-shortest-queue and power-of-two-choices [8] are standard baselines, and
DistServe [9] and Splitwise [10] place prefill and decode on different machines.

## 3. System design

![Figure 1](figures/architecture.svg){: style="max-width:88%"}

*Figure 1. Architecture. Clients send requests to the router, which dispatches them to
model workers based on their reported state. The simulator reuses the router's policy
code.*

**Quantizer** (`llmserve/quant.py`). INT8 uses one symmetric scale per output channel.
INT4 uses groups of 64 input columns, each with its own scale and zero point, and packs
two 4-bit codes into each byte. All linear layers are replaced, and the tied input
embedding and output head share a single quantized tensor. Weights are dequantized to
FP16 just before each matrix multiply, so the code runs on CUDA, Apple MPS and CPU
alike. On CUDA, bitsandbytes kernels can be used instead.

**Engine** (`llmserve/engine.py`). Each worker runs one model replica and one scheduling
thread. There are three batching policies:

- `serial` handles one request at a time.
- `static` waits until a batch is full or a time window expires, then runs that batch
  until its longest request finishes.
- `continuous` admits waiting requests before every decode step, as long as a batch slot
  and KV-cache budget are free.

All running sequences share one KV cache with an explicit padding mask. New requests are
prefilled as a right-padded group, left-padded with zeros to the batch length, and
appended; finished rows are removed and fully padded columns trimmed. Admission reserves
`prompt + max_tokens` tokens of KV budget per request. With FP32 weights all three
policies produce token-for-token the same output as unbatched greedy decoding, which the
unit tests check.

**GQA-aware attention** (`llmserve/attention.py`). The stock Hugging Face code expands
the KV cache with `repeat_kv`, materializing a 7x copy in every layer at every step. The
patch instead reshapes the query so that the attention kernel reads the unexpanded cache
directly.

**Workers, router and policies** (`llmserve/worker.py`, `router.py`, `policies.py`).
Each worker is a FastAPI service with a streaming `/generate` endpoint and a `/stats`
endpoint. `/stats` reports queue depth, active batch size, free KV budget, device memory,
and a least-squares fit of decode step time `t(b) = a + c*b`.

The router polls `/stats` every 100 ms and also keeps its own count of in-flight requests
per worker. It marks a worker unhealthy after two failed polls, and retries a request
elsewhere if the chosen worker cannot be reached. It supports four policies: random,
round-robin, least-outstanding (join-the-shortest-queue) and GPU-aware. The GPU-aware policy picks the worker with the lowest estimated completion time. The
estimate combines the request's prefill cost, its decode time at the worker's resulting
batch size, the expected wait for a batch slot, and a penalty when the worker's free KV
budget is too small for the request.

**Simulator** (`llmserve/sim/simulator.py`). The simulator models each worker as a
continuously batched server. Its decode and prefill costs are interpolated from the
measured profiles of E1, and it uses the same policy objects as the live router. It is
used for clusters of independent GPUs, which were not available for live tests.

**Benchmark harness** (`bench/`). Prompts are built from WikiText-2 paragraphs and trimmed
to target lengths. There are three request classes:

| Class | Prompt tokens | Output tokens |
|---|---|---|
| short | 32-128 | 32-64 |
| medium | 256-512 | 64-128 |
| long | 1024-1536 | 128-256 |

Traces mix these classes with closed-loop, Poisson or bursty arrivals, and are saved so
every configuration replays the same requests. The load client streams responses and
records time to first token (TTFT), end-to-end latency and tokens generated, while
sampling worker telemetry.

## 4. Experimental setup

All experiments ran on a MacBook with an Apple M4 chip (10-core CPU, 8-core GPU, 16 GB
of unified memory), using PyTorch 2.5.1 on the MPS backend and Transformers 4.46.3. No
CUDA GPU was available.

The code supports CUDA, but every number below comes from the Apple GPU, so absolute
values will differ on data-center hardware. Workers in the multi-worker experiments (E4
to E6) share the single GPU; independent GPUs are studied only in simulation (E7).

Output lengths were fixed in all timing runs so that configurations do the same amount
of work.

## 5. Results

### 5.1 Kernel bottleneck (E0)

![Figure 2](figures/e0_gqa_ablation.png){: style="max-width:68%"}

*Figure 2. Decode-step time for Qwen2.5-0.5B FP16 with the stock attention and with the
GQA-aware attention.*

With the stock attention, step time grew with batch size times context length, so
batching barely raised throughput. At batch 32 with 2,048 tokens of context, one step
took 902 ms. With the patch, step time stays near the batch-1 cost of about 30 ms up to
batch 32: 83 ms at that same point, a 10.9x speedup. Outputs are unchanged. Every later
experiment uses the patched attention.

### 5.2 Precision, memory and quality (E1, E2)

Table 1 summarizes the precision results for Qwen2.5-0.5B.

| Format | Weights (MiB) | Decode tok/s, batch 1 | Decode tok/s, batch 32 | WikiText-2 perplexity | ARC-Easy accuracy | Outputs identical to FP32 |
|---|---|---|---|---|---|---|
| FP32 | 1885 | 29 | 443 | 15.79 | 65.6% | (reference) |
| FP16 | 942 | 33 | 722 | 15.79 | 65.7% | 88% |
| BF16 | 942 | 34 | 722 | 15.80 | 65.4% | 70% |
| INT8 | 472 | 16 | 337 | 15.75 | 66.2% | 39% |
| INT4 | 265 | 8 | 185 | 19.04 | 63.3% | 0% |

*Table 1. Qwen2.5-0.5B, context 512 for decode speed. ARC-Easy uses all 2,376 test
questions, so differences under about 2 points are not significant. "Identical" means the
same 64 greedy tokens on 33 prompts.*

FP16 and BF16 were the fastest formats. INT8 and INT4 reduce weight memory by 2x and
3.6x, but each decode step must first dequantize every weight. That costs about 33 ms
(INT8) and 100 ms (INT4) on top of a 30 ms FP16 step. Because this cost does not depend
on batch size, the penalty shrinks as batches grow: FP16 is 2.1x faster than INT8 at
batch 1 and 1.9x at batch 64.

Keeping the large embedding and output matrix in FP16 makes INT4 up to 29% faster and
recovers about a third of its perplexity loss, for 187 MiB of extra memory.

INT8 had no measurable effect on perplexity or ARC-Easy accuracy, but it still changed
the exact wording of most longer outputs. Round-to-nearest INT4 had a real quality cost.

The 1.5B model showed the same pattern:

| Format | Weights (MiB) | Perplexity | ARC-Easy (1,000 questions) |
|---|---|---|---|
| FP16 | 2944 | 10.65 | 76.2% |
| INT8 | 1474 | 10.69 | 75.6% |
| INT4 | 828 | 12.30 | 71.3% |

The 1.5B model in INT4 (828 MiB) is both smaller and more accurate than the 0.5B model in
FP16 (942 MiB, 65.7%). When memory is the constraint, a larger quantized model can be the
better choice.

### 5.3 Batching (E3)

![Figure 3](figures/e3_batching.png)

*Figure 3. One FP16 worker serving a closed-loop mixed workload (about 450 prompt tokens
and 83 output tokens per request on average): throughput, P95 time to first token and P95
latency against the number of concurrent clients.*

**Serial and static batching.** Serial execution stayed at about 30 tokens/s regardless
of load. Additional clients only waited longer: median TTFT rose from 0.2 s with one
client to 18.6 s with eight.

Static batching reached only 31-37 tokens/s. A batch has to wait for its longest request,
so batches empty out and average occupancy stayed at 4-7 even with 16-32 clients, and
padding prompts to the longest one in the batch increased the stored KV cache by 83-124%.

**Continuous batching.** Continuous batching did much better:

| Policy | Clients | Throughput | Median TTFT |
|---|---|---|---|
| continuous, B = 32 | 8 | 53 tok/s | 0.42 s |
| static | 8 | 32 tok/s | 7.5 s |
| serial | 8 | 31 tok/s | 18.6 s |
| continuous, B = 32 | 64 | 107 tok/s (peak) | – |

The batch limit mattered. With B = 8, requests queued once there were more clients than
slots: median TTFT was 30 s at 32 clients, against 0.9 s with B = 32. With B = 64 and 64
clients, throughput collapsed to 28 tokens/s with a P95 latency of 669 s. Sixty-four long
sequences pushed the KV cache past the point (about 1-1.5 GB) where this GPU slows down
sharply. On this machine B = 32 is the best setting, and a KV-token budget is a better
admission limit than a fixed request count.

**Open-loop arrivals.** With Poisson arrivals of short requests (0.5 to 2 requests/s),
static batching matched continuous throughput. However, its median TTFT was 1.8x to 9x
worse, and lengthening the batching window from 0 to 400 ms only added delay.

**Prefill does not batch on this GPU.** Prefilling 8 prompts of 512 tokens took as long as
prefilling them one at a time, about 2,200 prompt tokens/s, so batching only speeds up
decoding.

**Allocator problem.** During these runs, throughput dropped at high concurrency, and one
worker eventually took about 10 s per step. The cause was memory, not compute. The MPS caching allocator had reserved 17.8 GB, more
than the machine's RAM, while under 1 GB was in use, and macOS was swapping. Continuous
batching changes the KV cache's shape every step, and the allocator kept every freed
block of every size. I added a check that returns cached memory to the driver when the
reserved amount exceeds live usage by a set margin. After the fix, reserved memory stayed
at 1.1-1.3 GB, throughput at 32 clients rose from 46 to 80 tokens/s, and the release step
cost 0.4% of run time.

All batching results in this report were measured after the fix.

### 5.4 Replicas on one GPU (E4)

Running two FP16 workers on the same GPU behind the router lowered throughput by 17-31%
compared with one worker:

| Clients | 1 worker | 2 workers |
|---|---|---|
| 4 | 52 tok/s | 43 tok/s |
| 16 | 74 tok/s | 51 tok/s |
| 32 | 80 tok/s | 60 tok/s |

The two processes compete for the same compute and memory, and each runs smaller, less
efficient batches. Two workers at 64 clients, and three workers at high load, ran out of
memory on the 16 GB machine and were not measured. One worker behind the router performed
the same as a worker accessed directly, so the router adds little overhead.

### 5.5 Routing (E5, E7)

![Figure 4](figures/e7_sim_hetero.png)

*Figure 4. Simulated P95 latency against offered load on an 8-GPU heterogeneous cluster
(mean of 5 seeds; the band shows the range).*

**Simulated cluster (E7).** The simulated cluster has eight independent GPUs: three FP16
workers, two slower INT8 workers, two FP16 workers with a small KV budget, and one FP16
worker on a GPU half as fast. Random and round-robin routing ignore these differences. Their P95 latency was 2.3-3.3x
worse than the state-aware policies from 12 requests/s upward.

Near saturation (20-24 requests/s) on Poisson and bursty traffic, GPU-aware routing
reduced P95 latency by 15-27% compared with least-outstanding:

| Traffic at 24 req/s | Least-outstanding | GPU-aware |
|---|---|---|
| Poisson | 92 s | 72 s |
| Bursty | 112 s | 82 s |

It was not better everywhere. At moderate load the two were within noise, and on a
heavy-tailed mix (80% short, 20% long requests) least-outstanding was better at 16-20
requests/s because GPU-aware routing concentrated long requests on the fast workers. On a
homogeneous cluster the two policies performed the same (26.2 s and 26.3 s at 24
requests/s).

![Figure 5](figures/e7_sim_staleness.png){: style="max-width:52%"}

*Figure 5. Effect of stale telemetry. Policies that rely only on queue lengths reported by
the workers degrade as the polling interval grows; the router's own in-flight counts do
not go stale.*

Counting in-flight requests in the router matters. Least-outstanding using only polled
queue lengths degraded from 46 s to 83 s P95 when telemetry was 5 s old, because requests
piled onto whichever worker had looked idle at the last poll. With router-side counts,
the polling interval made no difference.

**Simulator accuracy.** I replayed the single-worker traces of E3 through the simulator and
compared the results with the live measurements:

- Throughput agreed within 5%.
- Per-token latency agreed at low load but was underestimated by about 2x at 2
  requests/s, because the real engine has per-step overheads (cache concatenation,
  padding, memory release) that the micro-benchmarks did not capture.

The simulator's absolute latencies are therefore optimistic under load. The policy
comparisons rely on differences between policies under the same cost model.

**Live routing on one GPU (E5).** Three workers (FP16, INT8, and FP16 with a small KV
budget) shared the one GPU, and each policy was run on a freshly started cluster with
three traffic patterns.

Here GPU-aware routing did not reduce end-to-end latency. Round-robin was best on Poisson
traffic (P95 90 s against 139 s for GPU-aware), although GPU-aware had the best P95 TTFT
on bursty and heavy-tailed traffic. The reason is that co-located workers are not
independent:

- Decode steps at these batch sizes are limited by CPU-side kernel-launch overhead, so
  spreading requests over three processes uses three CPU threads in parallel.
- The GPU-aware policy saw the FP16 worker's fast recent steps as spare capacity. Those
  steps were fast because the other workers were idle, so it overloaded that worker.

A per-worker speed model is suitable for independent GPUs but not for workers that share
a device.

### 5.6 Fault tolerance (E6)

I killed one of three workers 20 s into a run of 100 requests:

| Kill method | Requests succeeded | Notes |
|---|---|---|
| Graceful shutdown (SIGTERM) | 100 of 100 | The server finished its in-flight requests before exiting. |
| Crash (SIGKILL) | 97 of 100 | The three failures were the requests streaming from the crashed worker at that moment. |

In both cases the router stopped sending traffic to the dead worker within two polling
intervals (at most 200 ms), and no later request was sent to it. Recovering a request
whose stream has already started would require resending the prompt from the client or
gateway.

## 6. Discussion

On this hardware the three techniques address different bottlenecks, and the results
suggest applying them in a particular order.

1. Make the kernels efficient. The 10.9x attention fix was a larger gain than any
   policy. Until decode cost is nearly flat in batch size, batching has little to
   amortize.
2. Batch continuously, with the batch limit set by KV memory rather than compute.
   This gave a 2.9x throughput gain and an order-of-magnitude reduction in TTFT.
3. Use quantization to save memory, not time. Without fused low-bit kernels it slows
   decoding. INT8 costs no measurable quality and is worth using whenever memory is the
   constraint, for example to fit a larger model or a larger KV budget.
4. Route on live state, with a cost model that matches the hardware.
    - On independent heterogeneous GPUs, routing on estimated completion time clearly
      beats state-blind policies, and modestly beats join-the-shortest-queue under heavy
      load.
    - The router must count its own in-flight requests rather than trust polled queue
      lengths.
    - It must also know whether workers share a device, since on a shared GPU even
      spreading worked best.

For this machine and the 0.5B model, a good operating point is FP16 weights, continuous
batching with B = 32 and a KV-token budget, and one worker per GPU. That gave 80 tokens/s
with sub-second median TTFT at 32 concurrent users.

Two methodological issues affected the experiments:

- Overlapping jobs. An early set of precision profiles ran while other jobs used the
  machine, and under-reported BF16, FP32 and INT8 speed by up to 2x. All profiles were
  re-measured on an idle GPU.
- Memory drift. Swap grew from 4 GB to 14 GB during long live-routing sessions, so
  policies run later in a session were at a disadvantage. The final routing runs start a
  fresh cluster for every policy.

Both superseded data sets are kept in `results/` for reference.

## 7. Limitations and future work

The study has several limitations:

- All measurements come from one Apple-silicon GPU, so absolute numbers do not transfer
  to data-center GPUs.
- Independent-GPU routing was only simulated, and the simulator is optimistic about
  latency under load.
- Only small models (0.5B and 1.5B parameters) were tested.
- The quantization is round-to-nearest without fused kernels.
- The KV cache is contiguous and padded rather than paged.
- Live experiments are single runs, and on a shared laptop their run-to-run variation is
  large, so small differences between live routing policies are not significant.

The most useful next steps are:

1. Run the system on CUDA GPUs, one worker per GPU, with fused INT8/INT4 kernels
   (`--quant-backend bnb`), to validate the simulated routing results.
2. Replace the contiguous KV cache with fixed-size pages, which would remove the padding
   overhead and the allocator problem.
3. Add chunked prefill so that long prompts do not stall other requests.
4. Make the GPU-aware policy aware of co-located workers, and fall back to
   join-the-shortest-queue at low load.
5. Use calibrated quantization (GPTQ or AWQ) to reduce the INT4 quality loss.

## 8. Notes for continuing the project

The repository README lists the layout and commands; the main points are below.

- Setup. Create a Python 3.10+ virtual environment and run
  `pip install -r requirements-dev.txt`. Then `pytest -q` runs the unit tests on CPU with
  a tiny random model.
- Running the system. `python -m llmserve.worker` starts one worker, and
  `python -m llmserve.cluster configs/cluster_hetero.yaml` starts three workers behind the
  router.
- Reproducing results. Each experiment is one command. For example,
  `python -m bench.experiments batching` runs E3, and `scripts/run_all.sh` runs
  everything in order (about 7 hours on the M4). Every run writes a JSON file to
  `results/` with its configuration, a summary, per-request timings and worker
  telemetry. Runs that already exist are skipped, so a stopped pipeline can be resumed
  with `scripts/resume.sh`.
- Figures and reports. `python -m analysis.figures` regenerates every figure and
  `report/tables.json`, and `python scripts/build_report.py` rebuilds the PDFs.
- Where to change things.
    - Routing policies are in `llmserve/policies.py`; a new subclass is used by both the
    router and the simulator.
    - The batching logic and the memory-release setting are in `llmserve/engine.py`.
    - Quantization is in `llmserve/quant.py`.
    - To calibrate the simulator for new hardware, run `scripts/run_profiles.sh` on it.
- Known issues.
    - On a 16 GB machine, keep total KV memory well under about 1.5 GB per process and run
    one worker per GPU.
    - The `deploy/` Docker files were written for CUDA hosts and have not been tested.
    - The GQA attention patch is specific to Qwen2-family models.

## References

[1] G.-I. Yu et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022.

[2] W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.

[3] A. Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024.

[4] T. Dettmers et al. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022.

[5] E. Frantar et al. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023.

[6] J. Lin et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024.

[7] J. Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023.

[8] M. Mitzenmacher. The Power of Two Choices in Randomized Load Balancing. IEEE TPDS 2001.

[9] Y. Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving. OSDI 2024.

[10] P. Patel et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. ISCA 2024.
