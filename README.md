# GPU-Efficient Distributed Infrastructure for LLM Inference

[![tests](https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/soumyadipsarkar2/gpu-efficient-llm-inference/actions/workflows/ci.yml)

CSCE 685 Directed Studies project, Soumyadip Sarkar.

`llmserve` is a small, self-contained LLM serving stack built to study how weight
quantization, request batching and request routing affect the latency, throughput,
memory use and output quality of LLM inference. It includes the serving system itself,
a benchmark harness, a calibrated cluster simulator, and the scripts that produce every
number and figure in the reports.

- Final report (course submission): [`report/CSCE685_Final_Report.pdf`](report/CSCE685_Final_Report.pdf)
- Full technical report (all experiments and methodology notes): [`report/technical_report.md`](report/technical_report.md)

![architecture](report/figures/architecture.svg)

## Main results

All measurements were taken on an Apple M4 (8-core GPU, 16 GB unified memory) with
Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct.

| Area | Result |
|---|---|
| Attention kernel | Avoiding Hugging Face's `repeat_kv` copy for grouped-query attention makes decode steps up to 10.9x faster, with identical outputs. |
| Quantization | INT8 halves weight memory with no measurable quality loss; INT4 saves 3.6x but costs 15-21% perplexity. Without fused low-bit kernels both are slower than FP16 (about 2x and 4x at batch 1). |
| Batching | Continuous batching reaches 107 tokens/s, 2.9x request-level batching and 3.5x serial, with much lower time to first token. B = 32 is the best batch limit on this machine; B = 64 collapses. |
| Memory | A contiguous KV cache that changes shape every step made the MPS caching allocator reserve 17.8 GB for under 1 GB of live data; a periodic cache release fixes it. |
| Routing | In an 8-GPU heterogeneous simulation, GPU-aware routing cuts P95 latency 2.3-3.3x vs. random/round-robin and 15-27% vs. join-the-shortest-queue near saturation. With all workers on one shared GPU, plain round-robin does better. |
| Fault tolerance | The router stops using a crashed worker within one poll; only requests already streaming from it are lost. |

## Repository layout

| Path | Contents |
|---|---|
| `llmserve/quant.py` | INT8 (per-channel) and INT4 (group-wise, packed) weight-only quantization |
| `llmserve/attention.py` | GQA-aware SDPA attention for Qwen2 models |
| `llmserve/engine.py` | Inference engine: serial, static and continuous batching over a shared KV cache, KV-budget admission, telemetry |
| `llmserve/worker.py` | FastAPI model worker: `/generate` (JSON or SSE), `/stats`, `/health`, `/metrics` |
| `llmserve/router.py` | Asynchronous gateway: telemetry polling, health checks, retries, streaming proxy |
| `llmserve/policies.py` | Routing policies: random, round-robin, least-outstanding, GPU-aware |
| `llmserve/cluster.py` | Starts a router and N workers from a YAML file |
| `llmserve/sim/` | Discrete-event cluster simulator calibrated from measured profiles |
| `bench/` | Workload generator, streaming load client, profiler, quality evaluation, experiment drivers |
| `analysis/figures.py` | Produces every figure and `report/tables.json` |
| `configs/` | Example cluster configurations |
| `deploy/` | CUDA Dockerfile and docker-compose (written for CUDA hosts; not tested in this study) |
| `results/` | Raw JSON for every run, with per-request timings and telemetry |
| `tests/` | Unit tests (run on CPU with a tiny random model) |

## Quick start

Requires Python 3.10 or newer. The device is chosen automatically (CUDA, then Apple
MPS, then CPU) or set with `--device` / `LLMSERVE_DEVICE`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

Start one worker and send a request:

```bash
python -m llmserve.worker --precision fp16 --policy continuous --max-batch 32 --port 8001
curl -s localhost:8001/generate -H 'content-type: application/json' \
     -d '{"prompt": "What is a KV cache?", "max_tokens": 64}'
```

Start three workers behind the GPU-aware router:

```bash
python -m llmserve.cluster configs/cluster_hetero.yaml
curl -sN localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"prompt": "Explain continuous batching.", "max_tokens": 64, "stream": true}'
curl -s localhost:8000/stats
```

On CUDA, `--quant-backend bnb` uses bitsandbytes kernels for INT8/INT4.

## Reproducing the experiments

Each experiment writes one JSON file per run under `results/` and skips runs that
already exist, so it can be stopped and resumed. Delete a results folder to re-run it.

| Experiment | Command | Time on the M4 |
|---|---|---|
| E0/E1 kernel and precision profiles | `scripts/run_profiles.sh` | ~1.5 h |
| E2 model quality | `scripts/run_quality.sh` | ~2 h |
| E3 batching | `python -m bench.experiments batching` | ~1.5 h |
| E4 scaling | `python -m bench.experiments scaling` | ~20 min |
| E5 live routing | `python -m bench.experiments routing` | ~45 min |
| E6 fault tolerance | `python -m bench.experiments fault` | ~5 min |
| E7 simulated routing | `python -m bench.sim_experiments` | ~5 min |
| Figures and tables | `python -m analysis.figures` | ~1 min |
| Report PDFs | `python scripts/build_report.py` | ~10 s |

`scripts/run_all.sh` runs all of them in order, and `scripts/resume.sh` does the same
while keeping a Mac awake. Close memory-hungry applications first; on a 16 GB machine,
swap growth was the main source of slow or noisy runs.

## Extending the project

- New routing policy: subclass `Policy` in `llmserve/policies.py` and add it to
  `POLICIES`. The router, the simulator and the experiment drivers pick it up.
- New hardware: run `scripts/run_profiles.sh` on it. The simulator reads the new
  profiles from `results/profile/`.
- New model: any Hugging Face causal LM loads. The GQA attention patch applies to
  Qwen2-family models; others use the stock attention.
- Multi-GPU node: run one worker per GPU, as in `configs/cluster_cuda_4gpu.yaml`.

Suggested next steps are listed in Section 7 of the final report.
