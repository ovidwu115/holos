# Holos — Independent Implementation (arXiv:2604.02334)

Independent implementation / reproduction of
[Holos: A Web-Scale LLM-Based Multi-Agent System for the Agentic Web](https://arxiv.org/abs/2604.02334).

> **Not affiliated with the paper authors. Not the official Holos implementation.**
>
> **Benchmark scope:** seed generation / retrieval, **not** 1M live LLM agents.
> See [Benchmark](#benchmark-million-seed-stress-test) before quoting any numbers.

`holos.py` is pure Python + NumPy and runs offline.

## Installation

```bash
git clone https://github.com/ovidwu115/holos
cd holos
pip install numpy
```

## Usage

Run the full pipeline:

```bash
python holos.py demo
```

Run the economic simulation:

```bash
python holos.py sim
```

Run the benchmark:

```bash
python bench_nuwa.py
```

Run the Gemini version:

```bash
python holos_gemini.py
```

Example output:

```text
✨ [NuwaEngine] 成功生成 Agent: agent_e7a2c8 (Role: Web Crawler)
✨ [NuwaEngine] 成功生成 Agent: agent_63faab (Role: Data Analyst)

🚀 [Orchestrator] 任務 Pipeline 通過 DAG 驗證，最佳執行順序: ['task_1', 'task_2']

🤖 [Agent agent_e7a2c8] 正在處理任務: '抓取網頁資料'
🤖 [Agent agent_63faab] 正在處理任務: '分析抓取到的數據'

✅ [Pipeline 執行完畢結果]:
{
  "task_1": {
    "status": "success",
    "result": "Processed '抓取網頁資料' with inputs {}",
    "agent_id": "agent_e7a2c8"
  },
  "task_2": {
    "status": "success",
    "result": "Processed '分析抓取到的數據' with inputs {'task_1': \"Processed '抓取網頁資料' with inputs {}\"}",
    "agent_id": "agent_63faab"
  }
}
```

## Benchmark: Million-Seed Stress Test

> **Scope — read this before quoting the numbers:**
> This benchmarks **seed generation / retrieval, no LLM**.
> It is **NOT** 1,000,000 live LLM agents.
> The Ray distributed stress test is tracked separately below as a known
> bottleneck — it ended in `OutOfMemoryError` on a single node, not a
> completed run.

### Seed creation scales linearly

![Holos bench_nuwa.py — Seed creation scaling and lookup / retrieval latency vs population](docs/bench/holos_million_bench.png)

- `N = 1,000,000` seeds created in **8.6 s** — **116,819 seeds/s, no LLM**
- Disk: **193.4 MB** (**193 B/agent**; 10M est. 1.93 GB)
- RSS: **1,338 MB** total (vector index **1,024 MB = 1,024 B/agent**)
- Final RSS: **1,352 MB**

### The bottleneck is retrieval, not point lookup

![Holos at N=1,000,000 — Key latencies (bench_nuwa.py, no LLM)](docs/bench/holos_million_latency_1M.png)

| Population | Point lookup mean / P99 (ms) | Top-10 retrieval mean / P99 (ms) |
| --- | --- | --- |
| 10 | 0.009 / 0.022 | 0.01 / 0.03 |
| 100 | 0.009 / 0.018 | 0.01 / 0.02 |
| 1,000 | 0.012 / 0.025 | 0.04 / 0.06 |
| 10,000 | 0.011 / 0.018 | 0.46 / 0.82 |
| 100,000 | 0.013 / 0.023 | 7.34 / 7.78 |
| 1,000,000 | 0.014 / 0.021 | 74.96 / 84.18 |

- **Point lookup stays flat** from 10 → 1M: mean 0.009 ms → 0.014 ms.
- **Top-10 retrieval is the scaling friction**: 0.46 ms @ 10k → 7.34 ms @ 100k → 74.96 ms @ 1M.
- **JIT instantiate** (profile fetch + S-MMR K=5, 40-tool pool): mean **0.31 ms**, P99 **0.38 ms**.

### Reproduce

```bash
python bench_nuwa.py
```

<details>
<summary>Raw benchmark output</summary>

```text
  seeds    50,000     0.3s
  seeds   100,000     0.6s
  seeds   149,999     0.9s
  seeds   199,997     1.3s
  seeds   249,995     1.7s
  seeds   299,992     2.1s
  seeds   349,991     2.6s
  seeds   399,983     3.0s
  seeds   449,978     3.4s
  seeds   499,973     3.8s
  seeds   549,964     4.2s
  seeds   599,958     4.7s
  seeds   649,952     5.1s
  seeds   699,937     5.6s
  seeds   749,934     6.1s
  seeds   799,927     6.5s
  seeds   849,916     7.0s
  seeds   899,907     7.5s
  seeds   949,897     8.0s
  seeds   999,880     8.5s
  seeds 1,000,000     8.6s

N=1,000,000  create 8.6s (116,819 seeds/s, no LLM)
disk: 193.4 MB  (193 B/agent; 10M est 1.93 GB)
RSS: 1338 MB total (vector index 1024 MB = 1024 B/agent)

population | point lookup mean/P99 (ms) | top-10 retrieval mean/P99 (ms)
        10 |   0.009 /   0.022        |     0.01 /     0.03
       100 |   0.009 /   0.018        |     0.01 /     0.02
     1,000 |   0.012 /   0.025        |     0.04 /     0.06
    10,000 |   0.011 /   0.018        |     0.46 /     0.82
   100,000 |   0.013 /   0.023        |     7.34 /     7.78
 1,000,000 |   0.014 / 0.021        |    74.96 /    84.18

JIT instantiate (profile fetch + S-MMR K=5, 40-tool pool): mean 0.31 ms, P99 0.38 ms
final RSS 1352 MB
```

</details>

## Ray / KubeRay Stress Test (Known Bottleneck)

A Ray-based distributed stress test was attempted separately from the
million-seed benchmark above. On a single node it ended in
`ray.exceptions.OutOfMemoryError` after starting 82 Python worker
processes. This is a known, unfinished item — not a completed
million-agent run.

A small KubeRay job (100 agents) on a GKE Ray cluster did succeed:

![Setup KubeRay cluster for million-agent stress test](docs/bench/million-agent-gke-ray-cluster.png)

```bash
ray job submit \
  --address="http://127.0.0.1:8265" \
  --submission-id="million-agent-100-v10" \
  --working-dir ./ray_stress_job \
  --no-wait \
  -- python million_agent_stress.py --target-agents 100 --batch-size 10 --step-rounds 1

ray job status --address="http://127.0.0.1:8265" million-agent-100-v10
# Job 'million-agent-100-v10' succeeded
```

![10 to 100 agents stress test](docs/bench/million-agent-gke-ray-cluster-10-agent.png)
