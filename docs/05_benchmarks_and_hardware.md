# 05 — Hardware & Inference Benchmarks

> **Not official Qwen:** LibreMemo is an **independent, unofficial research project** and is **not affiliated with, endorsed by, or released by Alibaba or the Qwen Team**.

All numbers below are empirically measured on local hardware (`NVIDIA RTX 5090` 32 GiB, `Intel Core Ultra 5 245K`, `NVIDIA B200` 192 GiB, and NVMe SSDs).

---

## 1. Multi-Table NVMe NVFP4 PLE Offload Scaling (`1` to `30` Tables)

Each PLE table (`~256.1M` params, `5.34M–5.35M` rows × `48` dim) occupies **`162.81 MiB`** on disk in bit-exact 32-byte aligned `NVFP4` (`E2M1` + `E4M3` block scales) vs. `488.42 MiB` in BF16. At `B=1`, each token issues `16` random 4 KB page reads per table.

| Tables | Total PLE Params | NVFP4 Disk Size | `B=1` Win `NO_BUFFERING` (ms) | `B=1` WSL `O_DIRECT` CPU/GPU (ms) | `B=1` GPU `cpu_pinned` (ms) | `B=1` GPU VRAM (ms) | `B=1` Warm `mmap` Win / WSL (ms) | `B=16` Win `NO_BUFFERING` / WSL `O_DIRECT` (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `256.1M` | `0.159 GB` | `1.610` (`p95 2.189`) | `1.384` / `1.162` | `0.219` | `0.194` | `0.002` / `0.087` | `25.462` / `21.081` |
| **3** | `768.2M` | `0.477 GB` | `5.161` (`p95 8.143`) | `3.612` / `3.440` | `1.025` | `0.587` | `0.005` / `0.212` | `78.740` / `27.640` |
| **7** | **`1,792.5M`** | **`1.113 GB`** | **`5.886`** (`p95 9.263`) | **`9.698` / `8.427`** | **`1.666`** | **`1.244`** | `0.014` / `0.434` | `184.736` / `90.818` |
| **15** | `3,841.0M` | `2.385 GB` | `10.371` (`p95 18.451`) | `21.194` / `17.780` | `2.463` | `2.629` | `0.026` / `1.208` | `399.954` / `171.333` |
| **30** | **`7,682.1M`** | **`4.770 GB`** | **`22.675`** (`p95 27.807`) | **`35.855` / `35.320`** | **`4.952`** | **`5.369`** | `0.058` / `1.491` | `805.020` / `377.973` |

### Zipf Hot-Row RAM Cache (`val_cache` Real Text, 7 Tables = `1.796B` PLE Params)

| Hot Cache Fraction | Cached Rows / Table | Total RAM Used (7 Tables, BF16) | Real Zipf Hit Rate | Mean 7-Table Decode Lookup (ms) | Median `p50` Lookup (ms) |
|---:|---:|---:|---:|---:|---:|
| **`1%`** | `53,348` | **`34.2 MB`** | **`76.46%`** | **`2.127 ms`** | `0.184 ms` |
| `2%` | `106,696` | `68.4 MB` | `77.50%` | `2.342 ms` | `0.189 ms` |
| `5%` | `266,739` | `170.9 MB` | **`78.75%`** | **`2.068 ms`** | **`0.166 ms`** |

---

## 2. RTX 5090 & CPU End-to-End Inference Speed (`244.9M` Backbone + `1.80B` PLE)

### RTX 5090 Prefill (`gpu_vram`)

| Sequence Length | 1-Loop (`16L`) | 2-Loop (`24L`) | 3-Loop (`32L`) |
|---:|---:|---:|---:|
| `512` | `69.11 ms` (`7,408.5 tok/s`) | `114.97 ms` (`4,453.2 tok/s`) | `122.57 ms` (`4,177.2 tok/s`) |
| `2048` | `56.02 ms` (`36,559.6 tok/s`) | `99.20 ms` (`20,645.9 tok/s`) | `111.56 ms` (`18,358.0 tok/s`) |
| **`8192`** | **`164.60 ms` (`49,770.0 tok/s`)** | **`209.72 ms` (`39,062.0 tok/s`)** | **`290.89 ms` (`28,162.3 tok/s`)** |

### Single-Stream `B=1` Decode (Eager PyTorch Prototype vs. `vLLM` NVFP4 + `XPress`)

| Platform & Backend | 1-Loop | 2-Loop | 3-Loop / Adaptive |
| :--- |---:|---:|---:|
| **RTX 5090 Eager `gpu_vram_bf16`** (`7` PLE tables) | `33.46 ms` (`29.88 tok/s`) | `60.05 ms` (`16.65 tok/s`) | `84.00 ms` (`11.90 tok/s`) |
| **RTX 5090 Eager `disk_pread_direct_sync`** (`7` PLEs on NVMe `O_DIRECT`) | — | `76.45 ms` (`13.08 tok/s`) | `110.98 ms` (`9.01 tok/s`) |
| **Core Ultra 5 245K (`8` threads) `cpu_ram_bf16`** | `36.36 ms` (`27.50 tok/s`) | `52.03 ms` (`19.22 tok/s`) | `64.87 ms` (`15.42 tok/s`) |
| **Core Ultra 5 245K (`8` threads) `disk_nvfp4_O_DIRECT_sync`** | — | — | `115.77 ms` (`8.64 tok/s`) |
| **RTX 5090 `vLLM` NVFP4 + `1×` `LoopDecisionDrafter`** (`1.81B` `BS=1` / `BS=512`) | — | — | **`167.1 tok/s` (`BS=1`) / `2,182.0 tok/s` (`BS=512`)** |
| **RTX 5090 `vLLM` `8.5B` `1.23 GiB` VRAM (`10` `O_DIRECT` PLEs + `XPress`, `20K` reqs)** | — | — | **`7,318.65 total tok/s`** (`6,982` PP / `336.5` agg TG) |

---

## 3. `SparsePLEAdamW` Training Memory Footprint (`RTX 5090`, 32 GiB)

Using custom Triton per-row `float8_e4m3fn` optimizer states (`~2.08 B/param` with stochastic rounding on BF16 weights), training the full backbone + `7` PLE tables simultaneously stays at **`18.48–18.49 GB` peak VRAM** on RTX 5090 (vs. `21.6+ GB` for FP32 AdamW PLE states alone).

---

## 4. RTX 5090 Wave5D Blackwell MXFP8 Training (`LibreMemo_1.8B_E312.7M-642.0M`)

Empirically profiled (`profile_wave5d.json`, `mbs=6/3/2/1`, `u=8/8/4/2`, `sac=qsa_olse`, SM120 QSA backward + MXFP8 linears, `B01–B08` packed, `5.62B+` live trained):

| Context Bucket | Wave5D Throughput (`tok/s`) | Peak VRAM | Notes |
|---:|---:|---:|---|
| `4,096` (`mbs=6, u=8`) | `22,480.7` | `24.17 GiB` | FlexAttn + `MmaMXF8Op` + M3 fused epilogues |
| `8,192` (`mbs=3, u=8`) | `20,945.8` | `25.46 GiB` | Live `Step 021240` `19,538 tok/s` |
| `16,384` (`mbs=2, u=4`) | `18,211.4` | `23.32 GiB` | SM120 QSA `cp.async` kernel (`Pareto-5C`) |
| `32,768` (`mbs=1, u=2`) | `15,914.2` | `21.20 GiB` | `+143.17%` vs Phase 0 baseline |
| **B06 Weighted Harmonic** | **`20,089.0`** | **`<= 25.46 GiB`** | **`~1.73B tok/day`** (`+67.87%` vs `11,967` pre-opt) |

---

## 5. DGX Spark (`sm_121a`, `131,072` Native Context) Multi-Engine Serving (`B05` `5.06B` Export)

Measured across `vLLM`, `llama.cpp`, and `SGLang` with 8-bit KV cache and uncapped generation:

| Engine | Quant / Mode | `BS=1` Decode (`tok/s`) | `BS=32` Agg (`tok/s`) | `llama-bench` / Notes |
|---|---|---:|---:|---|
| **`vLLM`** | NVFP4 `adaptive` | **`212.71–215.31`** | — | `fixed_3x`: `186.27` (`BS=32 = 1,102.1 tok/s`); FP8 `BS=32 = 1,134.9` |
| **`llama.cpp`** | `Q4_K_M` `adaptive` | **`203.78`** | **`470.56`** | `llama-bench`: **`258.4 tok/s`** (`MXFP4-merged`: `200.46` HTTP / `255.8` bench) |
| **`SGLang`** | NVFP4 `adaptive` | **`147.61`** | **`567.13`** | CUDA 13 conditional graph + `--mamba-radix-cache-strategy no_buffer` |

---

## 6. Quality Judge Throughput (`arvedo/nate-judge` `4.21B` SM_120 NVFP4, RTX 5060 Ti 16 GB)

Measured on `5,313` frozen evaluation docs (`5,944,803` tokens, `INFERENCE_PROFILE_5313_R2.json`) and live `allenai_pes2o` Phase 1 curation:

| Profile / Workload | Wall `tok/s` | Throughput / Day | Peak VRAM | Accuracy (`rho_all` / `pass_acc`) |
|---|---:|---:|---:|---|
| `exact` (`5,313` mixed docs) | `7,452.2` | `0.644 B/day` | `12.18 GB` | `0.8224` / `0.8582` (`0` contradictions) |
| `fused` (`5,313` mixed docs) | `8,867.4` | `0.766 B/day` | `12.18 GB` | `0.8225` / `0.8591` (`0` contradictions) |
| **`compile` (prod default, `5,313` mixed)** | **`11,273.4`** | **`0.974 B/day`** | **`12.17 GB`** | **`0.8233` / `0.8589`** (`0` contradictions) |
| **Live `allenai_pes2o` (`compile`)** | **`17,333` `scored_tok/s`** | — | `<= 12.17 GB` | Active `arvedo/nate-base-v3` Phase 1 stream |
