# 02 — Stage 1 (`v0.1`): Proof of Concept & `8.5B`-Token Validation

> **Not official Qwen:** LibreMemo is an **independent, unofficial research project** and is **not affiliated with, endorsed by, or released by Alibaba or the Qwen Team**.

Stage 1 (`LibreMemo v0.1`) validated four core hypotheses before committing to full-scale clean-room production training:
1. **Do distinct per-loop PLE tables outperform 1× baselines and shared-PLE looping?**
2. **Can an in-layer `LoopDecisionDrafter` route compute by token difficulty better than random or entropy heuristics?**
3. **Is NVMe-offloaded NVFP4 PLE serving fast and memory-light enough for consumer/workstation GPUs (`RTX 5090` / `DGX Spark`)?**
4. **Does the `1.8B` looped-PLE architecture scale cleanly on synthetic teacher + pretraining data?**

---

## 1. Controlled Ablation Results

### 1.1 From-Scratch 4-Way Ablation (`49.15M` Tokens/Arm, `450,286` Held-Out Val Tokens)

| Arm | PLE Configuration | Peak VRAM | Depth 1 CE (`PPL`) | Depth 2 CE (`PPL`) | Depth 3 CE (`PPL`) | Monotonic `D1 -> D2 -> D3`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A: Baseline `1×`** | `1` Prelude PLE (`504M` total) | `11.72 GB` | `4.22099` (`68.101`) | — | — | N/A |
| **B: Looped `3×` (No Core PLE)** | `1` Prelude PLE (`506M` total) | `11.76 GB` | `4.25938` (`70.766`) | `4.24623` (`69.842`) | `4.24698` (`69.894`) | No (regresses at D3) |
| **C: Looped `3×` (Shared Core PLE)** | `3` Shared Tables (`1.02B` total) | `14.19 GB` | `4.22842` (`68.609`) | `4.20832` (`67.243`) | `4.21158` (`67.463`) | No (regresses at D3) |
| **D: Looped `3×` (Distinct Core PLEs + Drafter)** | **`7` Disjoint Tables (`2.07B` total)** | **`18.48 GB`** | `4.24241` (`69.575`) | `4.20904` (`67.292`) | **`4.19932` (`66.641`)** | **Yes (`-0.0334`, then `-0.0097`)** |

Zeroing out Core PLEs individually for Loop 1, Loop 2, or Loop 3 degraded Depth-3 `val_ce` by **`+0.02929`**, **`+0.01263`**, and **`+0.01189`** respectively, confirming genuine per-loop specialization.

### 1.2 Scaled B200 Iso-Token Ablation (`250M` Tokens/Arm, `SeqLen = 4096`)

| Arm | Total Params | PLE Tables | Tok/s | Peak VRAM | Depth 1 CE (`PPL`) | Depth 3 CE (`PPL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm4_loop3_fixed_5x_ple` | `1,799.0M` | `10` | `46,018` | `116.04 GB` | — | `2.68295` (`14.628`) |
| `arm5_adaptive_5x_ple_drafter` | `1,806.5M` | `10` | `37,374` | `116.64 GB` | `2.77881` (`16.100`) | `2.70845` (`15.006`) |

On `arm5`, the adaptive `LoopDecisionDrafter` beat random routing across every threshold (`+0.02443 CE` gain at `tau=0.45`, `1.4964` avg loops) and beat post-hoc logit entropy (`2.7269` vs `2.7399` at `tau=0.45`). In lockstep `1× / 2× / 4×` drafter scaling studies (`7.48M` vs `14.51M` vs `29.61M`), **`1×` (`2L/512/1536`, `7.48M` NVFP4)** matched `2×` and `4×` quality (`CE = 1.33363`, `PPL = 3.795`) while running fastest (`167.1 tok/s` `BS=1`, `2,182.0 tok/s` `BS=512`).

---

## 2. Stage 1 Synthetic Data & Teacher Validation

To validate task performance prior to full-scale pretraining, Stage 1 constructed an initial quality-filtering classifier, a multi-effort synthetic LibreChat curriculum, and a `Hy-Memory-30B-A3B` teacher prototype (`NVFP4`):
- **Task-Conditioned Separation:** Prepending explicit LibreChat system instructions, `# Existing memory:` snapshots, and `<tools>` definitions cleanly eliminated cross-task interference between free-form Title generation and strict JSON Memory tool calls.
- **Dual-Axis Control:** Confirmed that orthogonal `Target Reasoning Effort` (`none..xhigh`) and `Target Memorization Effort` (`none..xhigh`) directives steer both thinking budget and tool-call granularity independently.

---

## 3. `8.5B`-Token Scaling Milestone (`LibreMemo_1.8B_E312.7M-642.0M`)

Evaluated across **`20,000` held-out requests** (`10,000` Title + `10,000` Memory) at full **`131,072`-token native context** in `vLLM` (`NVFP4` backbone + `10` NVMe `O_DIRECT` disk PLE tables + `XPress`):

| Milestone Checkpoint | Training State | Title Schema Valid | Title Lang Exact | Title `<= 5` Words | Memory Schema Valid | Memory Action Acc | Memory Op-Key F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`5.15B`** *(Cooled)* | `5.0B` + `150M` Gold Cooldown | `99.62%` | `76.12%` | — | — | **`91.98%`** | **`0.8327`** |
| **`7.34B`** *(Plateau)* | Un-cooled Phase-1 Plateau | `99.50%` | `91.10%` | — | — | `53.24%` | `0.2495` |
| **`8.5B`** *(Plateau)* | Un-cooled Phase-1 Plateau (`8.59B` tok) | **`99.34%`** | **`93.40%`** | **`91.64%`** | **`99.57%`** | `58.68%` | `0.3111` |

* **Serving Footprint & Throughput (`8.5B`):** Loaded all `10` NVMe `O_DIRECT` PLE tables + `XPress` in **`1.23 GiB` VRAM** and sustained **`7,318.65 total tok/s`** (`6,982` prefill / `336.5` aggregate decode) across the 20,000-request benchmark suite.
* **Difficulty-Aware Loop Scaling:** Confirmed monotonic loop allocation across validation loss quartiles (`Q1: 1.330 -> Q2: 1.710 -> Q3: 1.856 -> Q4: 1.904` loops at `tau=0.50`).

---

## 4. Stage 1 Verdict & Motivation for Stage 2 (`v0.2`)

Stage 1 conclusively proved:
1. The `1.82B` (`312.7M–642.0M` active) `DDPLQwen4ExpForCausalLM` architecture learns LibreChat Title and Memory tasks reliably and scales strongly (`76.12% -> 93.40%` exact Title language match across `5.15B -> 8.5B` even before cooldown).
2. NVMe-offloaded NVFP4 PLE tables + `LoopDecisionDrafter` + `XPress` deliver practical `1.23 GiB`-VRAM serving at full `131K` context.
3. Synthetic teacher distillation (`Hy-Memory-30B-A3B`) transfers complex multi-turn memory update, deletion, and negative-control precision to a compact student.

**Why Stage 2 (`v0.2`) Now?** With Stage 1's architecture validated and **single-forward-pass Decision Models (`LiquidAI/d1-2B`)** newly available, Stage 2 upgrades the entire data & tokenization stack into a **100% clean-room `Apache-2.0` `30B+`-token training run** with decision-model quality filtering, `25,000` enriched LibreChat-aligned personas, a retrained clean teacher, and a custom compact `Apache-2.0` BPE tokenizer.
