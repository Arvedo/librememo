# 01 — Architecture & NVMe-Offloaded Looped PLE Design

> **Not official Qwen:** LibreMemo is an **independent, unofficial research project** built atop the Apache-2.0 `Qwen4Exp` architecture (`GatedDeltaNet`, `QSA`, `mHC` HyperConnections, `PLE`) open-sourced by the Qwen Team and Hugging Face.

---

## 1. The Agentic Coprocessor Bottleneck

In production **LibreChat** deployments, system prompts carrying developer instructions, Model Context Protocol (`MCP`) JSON tool schemas, and retrieved user memories routinely reach **`14,000–32,000+` tokens** before two lightweight background tasks execute:
1. **Sidebar Title Generation:** Distilling a conversation into a `<= 5`-word headline in the user's language (`completion` or structured JSON).
2. **Persistent User Memory Management:** Inspecting `# Existing memory:` + recent message windows and emitting exact `set_memory(key, value)` / `delete_memory(key)` calls (or intentionally emitting zero calls when nothing durable was shared), governed by orthogonal `reasoning_effort` and `memorization_effort` controls.

Running a frontier model on every housekeeping turn wastes KV-cache capacity and latency, while small `250M–500M` dense models struggle to retain broad multilingual knowledge alongside strict JSON schema precision. **LibreMemo** resolves this by decoupling **parameter capacity** (NVMe-offloaded `0-FLOP` Per-Layer Embeddings) from **per-token compute** (weight-shared looped Core + adaptive token-level halting).

---

## 2. `DDPLQwen4ExpForCausalLM` (`LibreMemo_1.8B_E312.7M-642.0M`)

Our flagship architecture (**Decision-Driven Looped PLE `Qwen4Exp`**) partitions a compact physical backbone into three regions:

- **Prelude (`4` Layers):** Hybrid `3:1` `GatedDeltaNet` (linear-time state-space attention) + `QSA` (Query-Sparse Attention, `131,072`-token native context) with `4`-stream `mHC` HyperConnections and Prelude PLE tables (`L0`, `L1`).
- **Weight-Shared Looped Core (`12` Layers, executed `1×`, `2×`, or `3×` per token):** Yields `20`, `32`, or `44` logical layers (`E = 312.7M` to `642.0M` effective active compute parameters per token, including the `11.75M` `r=64` Loop-3 NVFP4 LoRA on `attn_shared_mlp`) while keeping unique active backbone weights compact (`~343.9M` in VRAM).
- **Postlude (`4` Layers) + Tied LM Head (`65,536` vocab):** Final refinement and vocabulary projection.

```mermaid
flowchart TD
    IN["Input Tokens (up to 131K ctx)"] --> EMB["Token Embedding + 4-Stream mHC Expand"]
    EMB --> PRE["Prelude (4L: 3:1 GDN + QSA, Prelude PLEs)"]
    PRE --> SNAP["Snapshot Core KV / GDN / Conv State (last_loop 1x Cache)"]
    SNAP --> REINJ["Dory Re-entry Gate (r >= 1): (1-g)*h + g*h_core_in + loop_emb[r-1]"]
    REINJ --> CORE["Looped Core (12L Weight-Shared Hybrid GDN + QSA)"]
    DISK["NVMe DiskPLEStore (NVFP4 O_DIRECT / mmap + 1% Zipf RAM Cache)"] -->|Loop r = 0,1,2 distinct prime-hashed table| CORE
    CORE --> TAPS["Tap Core Hidden States + Pass Delta"]
    TAPS --> DRFT["In-Layer LoopDecisionDrafter (2L, 7.48M NVFP4)"]
    DRFT --> GATE{"p_continue >= tau AND r < 2?"}
    GATE -->|Yes: Loop Again| REINJ
    GATE -->|No: Commit & Exit| POST["Postlude (4L) + Tied LM Head"]
    POST --> SPEC["Optional XPress Speculative Verification (K=6 Jacobi, 15 Draft Tokens)"]
```

---

## 3. Core Architectural Innovations

### 3.1 Disjoint Per-Loop Per-Layer Embeddings (`10` Unique NVFP4 Tables)
Standard looped transformers reuse identical weights on every pass, causing capacity saturation or regression at Loop 3. LibreMemo feeds **distinct, prime-hashed $n$-gram PLE tables** on every Core loop pass (`10` tables total across Prelude + Core banks = `1.47B+` PLE parameters, **`0` MatMul FLOPs**).
- Strictly isolated at document boundaries (`eos_token_id` resets the $n$-gram hash window).
- Stored on NVMe in bit-exact **E2M1 `NVFP4`** (`32 bytes/row` aligned to `4,096 B` headers) and fetched via coalesced `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` `pread` calls (`1.23 GiB` total VRAM footprint during live serving).
- Paired with a tiny **1% Zipf hot-row RAM cache**, achieving a **`76.46%` row hit rate** on real text and collapsing 7-table decode lookup overhead to `~2.13 ms/tok` (`p50 = 0.184 ms`).

### 3.2 Dory Re-Entry Gate & `LoopedHybridCache`
To prevent drift across recurrent passes while supporting variable exit depths token by token:
- **Gated Input Reinjection:** Blends the previous Core output $h_{\text{cur}}$ with the Prelude anchor $h_{\text{core\_in}}$ via a low-rank (`128`-dim) sigmoid gate plus learned per-loop embeddings $e_{\text{loop}}^{(r-1)}$.
- **`last_loop` 1× Cache Commit:** Maintains exact `1×` KV/GDN/Conv state per layer by snapshotting Core states on entry and committing the token's final exit pass, allowing adjacent tokens in a sequence to take `1`, `2`, or `3` loops cleanly without cache desynchronization.

### 3.3 In-Layer `LoopDecisionDrafter` (`7.48M` NVFP4)
Rather than running the Postlude and full `65K`-vocab LM head to measure entropy after every pass, a compact `2`-layer (`d=512`, FFN `1536`, `7.48M` params) **`LoopDecisionDrafter`** taps internal Core states + pass delta (`h_out - h_in`) *before* the Postlude:
- Predicts both halting probability $p_{\text{continue}}$ and expected loss reduction $\hat{\Delta}_r$.
- Quantizes cleanly to W4A4 `NVFP4` with **`99.29%–99.58%` threshold agreement** vs. BF16 (`mean abs prob diff 0.0037–0.0043`) and strict request-boundary masking (`query_start_loc` + `searchsorted`) for `0.0` cross-request leakage under batched vLLM serving.

### 3.4 `XPress` (`K=6` Jacobi, `15`-Token) Speculative Decoding
For latency-sensitive `B=1` and mid-concurrency LibreChat serving, an aligned `XPress` speculative draft head taps `4` hidden-state layers `(3, 15, 30, 43)` spanning Prelude, Core Loop 0, Core Loop 2, and Postlude to draft `15` tokens per step inside a circular `QSAKeyStateCache` (`capacity = 32`), verifying against the NVFP4 target in `vLLM`.
