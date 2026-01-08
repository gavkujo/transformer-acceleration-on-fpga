# Milestone 6: Multi-Head Attention with On-Chip KV Cache

## What This Is

Autoregressive (token-by-token) multi-head attention with a persistent on-chip BRAM KV cache.

This is how transformers actually run during **inference/generation** — not as a batch over all tokens at once, but processing one new token per call while attending over all previously seen tokens.

## Key Difference from M4/M5

| | M4/M5 (Batch) | M6 (Autoregressive) |
|---|---|---|
| Mode | Prefill — full [32,32] Q/K/V at once | Generation — one [32] token per call |
| Cache | No cache, recomputes everything | K/V written to BRAM, reused every step |
| Causal mask | No (attends all-to-all) | Yes (token t attends only 0..t) |
| Use case | Encode full context once | Generate output tokens one by one |

## Architecture

```
Per-token call:

  Q_token [D_MODEL]  ──────────────────────────────── scores ──► softmax ──► Out [D_MODEL]
  K_token [D_MODEL]  ──► append to K_cache[t, :]  ──────┘                       ▲
  V_token [D_MODEL]  ──► append to V_cache[t, :]  ──────────────────────────────┘

  K_cache [MAX_SEQ × D_MODEL]  ← persistent BRAM (read + written each call)
  V_cache [MAX_SEQ × D_MODEL]  ← persistent BRAM (read + written each call)
  cache_len                    ← passed in by caller, incremented externally
```

4 heads processed sequentially. Each head: dot product between Q[1,8] and K_cache[t+1, 8], softmax over t+1 scores, weighted sum of V_cache.

## Results

### Accuracy (csim vs PyTorch causal attention)

| Metric | Value |
|---|---|
| Mismatches | **0 / 1024** |
| Max relative error | **0.05%** |
| Tolerance | 5% |

Tested across all 32 autoregressive steps (t=0..31), covering causal contexts of size 1 to 32.

### Synthesis (KR260, xck26-sfvc784-2LV-c, 10ns clock)

| Resource | Used | Available | % |
|---|---|---|---|
| BRAM_18K | 15 | 288 | 5.2% |
| DSP | 23 | 1248 | 1.8% |
| FF | 11,540 | 234,240 | 4.9% |
| LUT | 11,762 | 117,120 | 10.0% |

| Timing | Value |
|---|---|
| Latency min (t=0, 1 token) | **1,920 cycles** (19.2 µs) |
| Latency max (t=31, 32 tokens) | **4,736 cycles** (47.4 µs) |
| Estimated Fmax | **136.99 MHz** |

### Throughput Advantage over Batch

| | M4 Batch | M6 Per Token @t=31 |
|---|---|---|
| Cycles | 83,883 | **4,736** |
| Speedup | — | **17.7×** |

M6 never recomputes past attention — it appends one row and attends over the growing cache. Cost grows as O(t × D_HEAD) per step, not O(SEQ² × D_HEAD).

## Files

```
hls/
  src/
    kv_cache_attention.h    — config, types, function declaration
    kv_cache_attention.cpp  — implementation (append + multi-head attention)
  tb/
    kv_cache_attention_tb.cpp — simulates 32 autoregressive steps
models/
  generate_kvcache_vectors.py — PyTorch causal attention golden reference
  test_vectors_kvcache/       — Q/K/V INT8 inputs + float golden output
scripts/
  build_kvcache.sh            — [-csim] [-synth] [-all]
```

## Running

```bash
# Generate test vectors (first time only)
cd models && python3 generate_kvcache_vectors.py

# C-simulation (verify correctness)
cd ../.. && bash scripts/build_kvcache.sh -csim

# Synthesis (get resource/timing report)
bash scripts/build_kvcache.sh -synth
```

## BRAM Layout

Two persistent arrays, each `MAX_SEQ_LEN × D_MODEL = 32 × 32 = 1024` INT8 values:
- `K_cache`: 1 BRAM_18K (1024 × 8 bits = 8 Kbits → fits in one 18K block)
- `V_cache`: 1 BRAM_18K

Rest of BRAM is interface infrastructure (6× m_axi DMA controllers).

For larger deployments: `MAX_SEQ_LEN=512, D_MODEL=64` → 32 KB per cache → still only 16 BRAM_18K each.
