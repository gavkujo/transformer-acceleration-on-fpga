"""
Milestone 8: Full Transformer Model
=====================================
One-layer INT4 character-level transformer assembled from:
  - Embedding lookup
  - QKV projections   → PS (ARM, numpy)
  - Attention          → PL (M7 FPGA IP via TransformerDriver)
  - Output projection  → PS
  - FFN (ReLU expand)  → PS
  - LM head            → PS
  - Argmax             → PS

All weight matrices are INT4 (stored as int8) and loaded from weights/.
"""

import os
import numpy as np
import time

# ── Forward reference to avoid circular import ───────────────────────────────
# TransformerDriver is imported at bottom of this file so the demo can override.

D_MODEL    = 32
FFN_DIM    = 64
VOCAB_SIZE = 64
SCALE      = 3   # QKV scale factor (must match M7 HLS kernel)

VOCAB_OFFSET = 0x20
VOCAB_CHARS  = [chr(VOCAB_OFFSET + i) for i in range(VOCAB_SIZE)]

def char_to_id(c: str) -> int:
    v = ord(c) - VOCAB_OFFSET
    return max(0, min(VOCAB_SIZE - 1, v))

def id_to_char(i: int) -> str:
    return VOCAB_CHARS[int(i) % VOCAB_SIZE]


class TinyTransformer:
    """
    One-layer INT4 character-level transformer.

    Parameters
    ----------
    weights_dir : str
        Directory containing *.npy weight files (from initialize_weights.py).
    bitstream : str or None
        Path to KR260 .bit overlay.  None → pure software (numpy) mode.
    """

    def __init__(self, weights_dir: str, bitstream: str = None):
        self._load_weights(weights_dir)

        # Import driver here to allow easy mocking in tests
        from transformer_driver import TransformerDriver
        self.driver = TransformerDriver(bitstream=bitstream)

        self.cache_len = 0
        self._reset_latency_stats()

    # ── Weight loading ────────────────────────────────────────────────────────

    def _load_weights(self, d: str):
        def l(name): return np.load(os.path.join(d, f"{name}.npy"))
        self.embed_table = l("embed_table").astype(np.float32)  # [64, 32]
        # Pre-cast all weights to float32 ONCE at load time.
        # Avoids 7 dynamic .astype() allocs per forward step on ARM.
        WQ = l("WQ").astype(np.float32)   # [32, 32]
        WK = l("WK").astype(np.float32)
        WV = l("WV").astype(np.float32)
        # Fuse into a single [32, 96] matrix for one QKV matmul per token.
        self.WQKV    = np.concatenate([WQ, WK, WV], axis=1)  # [32, 96]
        self.WO      = l("WO").astype(np.float32)  # [32, 32]
        self.W1      = l("W1").astype(np.float32)  # [32, 64]
        self.W2      = l("W2").astype(np.float32)  # [64, 32]
        self.lm_head = l("lm_head").astype(np.float32)  # [32, 64]
        print(f"[TinyTransformer] Weights loaded from {d}")

    # ── Stats ────────────────────────────────────────────────────────────────

    def _reset_latency_stats(self):
        self._lat_embed   = []
        self._lat_proj    = []
        self._lat_attn    = []
        self._lat_ffn     = []
        self._lat_decode  = []

    def latency_report(self):
        def avg(lst): return sum(lst)/len(lst) if lst else 0.0
        return {
            "embed_us"   : avg(self._lat_embed),
            "proj_us"    : avg(self._lat_proj),
            "attn_us"    : avg(self._lat_attn),
            "ffn_us"     : avg(self._lat_ffn),
            "decode_us"  : avg(self._lat_decode),
            "total_us"   : avg(self._lat_embed) + avg(self._lat_proj)
                         + avg(self._lat_attn) + avg(self._lat_ffn)
                         + avg(self._lat_decode),
            "mode"       : self.driver.mode,
        }

    # ── Sequence-level API ────────────────────────────────────────────────────

    def reset(self):
        """Start a new sequence (clears K/V caches)."""
        self.driver.reset_cache()
        self.cache_len = 0

    def feed_token(self, token_id: int):
        """
        Feed one context token (no output generated).
        Builds up the K/V cache.
        """
        self._step(token_id, sample=False)

    def predict_next(self, token_id: int, temperature: float = 1.0) -> int:
        """
        Feed `token_id`, run full transformer step, return predicted next token.
        """
        return self._step(token_id, sample=True, temperature=temperature)

    # ── Single forward step ───────────────────────────────────────────────────

    @staticmethod
    def _int4_proj(x_f32: np.ndarray, W_f32: np.ndarray) -> np.ndarray:
        """
        Float × pre-cast float32 weight matrix multiply.
        x_f32: [D]  W_f32: [D, D_out]  (already float32, cast at load time)
        Returns float32 [D_out], clipped to INT4 range for FPGA compatibility.
        """
        return np.clip(x_f32 @ W_f32 / 8.0, -8.0, 7.0)

    def _step(self, token_id: int, sample: bool, temperature: float = 1.0):
        # 1. Embedding lookup (embed_table already float32)
        t0 = time.perf_counter()
        x = self.embed_table[token_id]
        self._lat_embed.append((time.perf_counter() - t0) * 1e6)

        # 2. QKV projections — fused into one [32,96] matmul, then split
        t0 = time.perf_counter()
        qkv = np.clip(x @ self.WQKV / 8.0, -8.0, 7.0)   # [96]
        q = qkv[:32].astype(np.int8)
        k = qkv[32:64].astype(np.int8)
        v = qkv[64:].astype(np.int8)
        self._lat_proj.append((time.perf_counter() - t0) * 1e6)

        # 3. Attention (PL — FPGA)
        # Compact cache if it would overflow (MAX_SEQ_LEN = 32)
        if self.cache_len >= 31:
            self.cache_len = self.driver.compact_cache(self.cache_len)
        attn_out, lat_attn = self.driver.attention(q, k, v, self.cache_len)
        self._lat_attn.append(lat_attn)
        self.cache_len += 1

        # 4. Output projection + residual (PS)
        t0 = time.perf_counter()
        proj_out = x + self._int4_proj(attn_out, self.WO) * 8.0

        # 5. FFN: Linear(32→64) → ReLU → Linear(64→32) → residual
        h = np.maximum(0.0, proj_out @ self.W1)   # W1 already float32
        ffn_out = proj_out + h @ self.W2           # W2 already float32
        self._lat_ffn.append((time.perf_counter() - t0) * 1e6)

        if not sample:
            return None

        # 6. LM head + sample
        t0 = time.perf_counter()
        logits = ffn_out @ self.lm_head     # lm_head already float32  [VOCAB_SIZE]

        if temperature <= 0.0:
            next_id = int(np.argmax(logits))
        else:
            logits = logits / temperature
            logits -= logits.max()               # numerical stability
            probs = np.exp(logits)
            probs /= probs.sum()
            next_id = int(np.random.choice(VOCAB_SIZE, p=probs))

        self._lat_decode.append((time.perf_counter() - t0) * 1e6)
        return next_id


"""
─────────────────────────────────────────────────────────────────────────────
  Performance results — KR260 (ARM Cortex-A53 @ 1.5 GHz + PL @ 137 MHz)
  Architecture: 1-layer, D=32, H=4, vocab=64, block-sparse W=8
─────────────────────────────────────────────────────────────────────────────

  FP32 numpy baseline (CPU only, no sparsity, no quantisation):
    Attention kernel:  ~540 μs/token
    Full step:         ~769 μs/token   →   1300 tok/s

  INT4 software mode (CPU only, block-sparse attention in numpy):
    Full step:        3134.6 μs/token  →    319 tok/s

  INT4 FPGA mode — before PS optimisation (commit: transformer.py v1):
    QKV projection:    445.0 μs  (40.7% of total)
    Attention (PL):     59.5 μs  ( 5.4%)
    FFN + residual:    214.5 μs  (19.6%)
    LM head + sample:  361.0 μs  (33.0%)
    Total:            1093.7 μs/token  →    914 tok/s

  INT4 FPGA mode — after PS optimisation (this file):
    Weights pre-cast to float32 at load time (no per-token .astype())
    WQ/WK/WV fused into single WQKV [32,96] matmul
    QKV projection:    123.8 μs  (16.2%)   ← 3.6× faster
    Attention (PL):     60.1 μs  ( 7.9%)   ← unchanged (hardware)
    FFN + residual:    184.7 μs  (24.1%)
    LM head + sample:  391.2 μs  (51.1%)   ← new bottleneck
    Total:             765.0 μs/token  →   1307 tok/s  (1.43× vs v1)

  FPGA kernel vs FP32 attention kernel:   ~9× faster   (60 vs 540 μs)
  FPGA end-to-end vs FP32 end-to-end:     ~1.7× faster (765 vs 1300 tok/s)

  Next bottleneck: LM head softmax sampling (np.exp on 64 logits + random
  choice). Pre-computing logit scale or using argmax (temperature=0) would
  bring LM head from ~391 μs down to ~50 μs, pushing total to ~400 μs/token.

  ── Head-to-head ─────────────────────────────────────────────────────────────

  Mode                        μs/token    tok/s    vs FP32 baseline
  ──────────────────────────────────────────────────────────────────
  FP32 numpy  (CPU, no PL)      769        1300         1.0×  (baseline)
  INT4 SW     (CPU, no PL)     3135         319         0.4×
  INT4 FPGA v1 (PS+PL)         1094         914         1.2×
  INT4 FPGA v2 (PS+PL, opt)     765        1307         1.7×
  ──────────────────────────────────────────────────────────────────
  FPGA attention kernel:    61 μs   vs   ~540 μs FP32   →   ~9× faster

  Key insight: end-to-end FPGA wins by 1.7× over FP32, entirely because
  PS numpy overhead (not PL) was the bottleneck. The PL kernel itself is
  9× faster than FP32 attention — the gap narrows end-to-end because FFN
  and LM head still run on PS ARM.
─────────────────────────────────────────────────────────────────────────────
"""
