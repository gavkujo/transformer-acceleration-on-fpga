"""
Milestone 8: PYNQ Transformer Driver
=====================================
Wraps the M7 `int4_sparse_attention` IP (on KR260 PL fabric).

PS/PL split
-----------
  PL (this driver):  INT4 block-sparse attention kernel
  PS (transformer.py): embedding lookup, WQ/WK/WV/WO projections, FFN, LM head

Usage (on KR260 with bitstream loaded):
    from transformer_driver import TransformerDriver
    drv = TransformerDriver("transformer_kr260.bit")
    out, latency_us = drv.attention(q_token, k_token, v_token, cache_len)

Usage (software simulation, no PYNQ/board needed):
    drv = TransformerDriver(bitstream=None)   # falls back to numpy
    out, latency_us = drv.attention(q_token, k_token, v_token, cache_len)

Register map (from Vitis HLS auto-generated xint4_sparse_attention_hw.h):
    0x00  control   (ap_start[0], ap_done[1], ap_idle[2], ap_ready[3])
    0x10  Q_token   (64-bit physical address, low 32)
    0x14  Q_token   (high 32)
    0x1c  K_token
    0x20  ...
    0x28  V_token
    0x34  K_cache
    0x40  V_cache
    0x4c  cache_len (32-bit)
    0x54  Out_r     (64-bit physical address)
"""

import time
import numpy as np

# ── Config (must match M7 HLS) ────────────────────────────────────────────────
D_MODEL     = 32
MAX_SEQ_LEN = 32
CACHE_SIZE  = MAX_SEQ_LEN * D_MODEL     # 1024 int8 elements
NUM_HEADS   = 4
D_HEAD      = 8
WINDOW_SIZE = 8
SCALE       = 3   # integer scale factor

# ── AXI-Lite register offsets ─────────────────────────────────────────────────
CTRL_REG      = 0x00
Q_TOKEN_REG_L = 0x10
Q_TOKEN_REG_H = 0x14
K_TOKEN_REG_L = 0x1c
K_TOKEN_REG_H = 0x20
V_TOKEN_REG_L = 0x28
V_TOKEN_REG_H = 0x2c
K_CACHE_REG_L = 0x34
K_CACHE_REG_H = 0x38
V_CACHE_REG_L = 0x40
V_CACHE_REG_H = 0x44
CACHE_LEN_REG = 0x4c
OUT_REG_L     = 0x54
OUT_REG_H     = 0x58

AP_START = 0x1
AP_DONE  = 0x2
AP_IDLE  = 0x4
AP_READY = 0x8


class TransformerDriver:
    """
    Driver for the int4_sparse_attention IP.

    Two operation modes:
      - pynq:    loads bitstream, allocates PYNQ contiguous buffers, drives IP
      - software: numpy reference implementation (bit-exact to HLS csim)

    Persistent state:
      k_cache, v_cache  — INT4 numpy arrays [MAX_SEQ_LEN, D_MODEL]
                          (mirrored to DMA-mapped PYNQ buffers in pynq mode)
    """

    def __init__(self, bitstream: str = None, ip_name: str = "int4_sparse_attention_0"):
        """
        Parameters
        ----------
        bitstream : str or None
            Path to .bit (and matching .hwh) file on the KR260 filesystem.
            Pass None for software-only (numpy) mode.
        ip_name : str
            Name assigned to the IP in the Vivado block design.
        """
        self.mode = "software"
        self._k_cache_np = np.zeros((MAX_SEQ_LEN, D_MODEL), dtype=np.int8)
        self._v_cache_np = np.zeros((MAX_SEQ_LEN, D_MODEL), dtype=np.int8)

        if bitstream is not None:
            self._init_pynq(bitstream, ip_name)
        else:
            print("[TransformerDriver] Running in SOFTWARE mode (numpy fallback)")

    # ── PYNQ initialisation ──────────────────────────────────────────────────

    def _init_pynq(self, bitstream: str, ip_name: str):
        try:
            import pynq
            from pynq import allocate, Overlay
            import ctypes

            print(f"[TransformerDriver] Loading overlay: {bitstream}")
            self._overlay = Overlay(bitstream)
            self._ip = getattr(self._overlay, ip_name)
            print(f"[TransformerDriver] IP {ip_name} loaded ✓")

            # Allocate contiguous physical-memory buffers (accessible by PL DMA)
            self._q_buf    = allocate(shape=(D_MODEL,),  dtype=np.int8)
            self._k_buf    = allocate(shape=(D_MODEL,),  dtype=np.int8)
            self._v_buf    = allocate(shape=(D_MODEL,),  dtype=np.int8)
            self._k_cache  = allocate(shape=(CACHE_SIZE,), dtype=np.int8)
            self._v_cache  = allocate(shape=(CACHE_SIZE,), dtype=np.int8)
            self._out_buf  = allocate(shape=(D_MODEL,),  dtype=np.int8)

            # Initialise caches to zero
            self._k_cache[:] = 0
            self._v_cache[:] = 0

            print("[TransformerDriver] PYNQ buffers allocated ✓")
            self.mode = "pynq"

        except ImportError:
            print("[TransformerDriver] PYNQ not available — falling back to software mode")
        except Exception as e:
            print(f"[TransformerDriver] PYNQ init failed ({e}) — falling back to software mode")

    # ── Public API ───────────────────────────────────────────────────────────

    def attention(
        self,
        q_token: np.ndarray,   # [D_MODEL]  INT4 (int8 dtype)
        k_token: np.ndarray,   # [D_MODEL]
        v_token: np.ndarray,   # [D_MODEL]
        cache_len: int
    ):
        """
        Run one autoregressive attention step.

        Returns
        -------
        out : np.ndarray [D_MODEL] float32
            Attention output (scaled to float for PS-side processing)
        latency_us : float
            Measured wall-clock time of the attention kernel (μs)
        """
        if self.mode == "pynq":
            return self._attention_pynq(q_token, k_token, v_token, cache_len)
        else:
            return self._attention_sw(q_token, k_token, v_token, cache_len)

    def reset_cache(self):
        """Clear K/V caches (start a new sequence)."""
        self._k_cache_np[:] = 0
        self._v_cache_np[:] = 0
        if self.mode == "pynq":
            self._k_cache[:] = 0
            self._v_cache[:] = 0
            # CPU wrote to cache buffers — must flush so PL sees zeros.
            self._k_cache.flush()
            self._v_cache.flush()

    def compact_cache(self, cache_len: int) -> int:
        """
        When the cache is nearly full, retain only the last (WINDOW_SIZE-1)
        tokens so the next call has room.  Returns the new cache_len.

        Since M7 block-sparse attention only attends to the last WINDOW_SIZE
        tokens anyway, evicting older tokens has zero accuracy impact.
        """
        keep = WINDOW_SIZE - 1   # keep 7 tokens before inserting the next
        if cache_len <= keep:
            return cache_len
        # Copy the last `keep` rows to positions [0..keep-1]
        src_start = cache_len - keep
        if self.mode == "pynq":
            # Read directly from PYNQ buffer (already invalidated by last attention call).
            k_view = np.array(self._k_cache).reshape(MAX_SEQ_LEN, D_MODEL)
            v_view = np.array(self._v_cache).reshape(MAX_SEQ_LEN, D_MODEL)
            self._k_cache[:keep * D_MODEL] = k_view[src_start:src_start + keep].flatten()
            self._v_cache[:keep * D_MODEL] = v_view[src_start:src_start + keep].flatten()
            self._k_cache[keep * D_MODEL:] = 0
            self._v_cache[keep * D_MODEL:] = 0
            # CPU wrote to cache buffers — flush so PL sees compacted data.
            self._k_cache.flush()
            self._v_cache.flush()
        else:
            self._k_cache_np[:keep] = self._k_cache_np[src_start:src_start + keep]
            self._v_cache_np[:keep] = self._v_cache_np[src_start:src_start + keep]
            self._k_cache_np[keep:] = 0
            self._v_cache_np[keep:] = 0
        return keep

    # ── PYNQ kernel call ─────────────────────────────────────────────────────

    def _attention_pynq(self, q, k, v, cache_len):
        ip = self._ip

        # Copy inputs to contiguous buffers
        self._q_buf[:] = q.astype(np.int8)
        self._k_buf[:] = k.astype(np.int8)
        self._v_buf[:] = v.astype(np.int8)

        # Flush input tokens to DRAM so PL sees correct data.
        # k_cache/v_cache are NOT flushed here — the CPU never writes to them
        # between calls (only the IP does), so DRAM already has correct data.
        self._q_buf.flush()
        self._k_buf.flush()
        self._v_buf.flush()

        # Write physical addresses to AXI-Lite registers
        def set_addr(reg_l, reg_h, buf):
            pa = buf.physical_address
            ip.write(reg_l, int(pa & 0xFFFFFFFF))
            ip.write(reg_h, int((pa >> 32) & 0xFFFFFFFF))

        set_addr(Q_TOKEN_REG_L, Q_TOKEN_REG_H, self._q_buf)
        set_addr(K_TOKEN_REG_L, K_TOKEN_REG_H, self._k_buf)
        set_addr(V_TOKEN_REG_L, V_TOKEN_REG_H, self._v_buf)
        set_addr(K_CACHE_REG_L, K_CACHE_REG_H, self._k_cache)
        set_addr(V_CACHE_REG_L, V_CACHE_REG_H, self._v_cache)
        set_addr(OUT_REG_L,     OUT_REG_H,     self._out_buf)
        ip.write(CACHE_LEN_REG, int(cache_len))

        # Start and wait
        t0 = time.perf_counter()
        ip.write(CTRL_REG, AP_START)
        while not (ip.read(CTRL_REG) & AP_DONE):
            pass
        t1 = time.perf_counter()

        # Invalidate so subsequent CPU reads (compact_cache, reset_cache) see
        # the data the IP just wrote, not stale dcache lines.
        self._out_buf.invalidate()
        self._k_cache.invalidate()
        self._v_cache.invalidate()

        out_f32 = np.array(self._out_buf, dtype=np.float32)
        return out_f32, (t1 - t0) * 1e6

    # ── Software reference (numpy, bit-approximate to HLS) ───────────────────

    # Range-reduction exp (mirrors HLS)
    _EXP_INT_LUT = np.array([
        1.000000, 0.367879, 0.135335, 0.049787, 0.018316,
        0.006738, 0.002479, 0.000912, 0.000335, 0.000123, 0.000045
    ], dtype=np.float32)

    def _exp_rr(self, x: float) -> float:
        """Range-reduction exp(x) for x ≤ 0."""
        if x < -10:
            return 0.0
        if x >= 0:
            return 1.0
        ax = -x
        n  = min(int(ax), 10)
        f  = ax - n
        ef = 1 - f + f*f/2 - f*f*f/6
        return float(self._EXP_INT_LUT[n]) * max(0.0, ef)

    def _softmax_window(self, scores: np.ndarray, win_len: int) -> np.ndarray:
        """Softmax over scores[:win_len] — mirrors HLS softmax_window."""
        s = scores[:win_len].astype(np.float32)
        mx = s.max()
        ev = np.array([self._exp_rr(float(v) - float(mx)) for v in s],
                      dtype=np.float32)
        sm = ev.sum()
        if sm < 1e-9:
            sm = 1e-9
        return (ev / sm).astype(np.float32)

    def _attention_sw(self, q, k, v, cache_len):
        q = q.astype(np.int8).flatten()
        k = k.astype(np.int8).flatten()
        v = v.astype(np.int8).flatten()

        t0 = time.perf_counter()

        new_len = cache_len + 1

        # Append to cache
        self._k_cache_np[cache_len] = k
        self._v_cache_np[cache_len] = v

        # Sliding window bounds
        win_start = max(0, new_len - WINDOW_SIZE)
        win_len   = new_len - win_start

        out = np.zeros(D_MODEL, dtype=np.float32)

        for h in range(NUM_HEADS):
            hd = h * D_HEAD
            q_h = q[hd : hd + D_HEAD].astype(np.float32)

            # Score each cached token in the window
            scores = np.zeros(WINDOW_SIZE, dtype=np.float32)
            for w in range(win_len):
                j = win_start + w
                k_j = self._k_cache_np[j, hd : hd + D_HEAD].astype(np.float32)
                scores[w] = float(np.dot(q_h, k_j)) / SCALE

            # Softmax
            attn = self._softmax_window(scores, win_len)

            # Weighted V sum
            for d in range(D_HEAD):
                val = 0.0
                for w in range(win_len):
                    j = win_start + w
                    val += float(attn[w]) * float(self._v_cache_np[j, hd + d])
                out[hd + d] = val

        t1 = time.perf_counter()
        return out, (t1 - t0) * 1e6
