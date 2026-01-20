#!/usr/bin/env python3
"""
Milestone 8: Character-Level Language Model Demo
==================================================
Runs the full INT4 transformer pipeline on KR260 (or in software mode).

Demo scenario
─────────────
The model completes short prompts, token by token, using autoregressive
generation.  At each step:
  1. Embed token (PS)
  2. Project to Q, K, V  (PS — ARM matmul, INT4 weights)
  3. Block-sparse attention (PL — M7 FPGA IP or numpy fallback)
  4. Output projection + FFN  (PS)
  5. LM head → sample next character  (PS)

Usage
─────
  # On KR260 with bitstream:
  python character_lm_demo.py --bitstream transformer_kr260.bit

  # Software mode (development / testing, no board needed):
  python character_lm_demo.py

  # Custom prompt + length:
  python character_lm_demo.py --prompt "THE FPGA IS" --length 64

  # Greedy decoding (temperature=0):
  python character_lm_demo.py --temperature 0

Notes
─────
  Weights are randomly initialized (deterministic seed=42) with a small
  bigram bias baked into the LM head.  This produces vaguely character-
  frequency-correct text without real training — the purpose is to
  demonstrate the full pipeline, not to produce coherent English.

  On KR260, attention runs in PL at 137 MHz.  PS handles projections and
  FFN.  Measured latency breakdown is printed after each run.
"""

import os
import sys
import time
import argparse
import subprocess
import numpy as np

# ── Add host/ to import path ─────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# ── Import project modules ───────────────────────────────────────────────────
from transformer import TinyTransformer, char_to_id, id_to_char, VOCAB_CHARS

# ── Default paths ─────────────────────────────────────────────────────────────
# On the dev machine weights live at ../models/weights; on the board they're
# copied flat next to the script as ./weights — pick whichever exists.
_dev_weights  = os.path.join(SCRIPT_DIR, "..", "models", "weights")
_board_weights = os.path.join(SCRIPT_DIR, "weights")
DEFAULT_WEIGHTS = _dev_weights if os.path.isdir(_dev_weights) else _board_weights
DEFAULT_BIT     = None   # no bitstream = software mode

# ═════════════════════════════════════════════════════════════════════════════
# Argument parsing
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="M8: Tiny Transformer character demo")
    p.add_argument("--bitstream",   default=DEFAULT_BIT,
                   help="Path to .bit overlay (omit for software mode)")
    p.add_argument("--weights",     default=DEFAULT_WEIGHTS,
                   help="Directory containing *.npy weight files")
    p.add_argument("--prompt",      default="THE FPGA IS",
                   help="Context prompt (uppercase recommended, max 32 chars)")
    p.add_argument("--length",      type=int, default=80,
                   help="Number of characters to generate")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="Sampling temperature (0 = greedy)")
    p.add_argument("--bench",       action="store_true",
                   help="Run extra benchmark pass (100 tokens, report stats)")
    return p.parse_args()

# ═════════════════════════════════════════════════════════════════════════════
# Weight bootstrap
# ═════════════════════════════════════════════════════════════════════════════

def ensure_weights(weights_dir: str):
    marker = os.path.join(weights_dir, "embed_table.npy")
    if os.path.exists(marker):
        return
    print("Weights not found — generating...")
    gen_script = os.path.join(SCRIPT_DIR, "..", "models", "initialize_weights.py")
    python_exe = sys.executable
    subprocess.run([python_exe, gen_script], check=True)
    if not os.path.exists(marker):
        print("ERROR: Weight generation failed")
        sys.exit(1)
    print("Weights generated ✓\n")

# ═════════════════════════════════════════════════════════════════════════════
# Board info helper (KR260)
# ═════════════════════════════════════════════════════════════════════════════

def board_info():
    """Try to read KR260 board temperature and DDR bandwidth."""
    info = {}
    try:
        with open("/sys/bus/platform/drivers/ina2xx/ina260-u14/power1_input") as f:
            info["power_mw"] = int(f.read().strip()) / 1000.0
    except Exception:
        info["power_mw"] = None
    try:
        result = subprocess.run(
            ["cat", "/sys/class/hwmon/hwmon0/temp1_input"],
            capture_output=True, text=True, timeout=1
        )
        if result.returncode == 0:
            info["temp_c"] = int(result.stdout.strip()) / 1000.0
    except Exception:
        info["temp_c"] = None
    return info

# ═════════════════════════════════════════════════════════════════════════════
# Latency to bar chart
# ═════════════════════════════════════════════════════════════════════════════

def print_latency_bar(report: dict):
    stages = [
        ("embed",  report["embed_us"],  "Embedding lookup"),
        ("proj",   report["proj_us"],   "QKV projection  (PS ARM)"),
        ("attn",   report["attn_us"],   "Attention        (PL FPGA)"),
        ("ffn",    report["ffn_us"],    "FFN + residual  (PS ARM)"),
        ("decode", report["decode_us"], "LM head + sample (PS ARM)"),
    ]
    total = report["total_us"]
    BAR_WIDTH = 30

    print("\n  ──────────────────────────────────────────────────────")
    print("  Stage                        │  μs    │ share │ bar")
    print("  ──────────────────────────────────────────────────────")
    for _, us, label in stages:
        frac = us / total if total > 0 else 0
        bar  = "█" * int(frac * BAR_WIDTH)
        print(f"  {label:30s} │{us:6.1f}  │{frac*100:5.1f}% │ {bar}")
    print("  ──────────────────────────────────────────────────────")
    print(f"  {'Total per token':30s} │{total:6.1f}  │  100% │")
    print(f"  Throughput: {1e6/total:.0f} tokens/s" if total > 0 else "")
    print(f"  Mode: {report['mode'].upper()}")
    print("  ──────────────────────────────────────────────────────\n")

# ═════════════════════════════════════════════════════════════════════════════
# Main demo
# ═════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    np.random.seed(42)   # reproducible sampling

    ensure_weights(args.weights)

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   M8: Tiny Transformer — Character-Level LM Demo         ║")
    print("║   INT4 quantisation + Block-Sparse Attention (W=8)       ║")
    print("║   Using M7 FPGA kernel on AMD Xilinx KR260               ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # ── Load model ───────────────────────────────────────────────────────────
    model = TinyTransformer(
        weights_dir=args.weights,
        bitstream=args.bitstream
    )
    print(f"  Mode        : {model.driver.mode.upper()}")
    print(f"  Architecture: 1-layer, D={32}, H={4}, W={8}, vocab={64}")
    print(f"  Prompt      : \"{args.prompt}\"")
    print(f"  Generate    : {args.length} characters")
    print(f"  Temperature : {args.temperature}")
    print()

    # ── Detect board info ─────────────────────────────────────────────────────
    bi = board_info()
    if bi.get("power_mw") is not None:
        print(f"  Board power : {bi['power_mw']:.1f} W")
    if bi.get("temp_c") is not None:
        print(f"  Die temp    : {bi['temp_c']:.1f} °C")
    print()

    # ── Feed prompt ───────────────────────────────────────────────────────────
    prompt = args.prompt.upper()[:32]
    prompt_ids = [char_to_id(c) for c in prompt]

    model.reset()
    print(f"  Feeding {len(prompt_ids)} prompt tokens...", end=" ", flush=True)
    context_start = time.perf_counter()
    for tid in prompt_ids[:-1]:
        model.feed_token(tid)
    context_time = (time.perf_counter() - context_start) * 1000
    print(f"done  ({context_time:.1f} ms)")

    # ── Generate ──────────────────────────────────────────────────────────────
    model._reset_latency_stats()   # reset stats for generation phase only

    generated = list(prompt)
    current_id = prompt_ids[-1]

    print()
    print("  [OUTPUT]")
    print("  " + "─" * 64)
    print("  ", end="", flush=True)

    # Print prompt in dim colour (ANSI)
    print(f"\033[2m{prompt[:-1]}\033[0m", end="", flush=True)

    gen_start = time.perf_counter()
    for step in range(args.length):
        next_id = model.predict_next(current_id, temperature=args.temperature)
        c = id_to_char(next_id)
        generated.append(c)
        current_id = next_id

        # Print generated character
        print(c, end="", flush=True)

        # Soft line-wrap at 64 chars
        if (len(prompt) - 1 + step + 1) % 64 == 0:
            print("\n  ", end="", flush=True)

    gen_time = (time.perf_counter() - gen_start) * 1000

    print()
    print("  " + "─" * 64)
    print()
    print(f"  Generated {args.length} chars in {gen_time:.1f} ms")
    print(f"  Throughput: {args.length / (gen_time/1000):.1f} chars/sec")
    print()

    # ── Latency breakdown ─────────────────────────────────────────────────────
    report = model.latency_report()
    print("  ┌─ Per-token latency breakdown (averaged over generation) ┐")
    print_latency_bar(report)

    # ── Resource efficiency (vs hypothetical software baseline) ──────────────
    if model.driver.mode == "pynq":
        attn_us = report["attn_us"]
        print(f"  FPGA attention latency:  {attn_us:.2f} μs")
        print(f"  @ 137 MHz, 8×8 window")
        print(f"  Estimated cycles:       {attn_us * 137:.0f}  (expected 676–1444)")
        if bi.get("power_mw") is not None:
            gops = (2 * 8 * 8 * 4 * 2) / (attn_us * 1e-6)  # ops=1024 per token
            print(f"  GOPS:                   {gops/1e9:.3f}")
            print(f"  GOPS/W:                 {gops/1e9 / (bi['power_mw']/1000):.2f}")
    else:
        attn_us = report["attn_us"]
        # Compare to expected FPGA time (from M7 synthesis, max token t=31)
        fpga_us = 1444 / 136.99   # max latency in μs
        speedup = attn_us / fpga_us if fpga_us > 0 else 0
        print(f"  Software attention:      {attn_us:.2f} μs/token")
        print(f"  Expected FPGA (M7):      {fpga_us:.2f} μs/token  (1444 cycles @ 137 MHz)")
        print(f"  Projected FPGA speedup:  {speedup:.1f}×")
        print()
        print("  Run on KR260 with --bitstream for real hardware timing.")

    # ── Optional benchmark ────────────────────────────────────────────────────
    if args.bench:
        print("\n  ─── Benchmark: 100-token throughput ───")
        model.reset()
        model._reset_latency_stats()
        t_bench = time.perf_counter()
        for i in range(100):
            model.predict_next(i % 64)
        bench_ms = (time.perf_counter() - t_bench) * 1000
        print(f"  100 tokens in {bench_ms:.1f} ms")
        print(f"  Throughput: {100 / (bench_ms/1000):.1f} tok/s")
        print_latency_bar(model.latency_report())

    print()
    print("  Done.  Pipeline: embed → QKV(PS) → attn(PL) → FFN(PS) → decode(PS)")
    print()


if __name__ == "__main__":
    main()
