#!/usr/bin/env python3
"""
Analyze softmax approximation experiment results
Extracts metrics from C simulation logs and generates comparison table
"""

import re
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class ExperimentResult:
    name: str
    max_abs_error: Optional[float] = None
    max_rel_error: Optional[float] = None
    latency_cycles: Optional[int] = None
    softmax_cycles: Optional[int] = None
    passed: bool = False
    error_msg: Optional[str] = None

def parse_log(log_path: Path) -> ExperimentResult:
    """Parse C simulation log to extract metrics"""
    exp_name = log_path.stem.replace('_csim', '')
    result = ExperimentResult(name=exp_name)
    
    if not log_path.exists():
        result.error_msg = "Log file not found"
        return result
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Extract max absolute error
    match = re.search(r'Max absolute diff:\s*([\d.]+)', content)
    if match:
        result.max_abs_error = float(match.group(1))
    
    # Extract max relative error
    match = re.search(r'Max relative error:\s*([\d.]+)%', content)
    if match:
        result.max_rel_error = float(match.group(1))
    
    # Check if passed
    result.passed = 'PASS' in content and 'CSim done with 0 errors' in content
    
    # Extract latency (from synthesis report if available)
    match = re.search(r'attention.*?(\d+)\s+\|\s+[\d.e+]+\s+\|', content)
    if match:
        result.latency_cycles = int(match.group(1))
    
    # Check for failure
    if 'FAIL' in content or 'FAILED' in content:
        result.passed = False
        # Try to extract error message
        match = re.search(r'(ERROR:.*)', content)
        if match:
            result.error_msg = match.group(1)[:100]
    
    return result

def generate_comparison_table(results: list[ExperimentResult]) -> str:
    """Generate markdown comparison table"""
    
    md = "# Softmax Approximation Experiment Results\n\n"
    md += f"**Date:** {Path('results').stat().st_mtime if Path('results').exists() else 'N/A'}\n\n"
    
    md += "## Summary Table\n\n"
    md += "| Experiment | Status | Max Error | Rel Error % | Notes |\n"
    md += "|------------|--------|-----------|-------------|-------|\n"
    
    for r in results:
        status = "✅ PASS" if r.passed else "❌ FAIL"
        max_err = f"{r.max_abs_error:.4f}" if r.max_abs_error else "N/A"
        rel_err = f"{r.max_rel_error:.2f}%" if r.max_rel_error else "N/A"
        notes = r.error_msg if r.error_msg else "-"
        
        md += f"| {r.name} | {status} | {max_err} | {rel_err} | {notes} |\n"
    
    md += "\n## Detailed Analysis\n\n"
    
    # Find best accuracy
    valid_results = [r for r in results if r.passed and r.max_rel_error]
    if valid_results:
        best_accuracy = min(valid_results, key=lambda x: x.max_rel_error)
        md += f"### 🏆 Best Accuracy\n"
        md += f"- **{best_accuracy.name}**: {best_accuracy.max_rel_error:.2f}% error\n\n"
    
    md += "### Experiment Details\n\n"
    
    for r in results:
        md += f"#### {r.name}\n"
        if r.passed:
            md += f"- **Status:** ✅ PASS\n"
            md += f"- **Max absolute error:** {r.max_abs_error:.6f}\n"
            md += f"- **Max relative error:** {r.max_rel_error:.3f}%\n"
            if r.latency_cycles:
                md += f"- **Total latency:** {r.latency_cycles:,} cycles\n"
        else:
            md += f"- **Status:** ❌ FAIL\n"
            if r.error_msg:
                md += f"- **Error:** {r.error_msg}\n"
        md += "\n"
    
    md += "## Recommendations\n\n"
    md += "### Use Case: Highest Accuracy Required\n"
    if valid_results:
        best = min(valid_results, key=lambda x: x.max_rel_error)
        md += f"**Recommended:** `{best.name}` ({best.max_rel_error:.2f}% error)\n\n"
    
    md += "### Use Case: Lowest Latency Required\n"
    baseline = next((r for r in results if r.name == 'baseline_taylor2'), None)
    if baseline and baseline.passed:
        md += f"**Recommended:** `baseline_taylor2` (simple, fast)\n\n"
    
    md += "### Use Case: Balanced Performance\n"
    taylor3 = next((r for r in results if r.name == 'taylor3_order'), None)
    if taylor3 and taylor3.passed:
        md += f"**Recommended:** `taylor3_order` or `reciprocal_opt`\n\n"
    
    return md

def main():
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    results = []
    for log_file in sorted(results_dir.glob('*_csim.log')):
        result = parse_log(log_file)
        results.append(result)
        print(f"Parsed: {result.name} - {'PASS' if result.passed else 'FAIL'}")
    
    if not results:
        print("No results found to analyze")
        return
    
    # Generate comparison report
    comparison_md = generate_comparison_table(results)
    
    output_path = results_dir / 'COMPARISON.md'
    with open(output_path, 'w') as f:
        f.write(comparison_md)
    
    print(f"\n✓ Analysis complete: {output_path}")
    
    # Print summary to console
    print("\n" + "="*60)
    print("QUICK SUMMARY")
    print("="*60)
    for r in results:
        status = "✅" if r.passed else "❌"
        err_str = f"{r.max_rel_error:.2f}%" if r.max_rel_error else "N/A"
        print(f"{status} {r.name:25s} Error: {err_str:>8s}")

if __name__ == '__main__':
    main()
