# Milestone 1: Environment Setup

## Goal
Verify that Vitis HLS works correctly with the KV260 target board by synthesizing a simple adder.

## Status
✅ Directory structure created  
✅ Adder implementation complete  
✅ Testbench created  
✅ TCL build script ready  

## Target Board
- **Board Name:** AMD Xilinx Kria KV260/KR260
- **Board ID:** xck26-sfvc784-2LV-c
- **Clock Target:** 100 MHz (10ns period)

**Alternative:** PYNQ-Z1 (xc7z020clg400-1) - Change `part` in TCL script

## Project Structure
```
milestone1_setup/
├── hls/
│   └── adder/
│       ├── src/
│       │   ├── adder.cpp       # Simple adder implementation
│       │   └── adder.h         # Header file
│       └── tb/
│           └── adder_tb.cpp    # Testbench with 4 test cases
└── scripts/
    └── build_adder.tcl         # Vitis HLS build script
```

## How to Run

### 1. C Simulation (verify functionality)
Navigate to the scripts directory and run:
```bash
cd /home/mlda/Desktop/Garv/transformer_experiment/milestone1_setup/scripts
vitis_hls -f build_adder.tcl
```

The script will automatically:
- Create the project
- Run C simulation
- Perform synthesis
- Generate reports

### 2. Manual Step-by-Step (if you prefer GUI)
```bash
vitis_hls
# Then in GUI:
# - Create new project
# - Add adder.cpp and adder.h as design files
# - Add adder_tb.cpp as testbench
# - Set top function: adder
# - Set part: xck26-sfvc784-2LV-c (or xc7z020clg400-1 for PYNQ-Z1)
# - Run C Simulation
# - Run C Synthesis
```

## Expected Results

### C Simulation Output
```
PASS: Test 1 - 10 + 20 = 30
PASS: Test 2 - -15 + 25 = 10
PASS: Test 3 - 0 + 100 = 100
PASS: Test 4 - -50 + -30 = -80

==========================================
All tests passed!
==========================================
```

### Synthesis Reports Location
After successful synthesis, reports will be in:
```
adder_proj/solution1/syn/report/
```

Key reports to check:
- `adder_csynth.rpt` - Resource utilization summary
- `adder.rpt` - Detailed timing and performance

## Success Criteria
- ✅ C simulation passes all test cases
- ✅ Synthesis completes without errors
- ✅ Reports are generated successfully
- ✅ Resource usage is reasonable (should be minimal for this simple design)

## Troubleshooting

### Issue: Part not found
- **For KV260/KR260:** Ensure Vitis HLS has Kria board definitions installed
- **For PYNQ-Z1:** Change part to `xc7z020clg400-1` in the TCL script
- Check Vitis version supports your target board

### Issue: "vitis_hls: command not found"
- Source Vitis settings: `source /tools/Xilinx/Vitis_HLS/<version>/settings64.sh`
- Or add to your `.bashrc`

### Issue: Synthesis fails
- Check the console output for specific error messages
- Verify all paths in the TCL script are correct
- Make sure C simulation passes first

## Next Steps
Once this milestone is complete:
- Understand the synthesis reports (latency, resources)
- Note the II (Initiation Interval) and latency numbers
- Move to Milestone 2: INT8 MatMul implementation

## Notes
- This is a minimal implementation using AXI-Lite interfaces
- The adder uses ~0 DSPs, minimal LUTs, and negligible BRAMs
- Serves as a sanity check for the toolchain

### Board Resources Comparison
**KV260/KR260 (Kria K26 SOM):**
- LUTs: ~117K
- DSPs: 1248
- BRAM: 9Mb

**PYNQ-Z1 (Zynq-7000):**
- LUTs: ~53K
- DSPs: 220
- BRAM: 4.9Mb

*Design considerations will differ significantly between boards for larger models.*
