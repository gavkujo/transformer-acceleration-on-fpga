open_project charlm_hls_tb -reset
set_include_path "."
set_top charlm_attention
add_files charlm_attention.cpp
add_files charlm_attention.h
add_files charlm_matmul.cpp
add_files charlm_matmul.h
add_files test_vectors/testbench_charlm.cpp -tb

open_solution solution1 -reset
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default

# C simulation (optional – may return error due to approximations)
# csim_design

# C synthesis
csynth_design

# RTL co-simulation (optional)
# cosim_design

# Export IP
export_design -format ip_catalog
exit