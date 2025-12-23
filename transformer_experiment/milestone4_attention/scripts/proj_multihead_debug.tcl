# Multi-Head Debug HLS Script

open_project -reset proj_multihead_debug

# Add source files  
add_files ../hls/src/multihead_attention.h
add_files ../hls/src/multihead_attention.cpp 
add_files ../hls/src/multihead_attention_debug.cpp

# Add testbench
add_files -tb ../hls/tb/multihead_debug_tb.cpp

set_top multihead_attention_head0_only

open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default

config_compile -enable_auto_rewind=true

csim_design -clean
exit
