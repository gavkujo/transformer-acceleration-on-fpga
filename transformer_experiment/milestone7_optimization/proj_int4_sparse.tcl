open_project -reset proj_int4_sparse
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone7_optimization/hls/src/int4_sparse_attention.cpp
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone7_optimization/hls/src/int4_sparse_attention.h
add_files -tb /home/mlda/Desktop/Garv/transformer_experiment/milestone7_optimization/hls/tb/int4_sparse_attention_tb.cpp
set_top int4_sparse_attention
open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
config_compile -enable_auto_rewind=true
csynth_design
exit
