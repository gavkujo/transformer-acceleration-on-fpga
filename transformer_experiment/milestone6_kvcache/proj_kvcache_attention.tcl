open_project -reset proj_kvcache_attention
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone6_kvcache/hls/src/kv_cache_attention.cpp
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone6_kvcache/hls/src/kv_cache_attention.h
add_files -tb /home/mlda/Desktop/Garv/transformer_experiment/milestone6_kvcache/hls/tb/kv_cache_attention_tb.cpp
set_top kv_cache_attention
open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
config_compile -enable_auto_rewind=true
csynth_design
exit
