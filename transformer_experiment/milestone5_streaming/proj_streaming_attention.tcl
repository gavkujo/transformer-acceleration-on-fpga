open_project -reset proj_streaming_attention
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone5_streaming/hls/src/streaming_attention.cpp
add_files /home/mlda/Desktop/Garv/transformer_experiment/milestone5_streaming/hls/src/streaming_attention.h
add_files -tb /home/mlda/Desktop/Garv/transformer_experiment/milestone5_streaming/hls/tb/streaming_attention_tb.cpp
set_top streaming_attention
open_solution -reset solution1
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
config_compile -enable_auto_rewind=true
csynth_design
exit
