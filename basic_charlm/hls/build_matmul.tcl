open_project charlm_matmul_prj -reset
set_top charlm_matmul
add_files charlm_matmul.cpp
add_files charlm_matmul.h
open_solution solution1 -reset
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
csynth_design
export_design -format ip_catalog
exit