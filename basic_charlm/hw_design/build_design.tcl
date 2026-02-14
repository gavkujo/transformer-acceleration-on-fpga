# ============================================================================
# build_design.tcl — KR260 Transformer Block Design  (BRAM-weight matmul)
# ============================================================================
#
# Creates a Vivado block design for KR260 that:
#   1. Instantiates the KR260 PS (Zynq MPSoC) with board preset
#   2. Adds charlm_attention IP  (6 m_axi ports + s_axi_control)
#   3. Adds 4 charlm_matmul IP instances — one per MHA weight tile:
#        wq, wk, wv, wo  — 256x256 weight matrices
#      Each instance holds its weight tile permanently in on-chip BRAM.
#      W1/W2/lm_head run float32 in numpy on ARM (FFN stays on PS).
#      Per-token DDR cost per matmul: 512 bytes (X in + Y out) vs 64KB before.
#   4. SmartConnect (14 SI → 1 MI): 4 matmul×2 + attention×6 → PS HP0
#   5. AXI Interconnect (1 SI → 5 MI) PS HPM0 → all IP control registers
#   6. Runs synthesis → implementation → write_bitstream
#
# Resource budget (from synthesis): 4×20 + 4 (attn) = 84 RAMB36 of 144 (~58%),
#   4×14K + 41K (attn) = 99K LUTs of 117K (~85%).
#
# NOTE: Re-synthesise charlm_matmul HLS first (new BRAM+mode interface):
#   cd hls && vitis_hls -f build_matmul.tcl
#   Then copy impl/ip/ → hw_design/ip_repo/matmul_ip/
#
# Usage:
#   cd hw_design
#   vivado -mode batch -source build_design.tcl
#
# Pre-requisites:
#   • ip_repo/attention_ip/  and  ip_repo/matmul_ip/  populated
#     (run vitis_hls from hls/ or copy from charlm_hls_tb/solution1/impl/ip)
#   • Vivado 2024.2 + KR260 board files installed
#
# Outputs:
#   kr260_transformer/kr260_transformer.runs/impl_1/design_1_wrapper.bit
#   kr260_transformer.hwh
# ============================================================================

set SCRIPT_DIR   [file normalize [file dirname [info script]]]
set DESIGN_NAME  "kr260_transformer"
set BD_NAME      "design_1"
set BOARD_PART   "xilinx.com:kr260_som:part0:1.1"
set PART         "xck26-sfvc784-2LV-c"
set IP_REPO_PATH [file normalize "$SCRIPT_DIR/ip_repo"]
set PROJ_DIR     [file normalize "$SCRIPT_DIR/$DESIGN_NAME"]

puts "INFO: IP repo   : $IP_REPO_PATH"
puts "INFO: Proj dir  : $PROJ_DIR"

# Abort early if IP repos are missing
foreach ip_dir {attention_ip matmul_ip} {
    if {![file isdirectory "$IP_REPO_PATH/$ip_dir"]} {
        puts "ERROR: IP not found at $IP_REPO_PATH/$ip_dir"
        puts "       Synthesise the HLS kernels first (vitis_hls from hls/)."
        exit 1
    }
}

# ── Create project ────────────────────────────────────────────────────────────
create_project $DESIGN_NAME $PROJ_DIR -part $PART -force

# Board file: KR260 DDR / MIO presets + board-level constraints
set_property BOARD_PART $BOARD_PART [current_project]

# Register both HLS-generated IP directories
set_property IP_REPO_PATHS $IP_REPO_PATH [current_project]
update_ip_catalog

# ── Create block design ───────────────────────────────────────────────────────
create_bd_design $BD_NAME

# ── Zynq UltraScale+ MPSoC ───────────────────────────────────────────────────
set zynq [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0]

# Apply KR260 preset — configures DDR, MIO, PL clocks, M_AXI_HPM0_FPD
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
                    -config {apply_board_preset "1"} $zynq

# Ensure HPM0 is enabled (PS → PL AXI-Lite control path)
set_property CONFIG.PSU__USE__M_AXI_GP0 {1} $zynq
# Disable HPM1 (not needed)
set_property CONFIG.PSU__USE__M_AXI_GP1 {0} $zynq
# Enable HP0 slave port — 4 matmul + attention (SAXIGP2)
set_property CONFIG.PSU__USE__S_AXI_GP2 {1} $zynq
set_property CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} $zynq
# HP1 not needed — all 14 SI (4 matmul×2 + attention×6) fit on HP0
set_property CONFIG.PSU__USE__S_AXI_GP3 {0} $zynq
# PL clock 0 → 100 MHz (HLS target clock; actual Fmax ~137 MHz, plenty margin)
set_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} $zynq

# ── IP instances ──────────────────────────────────────────────────────────────
puts "INFO: Adding charlm_attention IP"
set attn_ip [create_bd_cell -type ip \
    -vlnv xilinx.com:hls:charlm_attention:1.0 charlm_attention_0]

# 8 BRAM matmul instances: one per weight tile.
# Each holds its 256×256 INT8 weight matrix in on-chip BRAM (64 KB each = 512 KB total).
# Two m_axi ports: gmem0 (shared X input + W_load) and gmem1 (Y output).
puts "INFO: Adding 4 charlm_matmul BRAM instances (wq/wk/wv/wo; FFN in numpy)"
set mm_names {charlm_matmul_wq charlm_matmul_wk charlm_matmul_wv charlm_matmul_wo}
foreach mm_name $mm_names {
    create_bd_cell -type ip -vlnv xilinx.com:hls:charlm_matmul:1.0 $mm_name
}

# ── AXI SmartConnect ─────────────────────────────────────────────────────────
# 4 matmul × 2 ports = 8 SI  +  attention × 6 ports = 6 SI  → 14 SI total
# 14 ≤ 16 (SmartConnect max SI), so one instance on HP0 suffices.
puts "INFO: Adding AXI SmartConnect (14 SI, matmul + attention → HP0)"
set sc0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_0]
set_property CONFIG.NUM_SI {14} $sc0
set_property CONFIG.NUM_MI {1}  $sc0

# ── AXI Interconnect: PS HPM0 → 9 IP control registers ───────────────────────
# M00..M03 → 4 matmul instances, M04 → charlm_attention
puts "INFO: Adding AXI Interconnect (1 SI → 5 MI, control)"
set axic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0]
set_property CONFIG.NUM_SI {1} $axic
set_property CONFIG.NUM_MI {5} $axic

# ── Processor System Reset ─────────────────────────────────────────────────────
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0]

# ── Clock connections ─────────────────────────────────────────────────────────
# Build the list of all clock pins dynamically so we handle any number of instances.
set clk_pins [list \
    zynq_ultra_ps_e_0/maxihpm0_fpd_aclk \
    zynq_ultra_ps_e_0/saxihp0_fpd_aclk  \
    charlm_attention_0/ap_clk            \
    smartconnect_0/aclk                  \
    axi_interconnect_0/ACLK              \
    axi_interconnect_0/S00_ACLK          \
    proc_sys_reset_0/slowest_sync_clk]

set mi_idx 0
foreach mm_name $mm_names {
    lappend clk_pins ${mm_name}/ap_clk
    lappend clk_pins [format "axi_interconnect_0/M%02d_ACLK" $mi_idx]
    incr mi_idx
}
# M04 → attention
lappend clk_pins "axi_interconnect_0/M04_ACLK"

set clk_objs {}
foreach p $clk_pins { lappend clk_objs [get_bd_pins $p] }
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] {*}$clk_objs

# Defensive HPM1 connect if board preset activated it
set hpm1_pin [get_bd_pins -quiet zynq_ultra_ps_e_0/maxihpm1_fpd_aclk]
if {[llength $hpm1_pin]} {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] $hpm1_pin
}

# ── Reset connections ─────────────────────────────────────────────────────────
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] \
               [get_bd_pins proc_sys_reset_0/ext_reset_in]

set ic_rst [list \
    proc_sys_reset_0/interconnect_aresetn \
    smartconnect_0/aresetn                \
    axi_interconnect_0/ARESETN            \
    axi_interconnect_0/S00_ARESETN]
set mi_idx 0
foreach mm_name $mm_names {
    lappend ic_rst [format "axi_interconnect_0/M%02d_ARESETN" $mi_idx]
    incr mi_idx
}
lappend ic_rst "axi_interconnect_0/M04_ARESETN"
set ic_rst_objs {}
foreach p $ic_rst { lappend ic_rst_objs [get_bd_pins $p] }
connect_bd_net {*}$ic_rst_objs

set pr_rst [list proc_sys_reset_0/peripheral_aresetn charlm_attention_0/ap_rst_n]
foreach mm_name $mm_names { lappend pr_rst ${mm_name}/ap_rst_n }
set pr_rst_objs {}
foreach p $pr_rst { lappend pr_rst_objs [get_bd_pins $p] }
connect_bd_net {*}$pr_rst_objs

# ── Control path: PS HPM0 → axi_interconnect → IP s_axi_control ──────────────
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_interconnect_0/S00_AXI]

# M00..M03 → 4 matmul instances (wq, wk, wv, wo)
set mi_idx 0
foreach mm_name $mm_names {
    connect_bd_intf_net \
        [get_bd_intf_pins [format "axi_interconnect_0/M%02d_AXI" $mi_idx]] \
        [get_bd_intf_pins ${mm_name}/s_axi_control]
    incr mi_idx
}
# M04 → charlm_attention
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M04_AXI] \
                    [get_bd_intf_pins charlm_attention_0/s_axi_control]

# ── Data path ─────────────────────────────────────────────────────────────────
# smartconnect_0: 4 matmul × 2 (S00–S07) + attention × 6 (S08–S13) → HP0
set sc0_idx 0
foreach mm_name $mm_names {
    foreach hls_port {m_axi_gmem0 m_axi_gmem1} {
        connect_bd_intf_net \
            [get_bd_intf_pins ${mm_name}/$hls_port] \
            [get_bd_intf_pins [format "smartconnect_0/S%02d_AXI" $sc0_idx]]
        incr sc0_idx
    }
}
# Attention gmem0..5 → S08..S13
foreach hls_port {m_axi_gmem0 m_axi_gmem1 m_axi_gmem2 m_axi_gmem3 m_axi_gmem4 m_axi_gmem5} {
    connect_bd_intf_net \
        [get_bd_intf_pins charlm_attention_0/$hls_port] \
        [get_bd_intf_pins [format "smartconnect_0/S%02d_AXI" $sc0_idx]]
    incr sc0_idx
}
connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] \
                    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

# ── Address map ───────────────────────────────────────────────────────────────
puts "INFO: Assigning addresses"

# 4 matmul control registers: 0xA000_1000 .. 0xA000_4000  (4 KB each)
# Order: wq=0x1000, wk=0x2000, wv=0x3000, wo=0x4000
set mm_offset 0xA0001000
foreach mm_name $mm_names {
    assign_bd_address \
        [get_bd_addr_segs ${mm_name}/s_axi_control/Reg] \
        -offset $mm_offset -range 4K
    incr mm_offset 0x1000
}

# charlm_attention control registers @ 0xA000_0000
assign_bd_address \
    [get_bd_addr_segs {charlm_attention_0/s_axi_control/Reg}] \
    -offset 0xA0000000 -range 4K

# HP0 DDR window — matmul DMA buffers
assign_bd_address \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW}] \
    -offset 0x00000000 -range 2G -quiet

# (HP1 not used — attention shares HP0 via smartconnect_0)

# ── Validate and save ─────────────────────────────────────────────────────────
puts "INFO: Validating block design"
validate_bd_design
save_bd_design

# ── HDL wrapper ───────────────────────────────────────────────────────────────
puts "INFO: Generating HDL wrapper"
set wrapper [make_wrapper -files [get_files -norecurse *.bd] -top -fileset [get_filesets sources_1]]
add_files -norecurse $wrapper
set_property top ${BD_NAME}_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ── Launch implementation ─────────────────────────────────────────────────────
puts "INFO: Launching synthesis → implementation → bitstream (20–40 min)"
launch_runs synth_1 -jobs 8
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# ── Reports ───────────────────────────────────────────────────────────────────
open_run impl_1
report_utilization   -file "$PROJ_DIR/utilization.txt"
report_timing_summary -file "$PROJ_DIR/timing_summary.txt"

# ── Copy bitstream + HWH for PYNQ ─────────────────────────────────────────────
set bit_src "$PROJ_DIR/$DESIGN_NAME.runs/impl_1/${BD_NAME}_wrapper.bit"
set hwh_src "$PROJ_DIR/$DESIGN_NAME.gen/sources_1/bd/$BD_NAME/hw_handoff/$BD_NAME.hwh"

if {[file exists $bit_src]} {
    file copy -force $bit_src "$SCRIPT_DIR/transformer_kr260.bit"
    puts "INFO: Bitstream → $SCRIPT_DIR/transformer_kr260.bit"
}
if {[file exists $hwh_src]} {
    file copy -force $hwh_src "$SCRIPT_DIR/transformer_kr260.hwh"
    puts "INFO: HWH       → $SCRIPT_DIR/transformer_kr260.hwh"
}

puts ""
puts "══════════════════════════════════════════════════════════"
puts " Build complete!"
puts "  Bitstream : $SCRIPT_DIR/transformer_kr260.bit"
puts "  HWH       : $SCRIPT_DIR/transformer_kr260.hwh"
puts ""
puts " Copy to KR260:"
puts "   scp hw_design/transformer_kr260.bit  xilinx@<kr260>:~/"
puts "   scp hw_design/transformer_kr260.hwh  xilinx@<kr260>:~/"
puts "   scp hw_design/driver.py              xilinx@<kr260>:~/"
puts "   scp weights/                          xilinx@<kr260>:~/weights/"
puts ""
puts " Run on board:"
puts "   python driver.py --bitstream transformer_kr260.bit"
puts "══════════════════════════════════════════════════════════"