# ============================================================================
# build_design_simple.tcl — Quick block-design validation (no bitstream)
# ============================================================================
#
# Creates the full 8-instance BRAM matmul block design, validates connections,
# and stops — no synthesis or implementation.
# Use this to check IP connections before committing to the ~40-min full build.
#
# SmartConnect topology (max 16 SI each):
#   smartconnect_0 (16 SI): 8 matmul ×2 ports → PS HP0 (SAXIGP2)
#   smartconnect_1 ( 6 SI): charlm_attention gmem0..5 → PS HP1 (SAXIGP3)
#
# Usage:
#   cd hw_design
#   vivado -mode batch -source build_design_simple.tcl
#
# Success: exits 0.  Failure: exits 1 with a diagnostic message.
# ============================================================================

set SCRIPT_DIR   [file normalize [file dirname [info script]]]
set DESIGN_NAME  "kr260_transformer_validate"
set BD_NAME      "design_1"
set BOARD_PART   "xilinx.com:kr260_som:part0:1.1"
set PART         "xck26-sfvc784-2LV-c"
set IP_REPO_PATH [file normalize "$SCRIPT_DIR/ip_repo"]
set PROJ_DIR     [file normalize "$SCRIPT_DIR/$DESIGN_NAME"]

puts "INFO: IP repo   : $IP_REPO_PATH"
puts "INFO: Proj dir  : $PROJ_DIR"

# ── Pre-flight checks ─────────────────────────────────────────────────────────
foreach ip_dir {attention_ip matmul_ip} {
    if {![file isdirectory "$IP_REPO_PATH/$ip_dir"]} {
        puts "ERROR: IP not found at $IP_REPO_PATH/$ip_dir"
        puts "       Synthesise HLS kernels first."
        exit 1
    }
}

# ── Project ───────────────────────────────────────────────────────────────────
create_project $DESIGN_NAME $PROJ_DIR -part $PART -force
set_property BOARD_PART  $BOARD_PART   [current_project]
set_property IP_REPO_PATHS $IP_REPO_PATH [current_project]
update_ip_catalog

# ── Block design ──────────────────────────────────────────────────────────────
create_bd_design $BD_NAME

# ── Zynq UltraScale+ MPSoC ───────────────────────────────────────────────────
set zynq [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
                    -config {apply_board_preset "1"} $zynq

set_property CONFIG.PSU__USE__M_AXI_GP0 {1} $zynq
set_property CONFIG.PSU__USE__M_AXI_GP1 {0} $zynq
# HP0 — matmul DMA
set_property CONFIG.PSU__USE__S_AXI_GP2 {1} $zynq
set_property CONFIG.PSU__SAXIGP2__DATA_WIDTH {64} $zynq
# HP1 — attention DMA
set_property CONFIG.PSU__USE__S_AXI_GP3 {1} $zynq
set_property CONFIG.PSU__SAXIGP3__DATA_WIDTH {64} $zynq
set_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} $zynq

# ── HLS IPs ───────────────────────────────────────────────────────────────────
set attn_ip [create_bd_cell -type ip -vlnv xilinx.com:hls:charlm_attention:1.0 charlm_attention_0]

set mm_names {charlm_matmul_wq charlm_matmul_wk charlm_matmul_wv charlm_matmul_wo \
              charlm_matmul_w1lo charlm_matmul_w1hi \
              charlm_matmul_w2lo charlm_matmul_w2hi}
foreach mm_name $mm_names {
    create_bd_cell -type ip -vlnv xilinx.com:hls:charlm_matmul:1.0 $mm_name
}

# ── SmartConnects ─────────────────────────────────────────────────────────────
set sc0 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_0]
set_property CONFIG.NUM_SI {16} $sc0
set_property CONFIG.NUM_MI {1}  $sc0

set sc1 [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_1]
set_property CONFIG.NUM_SI {6}  $sc1
set_property CONFIG.NUM_MI {1}  $sc1

# ── AXI Interconnect: HPM0 → 9 control ports ──────────────────────────────────
set axic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0]
set_property CONFIG.NUM_SI {1} $axic
set_property CONFIG.NUM_MI {9} $axic

# ── Proc system reset ─────────────────────────────────────────────────────────
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0]

# ── Clocks ────────────────────────────────────────────────────────────────────
set clk_pins [list \
    zynq_ultra_ps_e_0/maxihpm0_fpd_aclk \
    zynq_ultra_ps_e_0/saxihp0_fpd_aclk  \
    zynq_ultra_ps_e_0/saxihp1_fpd_aclk  \
    charlm_attention_0/ap_clk            \
    smartconnect_0/aclk                  \
    smartconnect_1/aclk                  \
    axi_interconnect_0/ACLK              \
    axi_interconnect_0/S00_ACLK          \
    proc_sys_reset_0/slowest_sync_clk]

set mi_idx 0
foreach mm_name $mm_names {
    lappend clk_pins ${mm_name}/ap_clk
    lappend clk_pins [format "axi_interconnect_0/M%02d_ACLK" $mi_idx]
    incr mi_idx
}
lappend clk_pins "axi_interconnect_0/M08_ACLK"

set clk_objs {}
foreach p $clk_pins { lappend clk_objs [get_bd_pins $p] }
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] {*}$clk_objs

set hpm1_pin [get_bd_pins -quiet zynq_ultra_ps_e_0/maxihpm1_fpd_aclk]
if {[llength $hpm1_pin]} {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] $hpm1_pin
}

# ── Resets ────────────────────────────────────────────────────────────────────
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] \
               [get_bd_pins proc_sys_reset_0/ext_reset_in]

set ic_rst [list \
    proc_sys_reset_0/interconnect_aresetn \
    smartconnect_0/aresetn                \
    smartconnect_1/aresetn                \
    axi_interconnect_0/ARESETN            \
    axi_interconnect_0/S00_ARESETN]
set mi_idx 0
foreach mm_name $mm_names {
    lappend ic_rst [format "axi_interconnect_0/M%02d_ARESETN" $mi_idx]
    incr mi_idx
}
lappend ic_rst "axi_interconnect_0/M08_ARESETN"
set ic_rst_objs {}
foreach p $ic_rst { lappend ic_rst_objs [get_bd_pins $p] }
connect_bd_net {*}$ic_rst_objs

set pr_rst [list proc_sys_reset_0/peripheral_aresetn charlm_attention_0/ap_rst_n]
foreach mm_name $mm_names { lappend pr_rst ${mm_name}/ap_rst_n }
set pr_rst_objs {}
foreach p $pr_rst { lappend pr_rst_objs [get_bd_pins $p] }
connect_bd_net {*}$pr_rst_objs

# ── Control path ──────────────────────────────────────────────────────────────
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_interconnect_0/S00_AXI]

set mi_idx 0
foreach mm_name $mm_names {
    connect_bd_intf_net \
        [get_bd_intf_pins [format "axi_interconnect_0/M%02d_AXI" $mi_idx]] \
        [get_bd_intf_pins ${mm_name}/s_axi_control]
    incr mi_idx
}
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M08_AXI] \
                    [get_bd_intf_pins charlm_attention_0/s_axi_control]

# ── Data path ─────────────────────────────────────────────────────────────────
# smartconnect_1: attention gmem0..5 → HP1
set sc1_idx 0
foreach hls_port {m_axi_gmem0 m_axi_gmem1 m_axi_gmem2 m_axi_gmem3 m_axi_gmem4 m_axi_gmem5} {
    connect_bd_intf_net \
        [get_bd_intf_pins charlm_attention_0/$hls_port] \
        [get_bd_intf_pins [format "smartconnect_1/S%02d_AXI" $sc1_idx]]
    incr sc1_idx
}
connect_bd_intf_net [get_bd_intf_pins smartconnect_1/M00_AXI] \
                    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]

# smartconnect_0: 8 matmul ×2 ports → HP0
set sc0_idx 0
foreach mm_name $mm_names {
    foreach hls_port {m_axi_gmem0 m_axi_gmem1} {
        connect_bd_intf_net \
            [get_bd_intf_pins ${mm_name}/$hls_port] \
            [get_bd_intf_pins [format "smartconnect_0/S%02d_AXI" $sc0_idx]]
        incr sc0_idx
    }
}
connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M00_AXI] \
                    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

# ── Address map ───────────────────────────────────────────────────────────────
set mm_offset 0xA0001000
foreach mm_name $mm_names {
    assign_bd_address \
        [get_bd_addr_segs ${mm_name}/s_axi_control/Reg] \
        -offset $mm_offset -range 4K
    incr mm_offset 0x1000
}
assign_bd_address \
    [get_bd_addr_segs {charlm_attention_0/s_axi_control/Reg}] \
    -offset 0xA0000000 -range 4K
assign_bd_address \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW}] \
    -offset 0x00000000 -range 2G -quiet
assign_bd_address \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_LOW}] \
    -offset 0x00000000 -range 2G -quiet

# ── Validate ──────────────────────────────────────────────────────────────────
puts "INFO: Validating block design..."
set rc [catch {validate_bd_design} err]
if {$rc != 0} {
    puts "ERROR: validate_bd_design failed: $err"
    exit 1
}
save_bd_design

puts ""
puts "══════════════════════════════════════════════════"
puts " Block design validation PASSED."
puts " Run build_design.tcl to synthesise + bitstream."
puts "══════════════════════════════════════════════════"
