// =============================================================================
// scarf_fpga_soc_wrapper.v — Vivado IP Integrator AXI4 / AXI4-Lite SoC Wrapper
// =============================================================================
// Pure Verilog-2001 top wrapper around Chisel-generated ScarfFpgaTop (SV) so
// Vivado Block Design natively infers:
//   - aclk / aresetn (active-low AXI reset)
//   - S_AXI_LITE : 32-bit AXI4-Lite CSR slave (from XDMA BAR0 + JTAG-to-AXI)
//   - M_AXI      : 256-bit full AXI4 burst master (to SmartConnect -> DDR4 MIG)
//   - irq_done   : Frame-completion interrupt (to XDMA MSI-X usr_irq_req[0])
//   - led_*      : VCU118 physical status LEDs
// =============================================================================
`timescale 1ns / 1ps

module scarf_fpga_soc_wrapper (
  (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI_LITE:M_AXI, ASSOCIATED_RESET aresetn" *)
  input  wire         aclk,

  (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
  (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
  input  wire         aresetn,

  // ---------------------------------------------------------------------------
  // S_AXI_LITE: 32-bit Control & Perf-Counter Slave (4 KB CSR Space)
  // ---------------------------------------------------------------------------
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE AWADDR" *)
  (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 12, READ_WRITE_MODE READ_WRITE" *)
  input  wire [11:0]  s_axi_awaddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE AWPROT" *)
  input  wire [2:0]   s_axi_awprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE AWVALID" *)
  input  wire         s_axi_awvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE AWREADY" *)
  output wire         s_axi_awready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE WDATA" *)
  input  wire [31:0]  s_axi_wdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE WSTRB" *)
  input  wire [3:0]   s_axi_wstrb,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE WVALID" *)
  input  wire         s_axi_wvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE WREADY" *)
  output wire         s_axi_wready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE BRESP" *)
  output wire [1:0]   s_axi_bresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE BVALID" *)
  output wire         s_axi_bvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE BREADY" *)
  input  wire         s_axi_bready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE ARADDR" *)
  input  wire [11:0]  s_axi_araddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE ARPROT" *)
  input  wire [2:0]   s_axi_arprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE ARVALID" *)
  input  wire         s_axi_arvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE ARREADY" *)
  output wire         s_axi_arready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE RDATA" *)
  output wire [31:0]  s_axi_rdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE RRESP" *)
  output wire [1:0]   s_axi_rresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE RVALID" *)
  output wire         s_axi_rvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_LITE RREADY" *)
  input  wire         s_axi_rready,

  // ---------------------------------------------------------------------------
  // M_AXI: Full-Duplex 256-bit AXI4 Burst Master (DDR4 Images / Weights / 3DGS)
  // ---------------------------------------------------------------------------
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWID" *)
  (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, DATA_WIDTH 256, ADDR_WIDTH 32, ID_WIDTH 1, MAX_BURST_LENGTH 256, SUPPORTS_NARROW_BURST 0, READ_WRITE_MODE READ_WRITE" *)
  output wire [0:0]   m_axi_awid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWADDR" *)
  output wire [31:0]  m_axi_awaddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWLEN" *)
  output wire [7:0]   m_axi_awlen,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWSIZE" *)
  output wire [2:0]   m_axi_awsize,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWBURST" *)
  output wire [1:0]   m_axi_awburst,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWLOCK" *)
  output wire         m_axi_awlock,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWCACHE" *)
  output wire [3:0]   m_axi_awcache,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWPROT" *)
  output wire [2:0]   m_axi_awprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWQOS" *)
  output wire [3:0]   m_axi_awqos,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWREGION" *)
  output wire [3:0]   m_axi_awregion,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWVALID" *)
  output wire         m_axi_awvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWREADY" *)
  input  wire         m_axi_awready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WDATA" *)
  output wire [255:0] m_axi_wdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WSTRB" *)
  output wire [31:0]  m_axi_wstrb,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WLAST" *)
  output wire         m_axi_wlast,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WVALID" *)
  output wire         m_axi_wvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WREADY" *)
  input  wire         m_axi_wready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BID" *)
  input  wire [0:0]   m_axi_bid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BRESP" *)
  input  wire [1:0]   m_axi_bresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BVALID" *)
  input  wire         m_axi_bvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BREADY" *)
  output wire         m_axi_bready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARID" *)
  output wire [0:0]   m_axi_arid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARADDR" *)
  output wire [31:0]  m_axi_araddr,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARLEN" *)
  output wire [7:0]   m_axi_arlen,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARSIZE" *)
  output wire [2:0]   m_axi_arsize,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARBURST" *)
  output wire [1:0]   m_axi_arburst,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARLOCK" *)
  output wire         m_axi_arlock,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARCACHE" *)
  output wire [3:0]   m_axi_arcache,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARPROT" *)
  output wire [2:0]   m_axi_arprot,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARQOS" *)
  output wire [3:0]   m_axi_arqos,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARREGION" *)
  output wire [3:0]   m_axi_arregion,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARVALID" *)
  output wire         m_axi_arvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARREADY" *)
  input  wire         m_axi_arready,

  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RID" *)
  input  wire [0:0]   m_axi_rid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RDATA" *)
  input  wire [255:0] m_axi_rdata,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RRESP" *)
  input  wire [1:0]   m_axi_rresp,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RLAST" *)
  input  wire         m_axi_rlast,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RVALID" *)
  input  wire         m_axi_rvalid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RREADY" *)
  output wire         m_axi_rready,

  // ---------------------------------------------------------------------------
  // Interrupt & VCU118 Board Status LEDs
  // ---------------------------------------------------------------------------
  (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
  (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
  output wire         irq_done,
  output wire         led_busy,
  output wire         led_done,
  output wire         led_heartbeat,
  output wire [1:0]   led_stage
);

  // Active-high synchronous reset for Chisel ScarfFpgaTop
  wire sync_reset = ~aresetn;

  // Constant AXI4 burst attributes: 32-byte (256-bit) INCR bursts, normal bufferable
  assign m_axi_awid     = 1'b0;
  assign m_axi_awsize   = 3'b101;     // 2^5 = 32 bytes/beat (256-bit bus)
  assign m_axi_awburst  = 2'b01;      // INCR
  assign m_axi_awlock   = 1'b0;
  assign m_axi_awcache  = 4'b0011;    // Normal Non-cacheable Bufferable
  assign m_axi_awprot   = 3'b000;
  assign m_axi_awqos    = 4'b0000;
  assign m_axi_awregion = 4'b0000;
  assign m_axi_wstrb    = 32'hFFFF_FFFF;

  assign m_axi_arid     = 1'b0;
  assign m_axi_arsize   = 3'b101;     // 2^5 = 32 bytes/beat (256-bit bus)
  assign m_axi_arburst  = 2'b01;      // INCR
  assign m_axi_arlock   = 1'b0;
  assign m_axi_arcache  = 4'b0011;
  assign m_axi_arprot   = 3'b000;
  assign m_axi_arqos    = 4'b0000;
  assign m_axi_arregion = 4'b0000;

  // Frame-completion interrupt (level-high when frame finishes)
  assign irq_done = led_done;

  ScarfFpgaTop u_scarf_fpga_top (
    .clock           (aclk),
    .reset           (sync_reset),

    .io_s_axi_awaddr (s_axi_awaddr),
    .io_s_axi_awvalid(s_axi_awvalid),
    .io_s_axi_awready(s_axi_awready),
    .io_s_axi_wdata  (s_axi_wdata),
    .io_s_axi_wvalid (s_axi_wvalid),
    .io_s_axi_wready (s_axi_wready),
    .io_s_axi_bresp  (s_axi_bresp),
    .io_s_axi_bvalid (s_axi_bvalid),
    .io_s_axi_bready (s_axi_bready),
    .io_s_axi_araddr (s_axi_araddr),
    .io_s_axi_arvalid(s_axi_arvalid),
    .io_s_axi_arready(s_axi_arready),
    .io_s_axi_rdata  (s_axi_rdata),
    .io_s_axi_rresp  (s_axi_rresp),
    .io_s_axi_rvalid (s_axi_rvalid),
    .io_s_axi_rready (s_axi_rready),

    .io_m_axi_arAddr (m_axi_araddr),
    .io_m_axi_arLen  (m_axi_arlen),
    .io_m_axi_arValid(m_axi_arvalid),
    .io_m_axi_arReady(m_axi_arready),
    .io_m_axi_rData  (m_axi_rdata),
    .io_m_axi_rValid (m_axi_rvalid),
    .io_m_axi_rReady (m_axi_rready),
    .io_m_axi_rLast  (m_axi_rlast),

    .io_m_axi_awAddr (m_axi_awaddr),
    .io_m_axi_awLen  (m_axi_awlen),
    .io_m_axi_awValid(m_axi_awvalid),
    .io_m_axi_awReady(m_axi_awready),
    .io_m_axi_wData  (m_axi_wdata),
    .io_m_axi_wValid (m_axi_wvalid),
    .io_m_axi_wReady (m_axi_wready),
    .io_m_axi_wLast  (m_axi_wlast),
    .io_m_axi_bValid (m_axi_bvalid),
    .io_m_axi_bReady (m_axi_bready),

    .io_ledBusy      (led_busy),
    .io_ledDone      (led_done),
    .io_ledHeartbeat (led_heartbeat),
    .io_ledStage     (led_stage)
  );

endmodule
