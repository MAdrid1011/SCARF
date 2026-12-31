// =============================================================================
// scarf_vhk158_soc_wrapper.v — Versal HBM (VHK158) AXI4 / AXI4-Lite SoC Wrapper
// =============================================================================
// Pure Verilog-2001 top wrapper around Chisel-generated ScarfFpgaTop (SV) for
// AMD/Xilinx Versal HBM VHK158 (xcvh1582-vsva3697-2MP-e-S):
//   - aclk / aresetn : 100 MHz (or FPGA_MHZ) clock + active-low synchronous reset
//   - S_AXI_LITE     : 32-bit AXI4-Lite CSR slave (CIPS A72 M_AXI_FPD + JTAG-AXI)
//   - M_AXI          : 256-bit full AXI4 burst master with 40-bit Versal NoC
//                      addressing, relocating SCARF's 2 GB [0x0000_0000..0x7FFF_FFFF]
//                      memory space to dedicated HBM2e (default 0x40_0000_0000) so
//                      SCARF has zero contention with A72 Linux DDR4 memory!
//   - irq_done       : Frame-completion interrupt (to CIPS pl_ps_irq0)
//   - led_*          : VHK158 physical status LEDs (BK26/BK25/BJ27/BJ26)
// =============================================================================
`timescale 1ns / 1ps

module scarf_vhk158_soc_wrapper #(
  // Upper 9 bits [39:31] of the 40-bit Versal AXI NoC address (2 GB aligned):
  //   9'h010 -> 0x08_0000_0000..0x08_7FFF_FFFF (DDR4 High 2 GB window, verified on ES1)
  //   9'h080 -> 0x40_0000_0000..0x40_7FFF_FFFF (HBM2e 2 GB dedicated window, production)
  parameter [8:0] M_AXI_BASE_HI = 9'h010
) (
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
  // M_AXI: Full-Duplex 256-bit AXI4 Burst Master (40-bit Versal NoC -> HBM2e)
  // ---------------------------------------------------------------------------
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWID" *)
  (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, DATA_WIDTH 256, ADDR_WIDTH 40, ID_WIDTH 1, MAX_BURST_LENGTH 256, SUPPORTS_NARROW_BURST 0, READ_WRITE_MODE READ_WRITE" *)
  output wire [0:0]   m_axi_awid,
  (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWADDR" *)
  output wire [39:0]  m_axi_awaddr,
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
  output wire [39:0]  m_axi_araddr,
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
  // Interrupt & VHK158 Board Status LEDs
  // ---------------------------------------------------------------------------
  (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
  (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
  output wire         irq_done,

  output wire         led_busy,
  output wire         led_done,
  output wire         led_heartbeat,
  output wire [1:0]   led_stage
);

  // Chisel uses active-high synchronous reset
  wire sync_reset = ~aresetn;

  wire [31:0]  core_araddr;
  wire [7:0]   core_arlen;
  wire         core_arvalid;
  wire         core_arready;
  wire [255:0] core_rdata;
  wire         core_rvalid;
  wire         core_rready;
  wire         core_rlast;

  wire [31:0]  core_awaddr;
  wire [7:0]   core_awlen;
  wire         core_awvalid;
  wire         core_awready;
  wire [255:0] core_wdata;
  wire         core_wvalid;
  wire         core_wready;
  wire         core_wlast;
  wire         core_bvalid;
  wire         core_bready;

  // ---------------------------------------------------------------------------
  // AXI4 4 KB Boundary Burst Splitter (Spec A3.4.1 Compliance for Versal NoC)
  // ---------------------------------------------------------------------------
  // Versal Hard NoC NMU strictly rejects any AXI4 burst crossing a 4 KB page
  // boundary (PMC EAM ERR1 0x2000). SCARF GGUArray emits 12-beat (384 B) tile
  // writebacks, so Tile 10 at +0x0F00 crosses 0x1000. Both read and write
  // channels are transparently split at 4 KB boundaries (128 x 32 B beats).
  // ---------------------------------------------------------------------------
  localparam [1:0] R_IDLE = 2'd0, R_AR = 2'd1, R_DATA = 2'd2;
  reg  [1:0]  r_state;
  reg  [39:0] r_addr;
  reg  [8:0]  r_rem_beats;
  wire [7:0]  r_beats_to_4k = 8'd128 - {1'b0, r_addr[11:5]};
  wire [8:0]  r_sub_beats   = (r_rem_beats > {1'b0, r_beats_to_4k})
                              ? {1'b0, r_beats_to_4k} : r_rem_beats;

  always @(posedge aclk) begin
    if (sync_reset) begin
      r_state     <= R_IDLE;
      r_addr      <= 40'd0;
      r_rem_beats <= 9'd0;
    end else begin
      case (r_state)
        R_IDLE: begin
          if (core_arvalid) begin
            r_addr      <= {M_AXI_BASE_HI, core_araddr[30:5], 5'd0};
            r_rem_beats <= {1'b0, core_arlen} + 9'd1;
            r_state     <= R_AR;
          end
        end
        R_AR: begin
          if (m_axi_arready) begin
            r_rem_beats <= r_rem_beats - r_sub_beats;
            r_addr      <= r_addr + {26'd0, r_sub_beats, 5'd0};
            r_state     <= R_DATA;
          end
        end
        R_DATA: begin
          if (m_axi_rvalid && core_rready && m_axi_rlast) begin
            if (r_rem_beats == 9'd0)
              r_state <= R_IDLE;
            else
              r_state <= R_AR;
          end
        end
        default: r_state <= R_IDLE;
      endcase
    end
  end

  assign core_arready  = (r_state == R_IDLE);
  assign m_axi_arvalid = (r_state == R_AR);
  assign m_axi_araddr  = r_addr;
  assign m_axi_arlen   = r_sub_beats[7:0] - 8'd1;
  assign core_rvalid   = (r_state == R_DATA) && m_axi_rvalid;
  assign core_rdata    = m_axi_rdata;
  assign core_rlast    = m_axi_rlast && (r_rem_beats == 9'd0);
  assign m_axi_rready  = (r_state == R_DATA) && core_rready;

  localparam [2:0] W_IDLE = 3'd0, W_AW = 3'd1, W_DATA = 3'd2, W_BRESP = 3'd3, W_DONE = 3'd4;
  reg  [2:0]  w_state;
  reg  [39:0] w_addr;
  reg  [8:0]  w_rem_beats;
  reg  [8:0]  w_beat_cnt;
  wire [7:0]  w_beats_to_4k = 8'd128 - {1'b0, w_addr[11:5]};
  wire [8:0]  w_sub_beats   = (w_rem_beats > {1'b0, w_beats_to_4k})
                              ? {1'b0, w_beats_to_4k} : w_rem_beats;

  always @(posedge aclk) begin
    if (sync_reset) begin
      w_state     <= W_IDLE;
      w_addr      <= 40'd0;
      w_rem_beats <= 9'd0;
      w_beat_cnt  <= 9'd0;
    end else begin
      case (w_state)
        W_IDLE: begin
          if (core_awvalid) begin
            w_addr      <= {M_AXI_BASE_HI, core_awaddr[30:5], 5'd0};
            w_rem_beats <= {1'b0, core_awlen} + 9'd1;
            w_state     <= W_AW;
          end
        end
        W_AW: begin
          if (m_axi_awready) begin
            w_beat_cnt  <= w_sub_beats;
            w_rem_beats <= w_rem_beats - w_sub_beats;
            w_addr      <= w_addr + {26'd0, w_sub_beats, 5'd0};
            w_state     <= W_DATA;
          end
        end
        W_DATA: begin
          if (core_wvalid && m_axi_wready) begin
            if (w_beat_cnt == 9'd1)
              w_state <= W_BRESP;
            else
              w_beat_cnt <= w_beat_cnt - 9'd1;
          end
        end
        W_BRESP: begin
          if (m_axi_bvalid) begin
            if (w_rem_beats == 9'd0)
              w_state <= W_DONE;
            else
              w_state <= W_AW;
          end
        end
        W_DONE: begin
          if (core_bready)
            w_state <= W_IDLE;
        end
        default: w_state <= W_IDLE;
      endcase
    end
  end

  assign core_awready  = (w_state == W_IDLE);
  assign m_axi_awvalid = (w_state == W_AW);
  assign m_axi_awaddr  = w_addr;
  assign m_axi_awlen   = w_sub_beats[7:0] - 8'd1;
  assign m_axi_wvalid  = (w_state == W_DATA) && core_wvalid;
  assign m_axi_wdata   = core_wdata;
  assign m_axi_wlast   = (w_beat_cnt == 9'd1);
  assign core_wready   = (w_state == W_DATA) && m_axi_wready;
  assign m_axi_bready  = (w_state == W_BRESP);
  assign core_bvalid   = (w_state == W_DONE);

  // Standard AXI4 256-bit (32 B/beat) INCR burst sideband Tie-offs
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

    .io_m_axi_arAddr (core_araddr),
    .io_m_axi_arLen  (core_arlen),
    .io_m_axi_arValid(core_arvalid),
    .io_m_axi_arReady(core_arready),
    .io_m_axi_rData  (core_rdata),
    .io_m_axi_rValid (core_rvalid),
    .io_m_axi_rReady (core_rready),
    .io_m_axi_rLast  (core_rlast),

    .io_m_axi_awAddr (core_awaddr),
    .io_m_axi_awLen  (core_awlen),
    .io_m_axi_awValid(core_awvalid),
    .io_m_axi_awReady(core_awready),
    .io_m_axi_wData  (core_wdata),
    .io_m_axi_wValid (core_wvalid),
    .io_m_axi_wReady (core_wready),
    .io_m_axi_wLast  (core_wlast),
    .io_m_axi_bValid (core_bvalid),
    .io_m_axi_bReady (core_bready),

    .io_ledBusy      (led_busy),
    .io_ledDone      (led_done),
    .io_ledHeartbeat (led_heartbeat),
    .io_ledStage     (led_stage)
  );

endmodule
