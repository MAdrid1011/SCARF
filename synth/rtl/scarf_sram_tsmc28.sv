// TSMC 28 nm HPC+ SRAM Macro Bindings for SCARF On-Chip Buffers & Tile SRAMs.
// Main 448 KB on-chip scratchpads (WeightBuffer 128 KB, FeatureBuffer 256 KB,
// TileBuffer 64 KB) map to high-density TSMC 28 nm L2 Single-Port SRAM macros
// (TS1N28HPCPL2SVTB4096X64M4MWBASO / TS1N28HPCPL2SVTB2048X64M4MWBASO, matching
// Paper Table IV 1.26 mm^2), while small tile/GGU FIFOs map to DP-SRAM macros.

module mem_4096x256 (
    input  [11:0]  R0_addr,
    input          R0_en,
    input          R0_clk,
    output [255:0] R0_data,
    input  [11:0]  W0_addr,
    input          W0_en,
    input          W0_clk,
    input  [255:0] W0_data
);
    // 4 width columns of TS1N28HPCPL2SVTB4096X64M4MWBASO (32 KB each = 128 KB SP-SRAM)
    wire        sp_en   = R0_en || W0_en;
    wire        sp_web  = !W0_en;
    wire [11:0] sp_addr = W0_en ? W0_addr : R0_addr;

    genvar c;
    generate
        for (c = 0; c < 4; c = c + 1) begin : g_col
            TS1N28HPCPL2SVTB4096X64M4MWBASO u_sram (
                .SLP(1'b0), .SD(1'b0),
                .CLK(R0_clk), .CEB(!sp_en), .WEB(sp_web),
                .CEBM(1'b1), .WEBM(1'b1), .AWT(1'b0),
                .A(sp_addr), .D(W0_data[c*64 +: 64]),
                .BWEB(64'h0),
                .AM(12'h0), .DM(64'h0), .BWEBM(64'hFFFF_FFFF_FFFF_FFFF),
                .BIST(1'b0),
                .Q(R0_data[c*64 +: 64])
            );
        end
    endgenerate
endmodule

module mem_2048x256 (
    input  [10:0]  R0_addr,
    input          R0_en,
    input          R0_clk,
    output [255:0] R0_data,
    input  [10:0]  W0_addr,
    input          W0_en,
    input          W0_clk,
    input  [255:0] W0_data
);
    // 4 width columns of TS1N28HPCPL2SVTB2048X64M4MWBASO (16 KB each = 64 KB SP-SRAM)
    wire        sp_en   = R0_en || W0_en;
    wire        sp_web  = !W0_en;
    wire [10:0] sp_addr = W0_en ? W0_addr : R0_addr;

    genvar c;
    generate
        for (c = 0; c < 4; c = c + 1) begin : g_col
            TS1N28HPCPL2SVTB2048X64M4MWBASO u_sram (
                .SLP(1'b0), .SD(1'b0),
                .CLK(R0_clk), .CEB(!sp_en), .WEB(sp_web),
                .CEBM(1'b1), .WEBM(1'b1), .AWT(1'b0),
                .A(sp_addr), .D(W0_data[c*64 +: 64]),
                .BWEB(64'h0),
                .AM(11'h0), .DM(64'h0), .BWEBM(64'hFFFF_FFFF_FFFF_FFFF),
                .BIST(1'b0),
                .Q(R0_data[c*64 +: 64])
            );
        end
    endgenerate
endmodule

module mem_128x256 (
    input  [6:0]   R0_addr,
    input          R0_en,
    input          R0_clk,
    output [255:0] R0_data,
    input  [6:0]   W0_addr,
    input          W0_en,
    input          W0_clk,
    input  [255:0] W0_data
);
    // 4 width columns of TSDN28HPCPA256X64M4FW (4 KB Tile / GGU Writeback SRAM)
    wire same_addr = (R0_addr == W0_addr);
    wire rd_here   = R0_en && !(same_addr && W0_en);
    genvar c;
    generate
        for (c = 0; c < 4; c = c + 1) begin : g_col
            TSDN28HPCPA256X64M4FW u_sram (
                .CLKA(R0_clk), .CEBA(!rd_here), .WEBA(1'b1),
                .AA({1'b0, R0_addr}), .BWEBA(64'hFFFF_FFFF_FFFF_FFFF), .DA(64'h0),
                .QA(R0_data[c*64 +: 64]),
                .CLKB(W0_clk), .CEBB(!W0_en), .WEBB(1'b0),
                .AB({1'b0, W0_addr}), .BWEBB(64'h0), .DB(W0_data[c*64 +: 64]),
                .QB(), .RTSEL(2'b01), .WTSEL(2'b01), .VG(1'b1), .VS(1'b1)
            );
        end
    endgenerate
endmodule

module descMem_64x597 (
    input  [5:0]   R0_addr,
    input          R0_en,
    input          R0_clk,
    output [596:0] R0_data,
    input  [5:0]   W0_addr,
    input          W0_en,
    input          W0_clk,
    input  [596:0] W0_data
);
    // 10 width columns of TSDN28HPCPA256X64M4FW (640b wide >= 597b)
    wire [639:0] w_pad = {43'h0, W0_data};
    wire [639:0] r_pad;
    wire same_addr = (R0_addr == W0_addr);
    wire rd_here   = R0_en && !(same_addr && W0_en);
    genvar c;
    generate
        for (c = 0; c < 10; c = c + 1) begin : g_col
            TSDN28HPCPA256X64M4FW u_sram (
                .CLKA(R0_clk), .CEBA(!rd_here), .WEBA(1'b1),
                .AA({2'b00, R0_addr}), .BWEBA(64'hFFFF_FFFF_FFFF_FFFF), .DA(64'h0),
                .QA(r_pad[c*64 +: 64]),
                .CLKB(W0_clk), .CEBB(!W0_en), .WEBB(1'b0),
                .AB({2'b00, W0_addr}), .BWEBB(64'h0), .DB(w_pad[c*64 +: 64]),
                .QB(), .RTSEL(2'b01), .WTSEL(2'b01), .VG(1'b1), .VS(1'b1)
            );
        end
    endgenerate
    assign R0_data = r_pad[596:0];
endmodule

module mem_128x16 (
    input  [6:0]  R0_addr,
    input         R0_en,
    input         R0_clk,
    output [15:0] R0_data,
    input  [6:0]  W0_addr,
    input         W0_en,
    input         W0_clk,
    input  [15:0] W0_data
);
    // 1 x TSDN28HPCPA256X64M4FW (costScoreMem / depthCandMem)
    wire [63:0] r_pad;
    wire same_addr = (R0_addr == W0_addr);
    wire rd_here   = R0_en && !(same_addr && W0_en);
    TSDN28HPCPA256X64M4FW u_sram (
        .CLKA(R0_clk), .CEBA(!rd_here), .WEBA(1'b1),
        .AA({1'b0, R0_addr}), .BWEBA(64'hFFFF_FFFF_FFFF_FFFF), .DA(64'h0),
        .QA(r_pad),
        .CLKB(W0_clk), .CEBB(!W0_en), .WEBB(1'b0),
        .AB({1'b0, W0_addr}), .BWEBB(64'h0), .DB({48'h0, W0_data}),
        .QB(), .RTSEL(2'b01), .WTSEL(2'b01), .VG(1'b1), .VS(1'b1)
    );
    assign R0_data = r_pad[15:0];
endmodule
