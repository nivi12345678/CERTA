// ============================================================================
// certa_ram.v  --  simple dual-port RAM (1 write port, 1 synchronous read port)
// ----------------------------------------------------------------------------
//  Read data appears ONE cycle after re/raddr (maps to FPGA block RAM / ASIC SRAM).
//  Used for on-chip block metadata, aligned bounds and the processing order.
// ============================================================================
module certa_ram #(
    parameter AW = 10,
    parameter DW = 32
)(
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [DW-1:0] wdata,
    input  wire          re,
    input  wire [AW-1:0] raddr,
    output reg  [DW-1:0] rdata
);
    reg [DW-1:0] mem [0:(1<<AW)-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (re) rdata <= mem[raddr];
    end
endmodule
