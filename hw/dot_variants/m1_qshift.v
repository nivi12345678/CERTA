// ============================================================================
// certa_dot_unit.v  --  VARIANT M1 "q-side shift"
// ----------------------------------------------------------------------------
//  Same result, bit for bit:  dot = sum_d (q_d << c_d) * op_d   ( == sum q*op<<c )
//  Change vs baseline: the per-channel exponent shift is applied to the 16-bit
//  query (-> 31 bits) BEFORE the multiply, instead of to the 33-bit product.
//  Narrower shifters (16-bit in, not 33-bit) -> fewer LUTs. The 31x17 multiply
//  is left for Vivado to map (it uses 2 DSPs per lane).
//  Latency: 4 cycles (shift | multiply | 8 partial sums | final sum).
// ============================================================================
module certa_dot_unit #(
    parameter D = 64, parameter QW = 16, parameter OW = 17, parameter EW = 4,
    parameter SW = 56, parameter TAGW = 32
)(
    input  wire clk, input wire rst, input wire in_valid,
    input  wire [D*QW-1:0] q_flat, input wire [D*OW-1:0] op_flat, input wire [D*EW-1:0] e_flat,
    input  wire [TAGW-1:0] in_tag,
    output reg out_valid, output reg signed [SW-1:0] out_dot, output reg [TAGW-1:0] out_tag
);
    localparam SQ = QW + 15;          // 31-bit shifted query
    localparam PW = SQ + OW;          // 48-bit product
    localparam G = 8, NG = D / G;
    integer i, gi, li, k;

    reg signed [SQ-1:0] qs [0:D-1]; reg signed [OW-1:0] op0 [0:D-1];
    reg v0; reg [TAGW-1:0] t0;
    always @(posedge clk) begin
        v0 <= rst ? 1'b0 : in_valid; t0 <= in_tag;
        for (i = 0; i < D; i = i + 1) begin
            qs[i]  <= $signed(q_flat[i*QW +: QW]) <<< e_flat[i*EW +: EW];
            op0[i] <= op_flat[i*OW +: OW];
        end
    end

    reg signed [PW-1:0] prod [0:D-1]; reg v1; reg [TAGW-1:0] t1;
    always @(posedge clk) begin
        v1 <= rst ? 1'b0 : v0; t1 <= t0;
        for (i = 0; i < D; i = i + 1) prod[i] <= qs[i] * op0[i];
    end

    reg signed [PW+2:0] part [0:NG-1]; reg signed [PW+2:0] acc; reg v2; reg [TAGW-1:0] t2;
    always @(posedge clk) begin
        v2 <= rst ? 1'b0 : v1; t2 <= t1;
        for (gi = 0; gi < NG; gi = gi + 1) begin
            acc = 0;
            for (li = 0; li < G; li = li + 1) acc = acc + prod[gi*G+li];
            part[gi] <= acc;
        end
    end

    reg signed [SW-1:0] tot;
    always @(posedge clk) begin
        out_valid <= rst ? 1'b0 : v2; out_tag <= t2;
        tot = 0;
        for (k = 0; k < NG; k = k + 1) tot = tot + part[k];
        out_dot <= tot;
    end
endmodule
