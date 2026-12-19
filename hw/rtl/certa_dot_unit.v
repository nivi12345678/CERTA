// ============================================================================
// certa_dot_unit.v  --  64-lane dot product with per-channel BFP exponent shift
// ----------------------------------------------------------------------------
//  dot = sum_d  q_d * op_d << c_d
//    q_d  : int16  (query, log2-scaled, QF=10)
//    op_d : int17  (bound mode: (hi+[q>0])<<8   |  exact mode: hi*256+lo)
//    c_d  : uint4  (per block, per channel exponent code)
//  SHARED by the bound engine (phase A) and the certifier (phase B):
//  both produce scores in the SAME integer unit (2^-31 log2 units).
//  Pipeline: 3 stages (multiply | shift + 8 partial sums | final sum).
//  A TAG travels alongside each item so the controller knows which key it was.
// ============================================================================
module certa_dot_unit #(
    parameter D    = 64,
    parameter QW   = 16,
    parameter OW   = 17,
    parameter EW   = 4,
    parameter SW   = 56,     // output width (signed)
    parameter TAGW = 32
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 in_valid,
    input  wire [D*QW-1:0]      q_flat,
    input  wire [D*OW-1:0]      op_flat,
    input  wire [D*EW-1:0]      e_flat,
    input  wire [TAGW-1:0]      in_tag,
    output reg                  out_valid,
    output reg  signed [SW-1:0] out_dot,
    output reg  [TAGW-1:0]      out_tag
);
    localparam PW = QW + OW;              // 33-bit products
    localparam XW = PW + 15;              // 48 bits after max shift
    localparam G  = 8;                    // lanes per partial-sum group
    localparam NG = D / G;

    // ---------------- stage 1: multiply
    reg signed [PW-1:0] prod   [0:D-1];
    reg        [EW-1:0] sh1    [0:D-1];
    reg                 v1;
    reg        [TAGW-1:0] t1;
    integer i;
    always @(posedge clk) begin
        v1 <= rst ? 1'b0 : in_valid;
        t1 <= in_tag;
        for (i = 0; i < D; i = i + 1) begin
            prod[i] <= $signed(q_flat[i*QW +: QW]) * $signed(op_flat[i*OW +: OW]);
            sh1[i]  <= e_flat[i*EW +: EW];
        end
    end

    // ---------------- stage 2: per-channel shift, 8 partial sums
    reg signed [XW+2:0] part [0:NG-1];
    reg                 v2;
    reg        [TAGW-1:0] t2;
    integer gi, li;
    reg signed [XW+2:0] acc;
    reg signed [XW-1:0] shv;
    always @(posedge clk) begin
        v2 <= rst ? 1'b0 : v1;
        t2 <= t1;
        for (gi = 0; gi < NG; gi = gi + 1) begin
            acc = 0;
            for (li = 0; li < G; li = li + 1) begin
                shv = $signed(prod[gi*G+li]) <<< sh1[gi*G+li];
                acc = acc + shv;
            end
            part[gi] <= acc;
        end
    end

    // ---------------- stage 3: final sum
    integer k;
    reg signed [SW-1:0] tot;
    always @(posedge clk) begin
        out_valid <= rst ? 1'b0 : v2;
        out_tag   <= t2;
        tot = 0;
        for (k = 0; k < NG; k = k + 1) tot = tot + part[k];
        out_dot <= tot;
    end
endmodule
