// ============================================================================
// certa_dot_unit.v  --  VARIANT M2 "q-side shift + hi/lo split"
// ----------------------------------------------------------------------------
//  qs = q << c  (31 bits) is split:  qs = qh * 2^14 + ql
//      qh = qs >>> 14   (signed 17 bits)      ql = qs[13:0]  (unsigned 14 bits)
//  Each half fits ONE DSP multiplier (27x18):  qh*op (34 b)  and  ql*op (32 b).
//  The two halves are summed separately (narrower adders: 40 b / 38 b instead
//  of 54 b) and joined at the end:  dot = (H << 14) + L.   Bit-exact.
//  Latency: 5 cycles (shift | 2 multiplies | partial sums | totals | join).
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
    localparam SQ = QW + 15, LB = 14, HW = SQ - LB;     // 31, 14, 17
    localparam PH = HW + OW, PL = LB + 1 + OW;          // 34, 32
    localparam G = 8, NG = D / G;
    integer i, gi, li, k;

    reg signed [HW-1:0] qh [0:D-1]; reg signed [LB:0] ql [0:D-1]; reg signed [OW-1:0] op0 [0:D-1];
    reg signed [SQ-1:0] qsv; reg v0; reg [TAGW-1:0] t0;
    always @(posedge clk) begin
        v0 <= rst ? 1'b0 : in_valid; t0 <= in_tag;
        for (i = 0; i < D; i = i + 1) begin
            qsv    = $signed(q_flat[i*QW +: QW]) <<< e_flat[i*EW +: EW];
            qh[i]  <= qsv >>> LB;
            ql[i]  <= {1'b0, qsv[LB-1:0]};
            op0[i] <= op_flat[i*OW +: OW];
        end
    end

    reg signed [PH-1:0] ph [0:D-1]; reg signed [PL-1:0] pl [0:D-1]; reg v1; reg [TAGW-1:0] t1;
    always @(posedge clk) begin
        v1 <= rst ? 1'b0 : v0; t1 <= t0;
        for (i = 0; i < D; i = i + 1) begin ph[i] <= qh[i] * op0[i]; pl[i] <= ql[i] * op0[i]; end
    end

    reg signed [PH+2:0] hpart [0:NG-1]; reg signed [PL+2:0] lpart [0:NG-1];
    reg signed [PH+2:0] ha; reg signed [PL+2:0] la; reg v2; reg [TAGW-1:0] t2;
    always @(posedge clk) begin
        v2 <= rst ? 1'b0 : v1; t2 <= t1;
        for (gi = 0; gi < NG; gi = gi + 1) begin
            ha = 0; la = 0;
            for (li = 0; li < G; li = li + 1) begin ha = ha + ph[gi*G+li]; la = la + pl[gi*G+li]; end
            hpart[gi] <= ha; lpart[gi] <= la;
        end
    end

    reg signed [PH+5:0] H, hs; reg signed [PL+5:0] L, ls; reg v3; reg [TAGW-1:0] t3;
    always @(posedge clk) begin
        v3 <= rst ? 1'b0 : v2; t3 <= t2;
        hs = 0; ls = 0;
        for (k = 0; k < NG; k = k + 1) begin hs = hs + hpart[k]; ls = ls + lpart[k]; end
        H <= hs; L <= ls;
    end

    always @(posedge clk) begin
        out_valid <= rst ? 1'b0 : v3; out_tag <= t3;
        out_dot   <= ($signed({{(SW-PH-6){H[PH+5]}}, H}) <<< LB) + $signed({{(SW-PL-6){L[PL+5]}}, L});
    end
endmodule
