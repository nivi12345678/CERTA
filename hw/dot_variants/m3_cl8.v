// ============================================================================
// certa_dot_unit.v  --  VARIANT M3-CL8 "M3 with 8-DSP chains (fewer LUT adders, longer skew)"
// ----------------------------------------------------------------------------
//  Same math as M2 (dot = (sum qh*op) << 14 + sum ql*op), but the additions
//  are done INSIDE the DSP blocks: lanes are grouped in chains of CL DSPs;
//  each DSP computes  P_k = qh_k*op_k + P_(k-1)  using its built-in adder and
//  the dedicated PCIN/PCOUT cascade wire (no LUTs). Lane k of a chain is fed
//  k cycles late ("systolic skew") so the running sum meets its product.
//  Only the 16 chain outputs per half are added in LUTs.        Bit-exact.
//  Latency: 6 + CL cycles (10 for CL = 4). One result per cycle.
// ============================================================================
module certa_dot_unit #(
    parameter D = 64, parameter QW = 16, parameter OW = 17, parameter EW = 4,
    parameter SW = 56, parameter TAGW = 32, parameter CL = 8
)(
    input  wire clk, input wire rst, input wire in_valid,
    input  wire [D*QW-1:0] q_flat, input wire [D*OW-1:0] op_flat, input wire [D*EW-1:0] e_flat,
    input  wire [TAGW-1:0] in_tag,
    output reg out_valid, output reg signed [SW-1:0] out_dot, output reg [TAGW-1:0] out_tag
);
    localparam SQ = QW + 15, LB = 14, HW = SQ - LB;     // 31, 14, 17
    localparam NC = D / CL;                             // number of chains per half
    localparam AW = 48;                                 // DSP accumulator width
    localparam LAT = 6 + CL;

    // ---- input register (all lanes)
    reg [D*OW-1:0] op_r; reg [D*EW-1:0] e_r;
    always @(posedge clk) begin op_r <= op_flat; e_r <= e_flat; end

    wire signed [AW-1:0] hc [0:NC-1];   // chain outputs, high half
    wire signed [AW-1:0] lc [0:NC-1];   // chain outputs, low half

    genvar c, k;
    generate
    for (c = 0; c < NC; c = c + 1) begin : chain
        wire signed [AW-1:0] hp [0:CL-1];
        wire signed [AW-1:0] lp [0:CL-1];
        for (k = 0; k < CL; k = k + 1) begin : lane
            localparam integer d = c*CL + k;
            // systolic skew: delay this lane's op and exponent by k cycles
            wire [OW+EW-1:0] din = {op_r[d*OW +: OW], e_r[d*EW +: EW]};
            wire [OW+EW-1:0] dk;
            if (k == 0) begin : noskew
                assign dk = din;
            end else begin : skew
                reg [OW+EW-1:0] dl [1:k];
                integer s;
                always @(posedge clk) begin
                    dl[1] <= din;
                    for (s = 2; s <= k; s = s + 1) dl[s] <= dl[s-1];
                end
                assign dk = dl[k];
            end
            wire [OW-1:0] opk = dk[EW +: OW];
            wire [EW-1:0] ek  = dk[0 +: EW];
            wire signed [SQ-1:0] qsk = $signed(q_flat[d*QW +: QW]) <<< ek;
            // DSP: A/B registers, M register, P register with cascade add
            reg signed [HW-1:0] a_h; reg signed [LB:0] a_l; reg signed [OW-1:0] b;
            reg signed [AW-1:0] m_h, m_l, p_h, p_l;
            always @(posedge clk) begin
                a_h <= qsk >>> LB; a_l <= {1'b0, qsk[LB-1:0]}; b <= opk;
                m_h <= a_h * b;    m_l <= a_l * b;
            end
            if (k == 0) begin : first
                always @(posedge clk) begin p_h <= m_h; p_l <= m_l; end
            end else begin : next
                always @(posedge clk) begin p_h <= m_h + hp[k-1]; p_l <= m_l + lp[k-1]; end
            end
            assign hp[k] = p_h;
            assign lp[k] = p_l;
        end
        assign hc[c] = hp[CL-1];
        assign lc[c] = lp[CL-1];
    end
    endgenerate

    // ---- LUT adder tree over chain outputs: groups of 4, then total, then join
    localparam NQ = (NC + 3) / 4;
    reg signed [AW-1:0] hq [0:NQ-1]; reg signed [AW-1:0] lq [0:NQ-1];
    reg signed [AW-1:0] hs, ls, H, L;
    integer g, j;
    always @(posedge clk) begin
        for (g = 0; g < NQ; g = g + 1) begin
            hs = 0; ls = 0;
            for (j = 0; j < 4; j = j + 1) if (g*4 + j < NC) begin hs = hs + hc[g*4+j]; ls = ls + lc[g*4+j]; end
            hq[g] <= hs; lq[g] <= ls;
        end
        hs = 0; ls = 0;
        for (g = 0; g < NQ; g = g + 1) begin hs = hs + hq[g]; ls = ls + lq[g]; end
        H <= hs; L <= ls;
        out_dot <= ($signed({{(SW-AW){H[AW-1]}}, H}) <<< LB) + $signed({{(SW-AW){L[AW-1]}}, L});
    end

    // ---- valid / tag travel alongside
    reg [LAT-1:0] vsh; reg [TAGW-1:0] tsh [0:LAT-1];
    integer t;
    always @(posedge clk) begin
        vsh <= rst ? {LAT{1'b0}} : {vsh[LAT-2:0], in_valid};
        tsh[0] <= in_tag;
        for (t = 1; t < LAT; t = t + 1) tsh[t] <= tsh[t-1];
        out_valid <= rst ? 1'b0 : vsh[LAT-2];
        out_tag   <= tsh[LAT-2];
    end
endmodule
