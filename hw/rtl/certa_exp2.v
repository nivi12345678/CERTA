// ============================================================================
// certa_exp2.v  --  directed-rounding exponential  2^(-nd * 2^-31) * 2^24
// ----------------------------------------------------------------------------
//  nd  : distance BELOW the reference, in score units of 2^-31 (log2 units), >= 0
//  UP=1: result rounded UP   (>= true value)  -> bound engine (skipped-mass bounds)
//  UP=0: result rounded DOWN (<= true value)  -> certifier (real kept mass)
//  Method: 2^x = 2^-(I+fnz) * 2^(g/2^31); top 6 bits of g index a 64-entry LUT,
//          then a right shift by (I+fnz), with ceil (UP) or floor (DN) rounding.
//  Combinational. Matches exp2_dir() in python/certa_golden.py bit for bit.
// ============================================================================
module certa_exp2 #(
    parameter UP = 1
)(
    input  wire [63:0] nd,
    output reg  [25:0] val
);
    wire [32:0] I   = nd[63:31];
    wire [30:0] F   = nd[30:0];
    wire        fnz = |F;
    wire [31:0] g   = fnz ? (32'h8000_0000 - {1'b0, F}) : 32'd0;   // < 2^31
    wire [5:0]  idx = g[30:25];
    wire [33:0] sh  = {1'b0, I} + {33'd0, fnz};

    wire [25:0] lut_up, lut_dn;
    certa_exp2_lut u_lut (.idx(idx), .up(lut_up), .dn(lut_dn));

    reg [26:0] tmp;
    always @(*) begin
        tmp = 27'd0;                                           // default: no latch
        if (UP != 0) begin
            if (sh >= 34'd26) begin
                val = 26'd1;                                   // tiny but never zero (safe)
            end else begin
                tmp = {1'b0, lut_up} + ((27'd1 << sh[4:0]) - 27'd1);
                val = tmp >> sh[4:0];                          // ceil(lut / 2^sh)
            end
        end else begin
            tmp = 27'd0;
            if (sh >= 34'd26) val = 26'd0;
            else              val = lut_dn >> sh[4:0];
        end
    end
endmodule
