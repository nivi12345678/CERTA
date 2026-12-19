// ============================================================================
// certa_bound_engine.v  --  PHASE A: one quick 8-bit glance at EVERY key
// ----------------------------------------------------------------------------
//  For each key (one per cycle, streaming):
//    1. read only the HIGH 8-bit plane of its BFP16 mantissas + block exponents
//    2. u = sum_d q_d * ((hi_d + [q_d>0]) << 8) << c_d        (shared dot unit)
//       -> guaranteed u >= real score s  (truncation is one-sided; exact integers)
//    3. running reference ref = max ceil(u / 2^31)            (integer log2 units)
//    4. key mass bound m = exp2_UP(ref*2^31 - u)              (rounded UP)
//    5. block mass M = ceil_shift(M, ref moved) + m ; block max Ub
//  At the last key of each block it writes block metadata:
//       { M' = ceil(M * rf / 256) , ref at that time , floor(Ub / 2^31) }
//  rf = tight2 V-range factor (Q0.8, rounded up by software).
//  Matches PHASE A of python/certa_golden.py bit for bit.
// ============================================================================
module certa_bound_engine #(
    parameter D    = 64,
    parameter QW   = 16,
    parameter OW   = 17,
    parameter EW   = 4,
    parameter SW   = 56,
    parameter TAGW = 32,
    parameter KAW  = 13,     // key address bits   (8192 keys)
    parameter BAW  = 10      // block address bits (1024 blocks)
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 start,
    input  wire [KAW:0]         num_keys,
    input  wire [D*QW-1:0]      q_flat,
    // ---- KV memory (high bit-plane, exponents, V-range factor), sync read
    output reg                  khi_en,
    output reg  [KAW-1:0]       khi_addr,
    input  wire [D*8-1:0]       khi_data,
    output reg                  kexp_en,
    output reg  [BAW-1:0]       kexp_addr,
    input  wire [D*EW-1:0]      kexp_data,
    output reg                  rf_en,
    output reg  [BAW-1:0]       rf_addr,
    input  wire [8:0]           rf_data,
    // ---- shared dot unit
    output wire                 dot_in_valid,
    output wire [D*OW-1:0]      dot_op_flat,
    output wire [D*EW-1:0]      dot_e_flat,
    output wire [TAGW-1:0]      dot_in_tag,
    input  wire                 dot_out_valid,
    input  wire signed [SW-1:0] dot_out,
    input  wire [TAGW-1:0]      dot_out_tag,
    // ---- block metadata write
    output reg                  meta_we,
    output reg  [BAW-1:0]       meta_waddr,
    output reg  [79:0]          meta_wdata,
    // ---- status
    output reg                  done,
    output reg  signed [23:0]   ref_final
);
    // ------------------------------------------------ issue: one key per cycle
    //  cycle P0: memory read request (en/addr) + request tag (p_*)
    //  cycle P1: memory data valid, tag moved to d_*  -> operands built, sent to dot unit
    reg           issuing;
    reg [KAW:0]   kiss;
    reg           p_valid, d_valid;
    reg [KAW-1:0] p_key,   d_key;
    reg           p_last,  d_last;
    reg [8:0]     rf_hold;

    wire [KAW:0] nk_m1 = num_keys - 1'b1;

    always @(posedge clk) begin
        if (rst) begin
            issuing <= 1'b0; kiss <= 0; p_valid <= 1'b0; d_valid <= 1'b0;
            khi_en <= 1'b0; kexp_en <= 1'b0; rf_en <= 1'b0;
        end else begin
            khi_en <= 1'b0; kexp_en <= 1'b0; rf_en <= 1'b0;
            p_valid <= 1'b0;
            d_valid <= p_valid; d_key <= p_key; d_last <= p_last;
            if (start) begin
                issuing <= 1'b1; kiss <= 0;
            end else if (issuing) begin
                khi_en    <= 1'b1; khi_addr  <= kiss[KAW-1:0];
                kexp_en   <= 1'b1; kexp_addr <= kiss[KAW-1:3];
                rf_en     <= (kiss[2:0] == 3'd0); rf_addr <= kiss[KAW-1:3];
                p_valid   <= 1'b1;
                p_key     <= kiss[KAW-1:0];
                p_last    <= (kiss[2:0] == 3'd7) || (kiss == nk_m1);
                if (kiss == nk_m1) issuing <= 1'b0;
                kiss <= kiss + 1'b1;
            end
        end
    end

    // ------------------------------------------------ build bound operands (data cycle)
    wire d_first = (d_key[2:0] == 3'd0);
    wire [8:0] rf_cur = d_first ? rf_data : rf_hold;
    always @(posedge clk) if (d_valid && d_first) rf_hold <= rf_data;

    genvar gd;
    generate
        for (gd = 0; gd < D; gd = gd + 1) begin : g_op
            wire signed [QW-1:0] qd  = q_flat[gd*QW +: QW];
            wire signed [7:0]    hid = khi_data[gd*8 +: 8];
            wire signed [8:0]    hp  = {hid[7], hid} + {8'd0, (qd > 0)};   // hi + [q>0]
            assign dot_op_flat[gd*OW +: OW] = {hp, 8'd0};                   // << 8
        end
    endgenerate
    assign dot_e_flat   = kexp_data;
    assign dot_in_valid = d_valid;
    assign dot_in_tag   = {{(TAGW-KAW-10){1'b0}}, rf_cur, d_last, d_key};

    // ------------------------------------------------ accumulate (when dot result returns)
    // Timing fix (v2): split into 3 pipeline stages so no single clock tick
    // has to do everything.
    //   Stage A : register dot result, compute ceil(u/2^31)        (no feedback)
    //   Stage B : running max / exp2 / rescale  (the feedback loop)
    //   Stage C : multiply by range factor, write metadata         (no feedback)
    // Same maths as before, results just come out 2 ticks later.

    // ---- Stage A
    reg                  a_valid;
    reg  signed [SW-1:0] a_u;
    reg  signed [23:0]   a_kc;
    reg  [TAGW-1:0]      a_tag;
    wire signed [SW-1:0] kc_w = (dot_out + 56'sd2147483647) >>> 31;
    always @(posedge clk) begin
        if (rst || start) a_valid <= 1'b0;
        else              a_valid <= dot_out_valid;
        a_u   <= dot_out;
        a_kc  <= kc_w[23:0];
        a_tag <= dot_out_tag;
    end

    wire [KAW-1:0] t_key   = a_tag[KAW-1:0];
    wire           t_last  = a_tag[KAW];
    wire [8:0]     t_rf    = a_tag[KAW+9:KAW+1];
    wire           t_first = (t_key[2:0] == 3'd0);

    reg                ref_valid;
    reg  signed [23:0] ref;
    reg         [31:0] Macc;
    reg  signed [SW-1:0] Ub;
    reg         [KAW:0]  nrecv;

    wire signed [SW-1:0] u       = a_u;
    wire signed [23:0]   kc      = a_kc;
    wire signed [23:0]   ref_new = (!ref_valid || kc > ref) ? kc : ref;
    wire        [23:0]   delta   = ref_valid ? (ref_new - ref) : 24'd0;
    wire signed [63:0]   nd_s    = ({{40{ref_new[23]}}, ref_new} <<< 31) - {{(64-SW){u[SW-1]}}, u};
    wire        [25:0]   m_up;
    certa_exp2 #(.UP(1)) u_exp_up (.nd(nd_s), .val(m_up));

    // ceil_shift(Macc, delta)
    reg [63:0] cs_tmp;
    reg [31:0] Macc_sh;
    always @(*) begin
        cs_tmp = 64'd0;
        if (delta == 24'd0)       Macc_sh = Macc;
        else if (delta >= 24'd40) Macc_sh = (Macc != 0) ? 32'd1 : 32'd0;
        else begin
            cs_tmp  = {32'd0, Macc} + ((64'd1 << delta[5:0]) - 64'd1);
            Macc_sh = cs_tmp >> delta[5:0];
        end
    end
    wire [31:0]          Macc_new = t_first ? {6'd0, m_up} : (Macc_sh + {6'd0, m_up});
    wire signed [SW-1:0] Ub_new   = t_first ? u : ((u > Ub) ? u : Ub);

    // ---- Stage B registers -> Stage C
    reg                  c_we, c_done;
    reg  [KAW-4:0]       c_addr;
    reg  [31:0]          c_M;
    reg  [8:0]           c_rf;
    reg  signed [23:0]   c_ref;
    reg  signed [SW-1:0] c_ub;

    always @(posedge clk) begin
        if (rst) begin
            ref_valid <= 1'b0; nrecv <= 0; c_we <= 1'b0; c_done <= 1'b0;
        end else begin
            c_we <= 1'b0; c_done <= 1'b0;
            if (start) begin
                ref_valid <= 1'b0; nrecv <= 0;
            end else if (a_valid) begin
                ref       <= ref_new;
                ref_valid <= 1'b1;
                Macc      <= Macc_new;
                Ub        <= Ub_new;
                nrecv     <= nrecv + 1'b1;
                c_we      <= t_last;
                c_addr    <= t_key[KAW-1:3];
                c_M       <= Macc_new;
                c_rf      <= t_rf;
                c_ub      <= Ub_new;
                c_ref     <= ref_new;
                c_done    <= (nrecv + 1'b1 == num_keys);
            end
        end
    end

    // ---- Stage C : multiply (DSP) + write
    wire [40:0]          Mrf    = c_M * c_rf + 41'd255;
    wire [31:0]          Mprime = Mrf[40:8];
    wire signed [SW-1:0] ubf_w  = c_ub >>> 31;
    always @(posedge clk) begin
        if (rst) begin
            done <= 1'b0; meta_we <= 1'b0;
        end else begin
            meta_we <= c_we;
            done    <= c_done;
            if (c_we) begin
                meta_waddr <= c_addr;
                meta_wdata <= {Mprime, c_ref, ubf_w[23:0]};
            end
            if (c_done) ref_final <= c_ref;
        end
    end
endmodule
