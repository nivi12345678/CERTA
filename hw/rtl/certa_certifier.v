// ============================================================================
// certa_certifier.v  --  PHASE B: read blocks in order until the error is PROVEN <= eps
// ----------------------------------------------------------------------------
//  Order: block 0 (sink), block nb-1 (local), then the bucket order from the order unit.
//  For each block:
//    1. fetch FULL keys (high + low bit-plane) -> exact score s (shared dot unit)
//    2. real mass  Lb = sum exp2_DOWN(ref_final*2^31 - s)     (rounded DOWN)
//    3. L += Lb ;  S -= Mf[block]                             (S = bound on unread weight)
//    4. CERTIFICATE:  (S << 17) <= L * eps_fx   ->  STOP: all remaining blocks skipped
//  If every block gets read, the result is exact attention (fallback, flag set).
//
//  v2 (speed fix 1): ISSUE and CHECK are decoupled.
//    * The ISSUER streams keys of block i+1 while block i's scores are still in the
//      pipeline (1 key per cycle + 1 header cycle per block, instead of ~19 cycles).
//      The next block id and its bound Mf are prefetched; (blk, Mf) travel in a small FIFO.
//    * The CHECKER sees the scores in issue order, closes a block on its last key,
//      and runs the certificate one cycle later (same arithmetic as v1, registered).
//    * When the certificate fires, the issuer stops; keys already issued for the next
//      block (speculative) are drained and ignored -- they are never reported as kept.
//  Kept list, S_final, L_final, fallback flag: identical to v1 and to python/certa_golden.py.
// ============================================================================
module certa_certifier #(
    parameter D    = 64,
    parameter QW   = 16,
    parameter OW   = 17,
    parameter EW   = 4,
    parameter SW   = 56,
    parameter TAGW = 32,
    parameter KAW  = 13,
    parameter BAW  = 10
)(
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 start,
    input  wire [KAW:0]         num_keys,
    input  wire [BAW:0]         nb,
    input  wire signed [23:0]   ref_final,
    input  wire [16:0]          eps_fx,
    input  wire [39:0]          S_total,
    // ---- order RAM + aligned bounds RAM (sync read)
    output reg                  ord_re,
    output reg  [BAW-1:0]       ord_raddr,
    input  wire [BAW-1:0]       ord_rdata,
    output reg                  mf_re,
    output reg  [BAW-1:0]       mf_raddr,
    input  wire [31:0]          mf_rdata,
    // ---- KV memory (both bit-planes + exponents), sync read
    output reg                  khi_en,
    output reg  [KAW-1:0]       khi_addr,
    input  wire [D*8-1:0]       khi_data,
    output reg                  klo_en,
    output reg  [KAW-1:0]       klo_addr,
    input  wire [D*8-1:0]       klo_data,
    output reg                  kexp_en,
    output reg  [BAW-1:0]       kexp_addr,
    input  wire [D*EW-1:0]      kexp_data,
    // ---- shared dot unit
    output wire                 dot_in_valid,
    output wire [D*OW-1:0]      dot_op_flat,
    output wire [D*EW-1:0]      dot_e_flat,
    output wire [TAGW-1:0]      dot_in_tag,
    input  wire                 dot_out_valid,
    input  wire signed [SW-1:0] dot_out,
    input  wire [TAGW-1:0]      dot_out_tag,
    // ---- results
    output reg                  keep_valid,
    output reg  [BAW-1:0]       keep_blk,
    output reg  [BAW:0]         n_kept,
    output reg                  exact_fallback,
    output reg  [39:0]          S_final,
    output reg  [39:0]          L_final,
    output reg                  done
);
    wire [BAW:0] nb_m1  = nb - 1'b1;
    wire [1:0]   nforce = (nb == 1) ? 2'd1 : 2'd2;
    wire [BAW:0] total  = nb;

    reg running, stopping;

    // ======================================================== ISSUER
    localparam I_IDLE = 2'd0, I_HDR = 2'd1, I_ISS = 2'd2, I_END = 2'd3;
    reg [1:0]     ist;
    reg [BAW:0]   ei_iss;                       // emit index of the block being issued
    reg [BAW-1:0] blk_i;
    reg [3:0]     nk_i, j;
    reg           id_ok;                        // id of block ei_iss is in id_val
    reg [BAW-1:0] id_val;
    reg           ord_p1, ord_p2;               // order-RAM read in flight (2-cycle)
    reg           mf_p1, mf_p2;                 // Mf read in flight
    reg [BAW-1:0] mf_b1, mf_b2;
    reg [15:0]    inflight;

    // key request -> data valid (memory is 1 cycle)
    reg p_valid, d_valid, p_last, d_last;
    always @(posedge clk) begin
        if (rst) begin d_valid <= 1'b0; d_last <= 1'b0; end
        else begin d_valid <= p_valid; d_last <= p_last; end
    end

    genvar gd;
    generate
        for (gd = 0; gd < D; gd = gd + 1) begin : g_op
            wire signed [7:0] hid = khi_data[gd*8 +: 8];
            wire        [7:0] lod = klo_data[gd*8 +: 8];
            assign dot_op_flat[gd*OW +: OW] = {hid[7], hid, lod};     // m = hi*256 + lo (int17)
        end
    endgenerate
    assign dot_e_flat   = kexp_data;
    assign dot_in_valid = d_valid;
    assign dot_in_tag   = {{(TAGW-1){1'b0}}, d_last};

    // ---- (blk, Mf) FIFO between issuer and checker
    reg [BAW+31:0] fifo [0:15];
    reg [3:0]      f_wp, f_rp;

    // ======================================================== CHECKER
    wire signed [SW-1:0] s    = dot_out;
    wire signed [63:0]   nd_s = ({{40{ref_final[23]}}, ref_final} <<< 31) - {{(64-SW){s[SW-1]}}, s};
    wire        [25:0]   l_dn;
    certa_exp2 #(.UP(0)) u_exp_dn (.nd(nd_s), .val(l_dn));

    reg  [39:0]    S, L, Lb_acc;
    reg  [BAW:0]   ei_acc;                      // emit index of the block being checked
    reg            e1_v;                        // block closed last cycle -> certificate now
    reg  [39:0]    e1_Lb;
    reg  [BAW-1:0] e1_blk;
    reg  [31:0]    e1_mf;

    wire [BAW+31:0] f_head = fifo[f_rp];
    wire [39:0] S_new = S - e1_mf;
    wire [39:0] L_new = L + e1_Lb;
    wire [56:0] lhs   = {S_new, 17'd0};
    wire [56:0] rhs   = L_new * eps_fx;
    wire        cert  = ((ei_acc + 1'b1) >= {{(BAW-1){1'b0}}, nforce}) && (lhs <= rhs);

    wire take    = dot_out_valid && running && !stopping;
    wire issue_k = (ist == I_ISS) && !stopping && (j < nk_i);

    always @(posedge clk) begin
        if (rst) begin
            running <= 1'b0; stopping <= 1'b0; done <= 1'b0; keep_valid <= 1'b0;
            ist <= I_IDLE; p_valid <= 1'b0; p_last <= 1'b0;
            ord_re <= 1'b0; mf_re <= 1'b0; khi_en <= 1'b0; klo_en <= 1'b0; kexp_en <= 1'b0;
            ord_p1 <= 1'b0; ord_p2 <= 1'b0; mf_p1 <= 1'b0; mf_p2 <= 1'b0; e1_v <= 1'b0;
            inflight <= 0; f_wp <= 0; f_rp <= 0;
        end else begin
            done <= 1'b0; keep_valid <= 1'b0; p_valid <= 1'b0; p_last <= 1'b0;
            ord_re <= 1'b0; mf_re <= 1'b0; khi_en <= 1'b0; klo_en <= 1'b0; kexp_en <= 1'b0;

            // ---------------- RAM read pipes (data usable 2 cycles after the request)
            ord_p2 <= ord_p1; ord_p1 <= 1'b0;
            mf_p2  <= mf_p1;  mf_p1  <= 1'b0;  mf_b2 <= mf_b1;
            if (ord_p2) begin id_val <= ord_rdata; id_ok <= 1'b1; end
            if (mf_p2)  begin fifo[f_wp] <= {mf_b2, mf_rdata}; f_wp <= f_wp + 1'b1; end

            // ---------------- in-flight key count
            inflight <= inflight + (issue_k ? 16'd1 : 16'd0) - ((dot_out_valid && running) ? 16'd1 : 16'd0);

            if (start) begin
                running <= 1'b1; stopping <= 1'b0;
                S <= S_total; L <= 40'd0; Lb_acc <= 40'd0; ei_acc <= 0; e1_v <= 1'b0;
                n_kept <= 0; exact_fallback <= 1'b0;
                ei_iss <= 0; id_val <= 0; id_ok <= 1'b1;      // emit[0] = block 0
                f_wp <= 0; f_rp <= 0; inflight <= 0;
                ist <= I_HDR;
            end else begin
                // ======================== ISSUER
                case (ist)
                I_HDR: if (stopping || ei_iss >= total) ist <= I_END;
                       else if (id_ok) begin
                    blk_i <= id_val; id_ok <= 1'b0;
                    nk_i  <= ({1'b0, id_val} == nb_m1) ? (num_keys - {id_val, 3'b000}) : 4'd8;
                    j     <= 0;
                    mf_re <= 1'b1; mf_raddr <= id_val; mf_p1 <= 1'b1; mf_b1 <= id_val;
                    // prefetch the id of the NEXT block in the emit order
                    if (ei_iss + 1'b1 < total) begin
                        if (ei_iss == 0 && nb != 1) begin id_val <= nb_m1[BAW-1:0]; id_ok <= 1'b1; end
                        else begin ord_re <= 1'b1; ord_raddr <= ei_iss + 1'b1 - nforce; ord_p1 <= 1'b1; end
                    end
                    ist <= I_ISS;
                end
                I_ISS: if (stopping) ist <= I_END;
                       else if (j < nk_i) begin
                    khi_en  <= 1'b1; khi_addr  <= {blk_i, j[2:0]};
                    klo_en  <= 1'b1; klo_addr  <= {blk_i, j[2:0]};
                    kexp_en <= 1'b1; kexp_addr <= blk_i;
                    p_valid <= 1'b1; p_last <= (j + 1'b1 == nk_i);
                    j <= j + 1'b1;
                    if (j + 1'b1 == nk_i) begin ei_iss <= ei_iss + 1'b1; ist <= I_HDR; end
                end
                default: ;
                endcase

                // ======================== CHECKER, stage 0: accumulate real mass
                e1_v <= 1'b0;
                if (take) begin
                    if (dot_out_tag[0]) begin                 // last key of this block
                        e1_v   <= 1'b1;
                        e1_Lb  <= Lb_acc + {14'd0, l_dn};
                        e1_blk <= f_head[BAW+31:32];
                        e1_mf  <= f_head[31:0];
                        f_rp   <= f_rp + 1'b1;
                        Lb_acc <= 40'd0;
                    end else
                        Lb_acc <= Lb_acc + {14'd0, l_dn};
                end
                // ======================== CHECKER, stage 1: certificate (as in v1)
                if (e1_v && !stopping) begin
                    S <= S_new; L <= L_new;
                    keep_valid <= 1'b1; keep_blk <= e1_blk; n_kept <= n_kept + 1'b1;
                    if (ei_acc + 1'b1 == total) begin         // every block read -> exact attention
                        exact_fallback <= 1'b1; stopping <= 1'b1;
                    end else if (cert) begin                  // proven: error <= eps -> skip the rest
                        stopping <= 1'b1;
                    end else
                        ei_acc <= ei_acc + 1'b1;
                end
                // ======================== finish once speculative keys have drained
                if (running && stopping && inflight == 0 && !issue_k && !(dot_out_valid)) begin
                    running <= 1'b0; S_final <= S; L_final <= L; done <= 1'b1; ist <= I_IDLE;
                end
            end
        end
    end
endmodule
