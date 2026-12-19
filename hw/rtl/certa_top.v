// ============================================================================
// certa_top.v  --  CERTA: Certified Sparse Attention unit (one head, one decode step)
// ----------------------------------------------------------------------------
//  Software sets eps (error limit). The unit then:
//    PHASE A  (certa_bound_engine) : 8-bit glance at every key -> per-block bounds
//    PHASE A2 (certa_order_unit)   : align bounds, total S, bucket order
//    PHASE B  (certa_certifier)    : read blocks in order, stop as soon as
//                                    (unread-weight bound) / (read weight) proves error <= eps
//  Output: the list of blocks that must be read (keep_valid / keep_blk). Every other
//  block's low bit-plane and V are never fetched.  Guarantee: |output error| <= eps*max|V|.
//
//  Memory interface (KV cache), all synchronous read, data 1 cycle after en:
//    khi  : high bit-plane of K mantissas, one key per word     (D x 8 bit)
//    klo  : low  bit-plane of K mantissas, one key per word     (D x 8 bit)
//    kexp : per block, per channel BFP exponent codes           (D x 4 bit)
//    rf   : per block tight2 V-range factor, Q0.8               (9 bit)
//  Limits: up to 8192 keys (1024 blocks of 8), D = 64.
// ============================================================================
module certa_top #(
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
    // ---- control / configuration (software)
    input  wire                 start,
    input  wire [D*QW-1:0]      q_flat,        // query, pre-scaled by scale*log2(e), QF=10
    input  wire [KAW:0]         num_keys,      // 1 .. 8192
    input  wire [16:0]          eps_fx,        // error limit, Q0.16, rounded down
    output reg                  busy,
    output reg                  done,
    // ---- KV cache memory ports
    output wire                 khi_en,
    output wire [KAW-1:0]       khi_addr,
    input  wire [D*8-1:0]       khi_data,
    output wire                 klo_en,
    output wire [KAW-1:0]       klo_addr,
    input  wire [D*8-1:0]       klo_data,
    output wire                 kexp_en,
    output wire [BAW-1:0]       kexp_addr,
    input  wire [D*EW-1:0]      kexp_data,
    output wire                 rf_en,
    output wire [BAW-1:0]       rf_addr,
    input  wire [8:0]           rf_data,
    // ---- results
    output wire                 keep_valid,
    output wire [BAW-1:0]       keep_blk,
    output wire [BAW:0]         n_kept,
    output wire                 exact_fallback,
    output wire [39:0]          S_total,
    output wire [39:0]          S_final,
    output wire [39:0]          L_final,
    output wire signed [23:0]   ref_final
);
    // ------------------------------------------------ phase sequencer
    localparam P_IDLE = 3'd0, P_A = 3'd1, P_O = 3'd2, P_B = 3'd3, P_END = 3'd4;
    reg [2:0] ph;
    reg       be_start, ou_start, cf_start;
    wire      be_done, ou_done, cf_done;

    reg [D*QW-1:0] q_reg;
    reg [KAW:0]    nk_reg;
    reg [16:0]     eps_reg;
    wire [BAW:0]   nb = (nk_reg + 3'd7) >> 3;

    always @(posedge clk) begin
        if (rst) begin
            ph <= P_IDLE; busy <= 1'b0; done <= 1'b0;
            be_start <= 1'b0; ou_start <= 1'b0; cf_start <= 1'b0;
        end else begin
            done <= 1'b0; be_start <= 1'b0; ou_start <= 1'b0; cf_start <= 1'b0;
            case (ph)
            P_IDLE: if (start) begin
                q_reg <= q_flat; nk_reg <= num_keys; eps_reg <= eps_fx;
                busy <= 1'b1; be_start <= 1'b1; ph <= P_A;
            end
            P_A:   if (be_done) begin ou_start <= 1'b1; ph <= P_O; end
            P_O:   if (ou_done) begin cf_start <= 1'b1; ph <= P_B; end
            P_B:   if (cf_done) begin ph <= P_END; end
            P_END: begin busy <= 1'b0; done <= 1'b1; ph <= P_IDLE; end
            default: ph <= P_IDLE;
            endcase
        end
    end

    // ------------------------------------------------ shared dot unit (phase A or B)
    wire              be_dv, cf_dv;
    wire [D*OW-1:0]   be_op, cf_op;
    wire [D*EW-1:0]   be_e,  cf_e;
    wire [TAGW-1:0]   be_tag, cf_tag;
    wire              dot_ov;
    wire signed [SW-1:0] dot_o;
    wire [TAGW-1:0]   dot_ot;
    wire in_A = (ph == P_A);

    certa_dot_unit #(.D(D), .QW(QW), .OW(OW), .EW(EW), .SW(SW), .TAGW(TAGW)) u_dot (
        .clk(clk), .rst(rst),
        .in_valid (in_A ? be_dv  : cf_dv),
        .q_flat   (q_reg),
        .op_flat  (in_A ? be_op  : cf_op),
        .e_flat   (in_A ? be_e   : cf_e),
        .in_tag   (in_A ? be_tag : cf_tag),
        .out_valid(dot_ov), .out_dot(dot_o), .out_tag(dot_ot)
    );

    // ------------------------------------------------ on-chip block RAMs
    wire          meta_we;  wire [BAW-1:0] meta_waddr; wire [79:0] meta_wdata;
    wire          meta_re;  wire [BAW-1:0] meta_raddr; wire [79:0] meta_rdata;
    wire          mf_we;    wire [BAW-1:0] mf_waddr;   wire [31:0] mf_wdata;
    wire          mf_re;    wire [BAW-1:0] mf_raddr;   wire [31:0] mf_rdata;
    wire          ord_we;   wire [BAW-1:0] ord_waddr;  wire [BAW-1:0] ord_wdata;
    wire          ord_re;   wire [BAW-1:0] ord_raddr;  wire [BAW-1:0] ord_rdata;

    certa_ram #(.AW(BAW), .DW(80))  u_meta_ram (.clk(clk), .we(meta_we), .waddr(meta_waddr), .wdata(meta_wdata),
                                                .re(meta_re), .raddr(meta_raddr), .rdata(meta_rdata));
    certa_ram #(.AW(BAW), .DW(32))  u_mf_ram   (.clk(clk), .we(mf_we), .waddr(mf_waddr), .wdata(mf_wdata),
                                                .re(mf_re), .raddr(mf_raddr), .rdata(mf_rdata));
    certa_ram #(.AW(BAW), .DW(BAW)) u_ord_ram  (.clk(clk), .we(ord_we), .waddr(ord_waddr), .wdata(ord_wdata),
                                                .re(ord_re), .raddr(ord_raddr), .rdata(ord_rdata));

    // ------------------------------------------------ PHASE A: bound engine
    wire be_khi_en, be_kexp_en;
    wire [KAW-1:0] be_khi_addr; wire [BAW-1:0] be_kexp_addr;
    certa_bound_engine #(.D(D), .QW(QW), .OW(OW), .EW(EW), .SW(SW), .TAGW(TAGW), .KAW(KAW), .BAW(BAW)) u_be (
        .clk(clk), .rst(rst), .start(be_start), .num_keys(nk_reg), .q_flat(q_reg),
        .khi_en(be_khi_en), .khi_addr(be_khi_addr), .khi_data(khi_data),
        .kexp_en(be_kexp_en), .kexp_addr(be_kexp_addr), .kexp_data(kexp_data),
        .rf_en(rf_en), .rf_addr(rf_addr), .rf_data(rf_data),
        .dot_in_valid(be_dv), .dot_op_flat(be_op), .dot_e_flat(be_e), .dot_in_tag(be_tag),
        .dot_out_valid(dot_ov & in_A), .dot_out(dot_o), .dot_out_tag(dot_ot),
        .meta_we(meta_we), .meta_waddr(meta_waddr), .meta_wdata(meta_wdata),
        .done(be_done), .ref_final(ref_final)
    );

    // ------------------------------------------------ PHASE A2: order unit
    certa_order_unit #(.BAW(BAW)) u_ou (
        .clk(clk), .rst(rst), .start(ou_start), .nb(nb), .ref_final(ref_final),
        .meta_re(meta_re), .meta_raddr(meta_raddr), .meta_rdata(meta_rdata),
        .mf_we(mf_we), .mf_waddr(mf_waddr), .mf_wdata(mf_wdata),
        .ord_we(ord_we), .ord_waddr(ord_waddr), .ord_wdata(ord_wdata),
        .S_total(S_total), .done(ou_done)
    );

    // ------------------------------------------------ PHASE B: certifier
    wire cf_khi_en, cf_kexp_en;
    wire [KAW-1:0] cf_khi_addr; wire [BAW-1:0] cf_kexp_addr;
    certa_certifier #(.D(D), .QW(QW), .OW(OW), .EW(EW), .SW(SW), .TAGW(TAGW), .KAW(KAW), .BAW(BAW)) u_cf (
        .clk(clk), .rst(rst), .start(cf_start), .num_keys(nk_reg), .nb(nb),
        .ref_final(ref_final), .eps_fx(eps_reg), .S_total(S_total),
        .ord_re(ord_re), .ord_raddr(ord_raddr), .ord_rdata(ord_rdata),
        .mf_re(mf_re), .mf_raddr(mf_raddr), .mf_rdata(mf_rdata),
        .khi_en(cf_khi_en), .khi_addr(cf_khi_addr), .khi_data(khi_data),
        .klo_en(klo_en), .klo_addr(klo_addr), .klo_data(klo_data),
        .kexp_en(cf_kexp_en), .kexp_addr(cf_kexp_addr), .kexp_data(kexp_data),
        .dot_in_valid(cf_dv), .dot_op_flat(cf_op), .dot_e_flat(cf_e), .dot_in_tag(cf_tag),
        .dot_out_valid(dot_ov & (ph == P_B)), .dot_out(dot_o), .dot_out_tag(dot_ot),
        .keep_valid(keep_valid), .keep_blk(keep_blk), .n_kept(n_kept),
        .exact_fallback(exact_fallback), .S_final(S_final), .L_final(L_final), .done(cf_done)
    );

    // ------------------------------------------------ shared memory ports
    assign khi_en    = in_A ? be_khi_en    : cf_khi_en;
    assign khi_addr  = in_A ? be_khi_addr  : cf_khi_addr;
    assign kexp_en   = in_A ? be_kexp_en   : cf_kexp_en;
    assign kexp_addr = in_A ? be_kexp_addr : cf_kexp_addr;
endmodule
