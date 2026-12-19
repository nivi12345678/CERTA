// ============================================================================
// certa_order_unit.v  --  PHASE A2: align bounds, total S, bucket order (no sorter)
// ----------------------------------------------------------------------------
//  Pass 1 (blocks nb-1 .. 0):  read block metadata {M', ref_b, ubf}
//        Mf     = ceil_shift(M', ref_final - ref_b)  -> all bounds on ONE reference
//        S_total += Mf                                -> "most weight unread blocks can have"
//        bucket = min(63, ref_final - ubf)            -> coarse importance (0 = most)
//        histogram of buckets (forced blocks excluded)
//  Prefix:  bucket start positions (64 cycles)
//  Pass 2 (blocks nb-1 .. 0):  counting sort -> order RAM (newest first inside a bucket)
//  The guarantee holds for ANY order; this cheap order only affects how early we stop.
//  Forced blocks (first = attention sink, last = local) are always processed first.
//  Matches PHASE A2 of python/certa_golden.py bit for bit.
// ============================================================================
module certa_order_unit #(
    parameter BAW = 10
)(
    input  wire                clk,
    input  wire                rst,
    input  wire                start,
    input  wire [BAW:0]        nb,
    input  wire signed [23:0]  ref_final,
    // ---- block metadata read (sync)
    output reg                 meta_re,
    output reg  [BAW-1:0]      meta_raddr,
    input  wire [79:0]         meta_rdata,
    // ---- aligned bound write
    output reg                 mf_we,
    output reg  [BAW-1:0]      mf_waddr,
    output reg  [31:0]         mf_wdata,
    // ---- processing order write
    output reg                 ord_we,
    output reg  [BAW-1:0]      ord_waddr,
    output reg  [BAW-1:0]      ord_wdata,
    // ---- results
    output reg  [39:0]         S_total,
    output reg                 done
);
    localparam ST_IDLE = 3'd0, ST_P1 = 3'd1, ST_P1W = 3'd2, ST_PRE = 3'd3,
               ST_P2 = 3'd4, ST_P2W = 3'd5, ST_DONE = 3'd6;
    reg [2:0] st;

    reg [5:0]     bucket_ram [0:(1<<BAW)-1];
    reg [BAW:0]   hist [0:63];
    reg [BAW:0]   pos  [0:63];
    reg [6:0]     pi;
    reg [BAW:0]   bi;            // block index being issued (counts down)
    reg           v1, v2;        // pass 1: request issued (v1), RAM data valid (v2)
    reg [BAW-1:0] b1, b2;        // which block each stage belongs to
    reg [5:0]     bk1;           // bucket read (pass 2)

    wire [BAW:0] nb_m1 = nb - 1'b1;
    function is_forced(input [BAW-1:0] b);
        is_forced = (b == 0) || ({1'b0, b} == nb_m1);
    endfunction

    // ---- pass-1 arithmetic on the returned metadata
    wire [31:0]        Mp   = meta_rdata[79:48];
    wire signed [23:0] refb = meta_rdata[47:24];
    wire signed [23:0] ubf  = meta_rdata[23:0];
    wire [23:0]        dlt  = ref_final - refb;                 // >= 0
    wire signed [24:0] bdist = {ref_final[23], ref_final} - {ubf[23], ubf};
    wire [5:0]         bkt  = (bdist > 25'sd63) ? 6'd63 : bdist[5:0];
    reg  [63:0] cs;
    reg  [31:0] Mf;
    always @(*) begin
        cs = 64'd0;
        if (dlt == 24'd0)       Mf = Mp;
        else if (dlt >= 24'd40) Mf = (Mp != 0) ? 32'd1 : 32'd0;
        else begin
            cs = {32'd0, Mp} + ((64'd1 << dlt[5:0]) - 64'd1);
            Mf = cs >> dlt[5:0];
        end
    end

    integer h;
    always @(posedge clk) begin
        if (rst) begin
            st <= ST_IDLE; done <= 1'b0; meta_re <= 1'b0; mf_we <= 1'b0; ord_we <= 1'b0;
            v1 <= 1'b0; v2 <= 1'b0;
        end else begin
            done <= 1'b0; meta_re <= 1'b0; mf_we <= 1'b0; ord_we <= 1'b0; v1 <= 1'b0;
            v2 <= v1; b2 <= b1;
            case (st)
            ST_IDLE: if (start) begin
                for (h = 0; h < 64; h = h + 1) hist[h] <= 0;
                S_total <= 40'd0;
                bi <= nb;            // next block to issue = bi-1
                st <= ST_P1;
            end
            // ---------------- pass 1: issue reads nb-1 .. 0, process one cycle later
            ST_P1: begin
                if (bi != 0) begin
                    meta_re <= 1'b1; meta_raddr <= bi - 1'b1;
                    v1 <= 1'b1; b1 <= bi - 1'b1;
                    bi <= bi - 1'b1;
                end
                if (v2) begin                                   // metadata of block b2 is valid now
                    mf_we <= 1'b1; mf_waddr <= b2; mf_wdata <= Mf;
                    S_total <= S_total + {8'd0, Mf};
                    bucket_ram[b2] <= bkt;
                    if (!is_forced(b2)) hist[bkt] <= hist[bkt] + 1'b1;
                end
                if (bi == 0 && !v1 && !v2) begin pi <= 7'd1; pos[0] <= 0; st <= ST_PRE; end
            end
            // ---------------- prefix sums: pos[i] = pos[i-1] + hist[i-1]
            ST_PRE: begin
                if (pi == 7'd64) begin
                    bi <= nb; st <= ST_P2;
                end else begin
                    pos[pi[5:0]] <= pos[pi[5:0] - 1'b1] + hist[pi[5:0] - 1'b1];
                    pi <= pi + 1'b1;
                end
            end
            // ---------------- pass 2: counting sort into the order RAM
            ST_P2: begin
                if (bi != 0) begin
                    v1 <= 1'b1; b1 <= bi - 1'b1; bk1 <= bucket_ram[bi - 1'b1];
                    bi <= bi - 1'b1;
                end
                if (v1 && !is_forced(b1)) begin
                    ord_we <= 1'b1; ord_waddr <= pos[bk1][BAW-1:0]; ord_wdata <= b1;
                    pos[bk1] <= pos[bk1] + 1'b1;
                end
                if (bi == 0 && !v1) st <= ST_DONE;
            end
            ST_DONE: begin done <= 1'b1; st <= ST_IDLE; end
            default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
