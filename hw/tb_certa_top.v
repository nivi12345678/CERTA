// ============================================================================
// tb_certa_top.v  --  self-checking testbench for certa_top
// ----------------------------------------------------------------------------
//  Loads one test case written by python/gen_vectors.py (all files in the run dir):
//     q.mem  khi.mem  klo.mem  kexp.mem  rf.mem  params.mem
//     expected_kept.mem  expected_stats.mem
//  Models the KV-cache memories (sync read, 1 cycle), runs the unit, and compares
//  the kept-block list and final registers with the bit-exact golden model.
//  Prints  "TEST PASSED"  or  "TEST FAILED"  and writes rtl_result.txt.
// ============================================================================
`timescale 1ns/1ps
module tb_certa_top;
    localparam D = 64, QW = 16, EW = 4, KAW = 13, BAW = 10;
    localparam KMAX = 1 << KAW, NBMAX = 1 << BAW;

    reg clk = 1'b0, rst = 1'b1, start = 1'b0;
    always #2 clk = ~clk;                        // 250 MHz

    // ---------------- test data
    reg [D*QW-1:0] q_mem    [0:0];
    reg [D*8-1:0]  khi_mem  [0:KMAX-1];
    reg [D*8-1:0]  klo_mem  [0:KMAX-1];
    reg [D*EW-1:0] kexp_mem [0:NBMAX-1];
    reg [8:0]      rf_mem   [0:NBMAX-1];
    reg [31:0]     params   [0:1];               // num_keys, eps_fx
    reg [15:0]     exp_kept [0:NBMAX-1];
    reg [63:0]     exp_stat [0:5];               // n_kept, fallback, S_total, S_final, L_final, ref_final

    // ---------------- memory models (sync read)
    wire khi_en, klo_en, kexp_en, rf_en;
    wire [KAW-1:0] khi_addr, klo_addr;
    wire [BAW-1:0] kexp_addr, rf_addr;
    reg  [D*8-1:0]  khi_data, klo_data;
    reg  [D*EW-1:0] kexp_data;
    reg  [8:0]      rf_data;
    always @(posedge clk) begin
        if (khi_en)  khi_data  <= khi_mem[khi_addr];
        if (klo_en)  klo_data  <= klo_mem[klo_addr];
        if (kexp_en) kexp_data <= kexp_mem[kexp_addr];
        if (rf_en)   rf_data   <= rf_mem[rf_addr];
    end

    // ---------------- DUT
    wire busy, done, keep_valid, exact_fallback;
    wire [BAW-1:0] keep_blk;
    wire [BAW:0]   n_kept;
    wire [39:0]    S_total, S_final, L_final;
    wire signed [23:0] ref_final;

    certa_top dut (
        .clk(clk), .rst(rst), .start(start),
        .q_flat(q_mem[0]), .num_keys(params[0][KAW:0]), .eps_fx(params[1][16:0]),
        .busy(busy), .done(done),
        .khi_en(khi_en), .khi_addr(khi_addr), .khi_data(khi_data),
        .klo_en(klo_en), .klo_addr(klo_addr), .klo_data(klo_data),
        .kexp_en(kexp_en), .kexp_addr(kexp_addr), .kexp_data(kexp_data),
        .rf_en(rf_en), .rf_addr(rf_addr), .rf_data(rf_data),
        .keep_valid(keep_valid), .keep_blk(keep_blk), .n_kept(n_kept),
        .exact_fallback(exact_fallback), .S_total(S_total), .S_final(S_final),
        .L_final(L_final), .ref_final(ref_final)
    );

    // ---------------- record kept blocks
    reg [15:0] got_kept [0:NBMAX-1];
    integer nk_got = 0;
    always @(posedge clk) if (keep_valid) begin
        got_kept[nk_got] = keep_blk;
        nk_got = nk_got + 1;
    end

    // ---------------- run + check
    integer i, errors, cycles, fd;
    initial begin
        $readmemh("q.mem", q_mem);
        $readmemh("khi.mem", khi_mem);
        $readmemh("klo.mem", klo_mem);
        $readmemh("kexp.mem", kexp_mem);
        $readmemh("rf.mem", rf_mem);
        $readmemh("params.mem", params);
        $readmemh("expected_stats.mem", exp_stat);
        $readmemh("expected_kept.mem", exp_kept);
        $display("[tb] num_keys=%0d  eps_fx=%0d", params[0], params[1]);

        repeat (5) @(posedge clk);
        rst = 1'b0;
        repeat (2) @(posedge clk);
        start = 1'b1; @(posedge clk); start = 1'b0;

        cycles = 0;
        while (!done && cycles < 2000000) begin @(posedge clk); cycles = cycles + 1; end
        @(posedge clk);

        errors = 0;
        if (!done && cycles >= 2000000) begin $display("[tb] TIMEOUT"); errors = errors + 1; end
        if (n_kept !== exp_stat[0][BAW:0]) begin
            $display("[tb] n_kept mismatch: rtl=%0d golden=%0d", n_kept, exp_stat[0]); errors = errors + 1; end
        if (exact_fallback !== exp_stat[1][0]) begin
            $display("[tb] fallback mismatch: rtl=%0d golden=%0d", exact_fallback, exp_stat[1]); errors = errors + 1; end
        if (S_total !== exp_stat[2][39:0]) begin
            $display("[tb] S_total mismatch: rtl=%0d golden=%0d", S_total, exp_stat[2]); errors = errors + 1; end
        if (S_final !== exp_stat[3][39:0]) begin
            $display("[tb] S_final mismatch: rtl=%0d golden=%0d", S_final, exp_stat[3]); errors = errors + 1; end
        if (L_final !== exp_stat[4][39:0]) begin
            $display("[tb] L_final mismatch: rtl=%0d golden=%0d", L_final, exp_stat[4]); errors = errors + 1; end
        if (ref_final !== exp_stat[5][23:0]) begin
            $display("[tb] ref_final mismatch: rtl=%0d golden=%0d", ref_final, $signed(exp_stat[5][23:0])); errors = errors + 1; end
        if (nk_got !== exp_stat[0]) begin
            $display("[tb] kept-list length mismatch: rtl=%0d golden=%0d", nk_got, exp_stat[0]); errors = errors + 1; end
        for (i = 0; i < nk_got && i < exp_stat[0]; i = i + 1)
            if (got_kept[i] !== exp_kept[i]) begin
                if (errors < 20) $display("[tb] kept[%0d] mismatch: rtl=%0d golden=%0d", i, got_kept[i], exp_kept[i]);
                errors = errors + 1;
            end

        fd = $fopen("rtl_result.txt", "w");
        $fwrite(fd, "num_keys %0d\nn_kept %0d\nexact_fallback %0d\nS_total %0d\nS_final %0d\nL_final %0d\nref_final %0d\ncycles %0d\nkept",
                params[0], n_kept, exact_fallback, S_total, S_final, L_final, ref_final, cycles);
        for (i = 0; i < nk_got; i = i + 1) $fwrite(fd, " %0d", got_kept[i]);
        $fwrite(fd, "\nerrors %0d\n", errors);
        $fclose(fd);

        $display("[tb] blocks kept %0d / %0d  (%0d cycles)  fallback=%0d",
                 n_kept, (params[0] + 7) / 8, cycles, exact_fallback);
        if (errors == 0) $display("TEST PASSED");
        else             $display("TEST FAILED (%0d errors)", errors);
        $finish;
    end
endmodule
