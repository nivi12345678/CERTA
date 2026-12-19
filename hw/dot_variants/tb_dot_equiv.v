// Equivalence test: every variant vs an exact reference, random + extreme inputs.
`timescale 1ns/1ps
module tb_dot_equiv;
  localparam D=64, QW=16, OW=17, EW=4, SW=56, N=20000;
  reg clk=0, rst=1, iv=0; always #1 clk=~clk;
  reg [D*QW-1:0] q; reg [D*OW-1:0] op; reg [D*EW-1:0] e; reg [31:0] tag;
  wire ov; wire signed [SW-1:0] od; wire [31:0] ot;
  certa_dot_unit dut(.clk(clk),.rst(rst),.in_valid(iv),.q_flat(q),.op_flat(op),.e_flat(e),.in_tag(tag),
                     .out_valid(ov),.out_dot(od),.out_tag(ot));
  reg signed [SW-1:0] ref [0:N-1]; integer n, d, got=0, bad=0, mode; reg signed [SW-1:0] r; reg signed [QW-1:0] qq; reg signed [OW-1:0] oo;
  initial begin
    q = 0; for (d=0; d<D; d=d+1) q[d*QW +: QW] = $random;
    repeat(3) @(posedge clk); rst=0;
    for (n=0; n<N; n=n+1) begin
      if (n == N/2) begin iv=0; repeat(20) @(posedge clk); end  // new query only when idle (as in certa_top)
      if (n == N/2) for (d=0; d<D; d=d+1) q[d*QW +: QW] = (d%2) ? 16'h8000 : 16'h7fff;  // extreme query
      mode = n % 4;
      for (d=0; d<D; d=d+1) begin
        op[d*OW +: OW] = (mode==0) ? (($random & 1) ? 17'h10000 : 17'h0ffff) : $random;   // extremes
        e [d*EW +: EW] = (mode==0) ? 4'hf : $random;
      end
      r = 0;
      for (d=0; d<D; d=d+1) begin qq=q[d*QW+:QW]; oo=op[d*OW+:OW]; r = r + (($signed({{(SW-QW){qq[QW-1]}},qq}) * oo) <<< e[d*EW+:EW]); end
      ref[n] = r; tag = n; iv = (n % 7 != 3);   // some idle cycles
      if (!iv) ref[n] = 0;
      @(posedge clk); #0.1;
    end
    iv = 0; repeat(30) @(posedge clk);
    $display("EQUIV %s : %0d results checked, %0d mismatches", `VNAME, got, bad);
    $finish;
  end
  always @(posedge clk) if (ov) begin got=got+1; if (od !== ref[ot]) begin bad=bad+1; if (bad<4) $display("mismatch tag %0d got %0d exp %0d", ot, od, ref[ot]); end end
endmodule
