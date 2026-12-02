`timescale 1ns/1ps

module tb_opt_placement_table;
  localparam logic [3:0] OP_LOOKUP      = 4'd0;
  localparam logic [3:0] OP_FILL_START  = 4'd1;
  localparam logic [3:0] OP_FILL_COMMIT = 4'd2;
  localparam logic [3:0] OP_INSERT      = 4'd3;
  localparam logic [3:0] OP_PROMOTE     = 4'd4;
  localparam logic [3:0] OP_EVICT       = 4'd6;
  localparam logic [3:0] OP_REF_INC     = 4'd7;
  localparam logic [3:0] OP_REF_DEC     = 4'd8;

  localparam logic [1:0] ST_INVALID  = 2'd0;
  localparam logic [1:0] ST_FILLING  = 2'd1;
  localparam logic [1:0] ST_RESIDENT = 2'd2;

  // All three fingerprints use set 8'h3c.  This deliberately exercises a
  // simultaneous write and read to the same set in the back-to-back tests.
  localparam logic [127:0] FP_A = 128'h1111_2222_3333_4444_5555_6666_7777_003c;
  localparam logic [127:0] FP_B = 128'haaaa_bbbb_cccc_dddd_eeee_ffff_0000_113c;
  localparam logic [127:0] FP_C = 128'h0123_4567_89ab_cdef_0123_4567_89ab_cd7d;
  localparam logic [127:0] FP_MISS =
                                  128'hdead_beef_cafe_f00d_0123_4567_89ab_cd3c;

  logic         clk;
  logic         rst_n;
  logic         cmd_valid;
  logic         cmd_ready;
  logic [3:0]   cmd_op;
  logic [127:0] cmd_fp;
  logic [2:0]   cmd_tier;
  logic [63:0]  cmd_addr;
  logic [39:0]  cmd_size;

  logic         rsp_valid;
  logic [3:0]   rsp_op;
  logic         rsp_hit;
  logic         rsp_err;
  logic [1:0]   rsp_state;
  logic [2:0]   rsp_tier;
  logic [63:0]  rsp_addr;
  logic [39:0]  rsp_size;
  logic [15:0]  rsp_refcnt;
  logic [7:0]   rsp_version;
  logic         rsp_alloc_fail;
  logic         rsp_victim_valid;
  logic [127:0] rsp_victim_fp;
  logic [2:0]   rsp_victim_tier;
  logic [63:0]  rsp_victim_addr;
  logic [39:0]  rsp_victim_size;

  int unsigned checks;
  logic        expected_rsp_valid;

  opt_placement_table dut (
    .clk,
    .rst_n,
    .cmd_valid,
    .cmd_ready,
    .cmd_op,
    .cmd_fp,
    .cmd_tier,
    .cmd_addr,
    .cmd_size,
    .rsp_valid,
    .rsp_op,
    .rsp_hit,
    .rsp_err,
    .rsp_state,
    .rsp_tier,
    .rsp_addr,
    .rsp_size,
    .rsp_refcnt,
    .rsp_version,
    .rsp_alloc_fail,
    .rsp_victim_valid,
    .rsp_victim_fp,
    .rsp_victim_tier,
    .rsp_victim_addr,
    .rsp_victim_size
  );

  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  // Protocol-level latency check: every accepted request must produce exactly
  // one response on the following rising edge, never on its acceptance edge.
  initial expected_rsp_valid = 1'b0;
  always @(posedge clk) begin
    #1;
    if (!rst_n) begin
      expected_rsp_valid = 1'b0;
    end else begin
      if (rsp_valid !== expected_rsp_valid)
        $fatal(1, "rsp_valid latency mismatch: expected=%0b got=%0b",
               expected_rsp_valid, rsp_valid);
      expected_rsp_valid = cmd_valid && cmd_ready;
    end
  end

  task automatic drive_cmd(
    input logic [3:0]   op,
    input logic [127:0] fp,
    input logic [2:0]   tier,
    input logic [63:0]  addr,
    input logic [39:0]  size
  );
    begin
      @(negedge clk);
      if (cmd_ready !== 1'b1)
        $fatal(1, "attempted to drive a command while cmd_ready=%b", cmd_ready);
      cmd_valid = 1'b1;
      cmd_op    = op;
      cmd_fp    = fp;
      cmd_tier  = tier;
      cmd_addr  = addr;
      cmd_size  = size;
    end
  endtask

  task automatic drive_idle;
    begin
      @(negedge clk);
      cmd_valid = 1'b0;
      cmd_op    = '0;
      cmd_fp    = '0;
      cmd_tier  = '0;
      cmd_addr  = '0;
      cmd_size  = '0;
    end
  endtask

  task automatic expect_rsp(
    input logic [3:0]  op,
    input logic        hit,
    input logic        err,
    input logic [1:0]  state,
    input logic [2:0]  tier,
    input logic [63:0] addr,
    input logic [39:0] size,
    input logic [15:0] refcnt,
    input logic [7:0]  version
  );
    begin
      if (rsp_valid !== 1'b1) $fatal(1, "missing response for op %0d", op);
      if (rsp_op !== op)       $fatal(1, "rsp_op: expected %0d got %0d", op, rsp_op);
      if (rsp_hit !== hit)     $fatal(1, "rsp_hit: expected %0b got %0b", hit, rsp_hit);
      if (rsp_err !== err)     $fatal(1, "rsp_err: expected %0b got %0b", err, rsp_err);
      if (rsp_state !== state) $fatal(1, "rsp_state: expected %0d got %0d", state,
                                      rsp_state);
      if (rsp_tier !== tier)   $fatal(1, "rsp_tier: expected %0d got %0d", tier,
                                      rsp_tier);
      if (rsp_addr !== addr)   $fatal(1, "rsp_addr: expected %h got %h", addr,
                                      rsp_addr);
      if (rsp_size !== size)   $fatal(1, "rsp_size: expected %h got %h", size,
                                      rsp_size);
      if (rsp_refcnt !== refcnt)
        $fatal(1, "rsp_refcnt: expected %0d got %0d", refcnt, rsp_refcnt);
      if (rsp_version !== version)
        $fatal(1, "rsp_version: expected %0d got %0d", version, rsp_version);
      if (rsp_alloc_fail !== 1'b0)
        $fatal(1, "unexpected allocation failure for op %0d", op);
      if (rsp_victim_valid !== 1'b0)
        $fatal(1, "unexpected victim for op %0d", op);
      checks++;
    end
  endtask

  // Issue an isolated request.  The explicit bubble makes response timing and
  // expected state easy to inspect; dedicated sequences below test no-bubble
  // read-after-write behavior.
  task automatic transact(
    input logic [3:0]   op,
    input logic [127:0] fp,
    input logic [2:0]   cmd_tier_i,
    input logic [63:0]  cmd_addr_i,
    input logic [39:0]  cmd_size_i,
    input logic          exp_hit,
    input logic          exp_err,
    input logic [1:0]    exp_state,
    input logic [2:0]    exp_tier,
    input logic [63:0]   exp_addr,
    input logic [39:0]   exp_size,
    input logic [15:0]   exp_refcnt,
    input logic [7:0]    exp_version
  );
    begin
      drive_cmd(op, fp, cmd_tier_i, cmd_addr_i, cmd_size_i);
      @(posedge clk);
      #2;
      if (rsp_valid !== 1'b0)
        $fatal(1, "response arrived in the same cycle as op %0d acceptance", op);
      drive_idle();
      @(posedge clk);
      #2;
      expect_rsp(op, exp_hit, exp_err, exp_state, exp_tier, exp_addr,
                 exp_size, exp_refcnt, exp_version);
    end
  endtask

  initial begin : test_sequence
    int init_cycles;

    rst_n     = 1'b0;
    cmd_valid = 1'b0;
    cmd_op    = '0;
    cmd_fp    = '0;
    cmd_tier  = '0;
    cmd_addr  = '0;
    cmd_size  = '0;
    checks    = 0;

    repeat (3) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;

    // The SRAM has no reset, so the DUT must scrub all 256 set rows.
    init_cycles = 0;
    while (cmd_ready !== 1'b1) begin
      @(posedge clk);
      #2;
      init_cycles++;
      if (rsp_valid !== 1'b0) $fatal(1, "response asserted during SRAM scrub");
      if (init_cycles > 260)  $fatal(1, "SRAM scrub did not finish");
    end
    if (init_cycles != 256)
      $fatal(1, "expected 256 scrub cycles, got %0d", init_cycles);

    // INSERT followed immediately by a same-set LOOKUP.  At the LOOKUP edge,
    // the written way's memory read is suppressed and the collision-forwarding
    // path must supply the new entry.
    drive_cmd(OP_INSERT, FP_A, 3'd2, 64'h1000, 40'h080);
    @(posedge clk);
    #2;
    if (rsp_valid !== 1'b0) $fatal(1, "INSERT responded in acceptance cycle");
    drive_cmd(OP_LOOKUP, FP_A, '0, '0, '0);
    @(posedge clk);
    #2;
    expect_rsp(OP_INSERT, 1'b0, 1'b0, ST_INVALID, '0, '0, '0, '0, '0);
    drive_idle();
    @(posedge clk);
    #2;
    expect_rsp(OP_LOOKUP, 1'b1, 1'b0, ST_RESIDENT, 3'd2,
               64'h1000, 40'h080, 16'd0, 8'd0);

    // REF_INC followed immediately by LOOKUP is the second same-row RAW case.
    drive_cmd(OP_REF_INC, FP_A, '0, '0, '0);
    @(posedge clk);
    #2;
    if (rsp_valid !== 1'b0) $fatal(1, "REF_INC responded in acceptance cycle");
    drive_cmd(OP_LOOKUP, FP_A, '0, '0, '0);
    @(posedge clk);
    #2;
    expect_rsp(OP_REF_INC, 1'b1, 1'b0, ST_RESIDENT, 3'd2,
               64'h1000, 40'h080, 16'd0, 8'd0);
    drive_idle();
    @(posedge clk);
    #2;
    expect_rsp(OP_LOOKUP, 1'b1, 1'b0, ST_RESIDENT, 3'd2,
               64'h1000, 40'h080, 16'd1, 8'd0);

    // Referenced entries cannot be evicted.
    transact(OP_EVICT, FP_A, '0, '0, '0,
             1'b1, 1'b1, ST_RESIDENT, 3'd2, 64'h1000, 40'h080, 16'd1, 8'd0);
    transact(OP_REF_DEC, FP_A, '0, '0, '0,
             1'b1, 1'b0, ST_RESIDENT, 3'd2, 64'h1000, 40'h080, 16'd1, 8'd0);
    // REF_DEC at zero is illegal and must leave the entry intact.
    transact(OP_REF_DEC, FP_A, '0, '0, '0,
             1'b1, 1'b1, ST_RESIDENT, 3'd2, 64'h1000, 40'h080, 16'd0, 8'd0);
    transact(OP_EVICT, FP_A, '0, '0, '0,
             1'b1, 1'b0, ST_RESIDENT, 3'd2, 64'h1000, 40'h080, 16'd0, 8'd0);
    transact(OP_LOOKUP, FP_A, '0, '0, '0,
             1'b0, 1'b0, ST_INVALID, '0, '0, '0, '0, '0);

    // Missing commit, FILLING-state rejection, legal commit, and duplicate
    // insert cover the central state/error paths without filling all 8 ways.
    transact(OP_FILL_COMMIT, FP_MISS, 3'd4, 64'h4000, 40'h200,
             1'b0, 1'b1, ST_INVALID, '0, '0, '0, '0, '0);
    transact(OP_FILL_START, FP_B, 3'd5, 64'h2000, 40'h100,
             1'b0, 1'b0, ST_INVALID, '0, '0, '0, '0, '0);
    transact(OP_LOOKUP, FP_B, '0, '0, '0,
             1'b1, 1'b0, ST_FILLING, 3'd5, 64'h2000, 40'h100, 16'd0, 8'd0);
    transact(OP_PROMOTE, FP_B, 3'd1, 64'h5000, '0,
             1'b1, 1'b1, ST_FILLING, 3'd5, 64'h2000, 40'h100, 16'd0, 8'd0);
    transact(OP_FILL_COMMIT, FP_B, 3'd6, 64'h3000, 40'h180,
             1'b1, 1'b0, ST_FILLING, 3'd5, 64'h2000, 40'h100, 16'd0, 8'd0);
    transact(OP_LOOKUP, FP_B, '0, '0, '0,
             1'b1, 1'b0, ST_RESIDENT, 3'd6, 64'h3000, 40'h180, 16'd0, 8'd0);
    transact(OP_INSERT, FP_B, 3'd2, 64'h9000, 40'h040,
             1'b1, 1'b1, ST_RESIDENT, 3'd6, 64'h3000, 40'h180, 16'd0, 8'd0);

    // Unsupported opcode is an error but still returns the matched snapshot.
    transact(4'hf, FP_B, '0, '0, '0,
             1'b1, 1'b1, ST_RESIDENT, 3'd6, 64'h3000, 40'h180, 16'd0, 8'd0);

    // A write in set 8'h7d may overlap a read in set 8'h3c.  This is the
    // legal different-address two-port case and must not be suppressed by
    // the same-row contention bypass.
    drive_cmd(OP_INSERT, FP_C, 3'd3, 64'h7000, 40'h240);
    @(posedge clk);
    #2;
    if (rsp_valid !== 1'b0) $fatal(1, "INSERT C responded in acceptance cycle");
    drive_cmd(OP_LOOKUP, FP_MISS, '0, '0, '0);
    @(posedge clk);
    #2;
    expect_rsp(OP_INSERT, 1'b0, 1'b0, ST_INVALID, '0, '0, '0, '0, '0);
    drive_idle();
    @(posedge clk);
    #2;
    expect_rsp(OP_LOOKUP, 1'b0, 1'b0, ST_INVALID, '0, '0, '0, '0, '0);

    $display("PASS: opt_placement_table behavioral regression (%0d responses checked)",
             checks);
    $finish;
  end

  initial begin
    #100000;
    $fatal(1, "testbench timeout");
  end

endmodule
