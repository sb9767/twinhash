`timescale 1ns/1ps
// ============================================================================
// x7_tb_driver.sv -- generic, file-driven testbench for opt_placement_table.
//
// Unlike the original hand-written regression tb (tb_opt_placement_table.sv,
// a fixed, hand-written 19-response regression with explicit bubbles), this
// testbench:
//   - reads an arbitrary-length op stream from +OPFILE=<path> (one op per
//     line, whitespace-separated hex fields: op fp tier addr size -- see
//     x7_opt_golden_model.py::format_op_line for the exact format),
//   - drives cmd_valid back-to-back with NO bubbles (one accepted op per
//     cycle, the throughput scenario the paper needs),
//   - dumps every response, one per line in issue order, to +RSPFILE=<path>
//     for offline comparison against the golden model (x7_compare_responses.py),
//   - reports reset/scrub cycle count and total accepted-op count via
//     $display (parsed by the orchestration script for the throughput number).
//
// Does not modify or copy the DUT or the SRAM macro; both are compiled from
// their original locations under OPT_RTL_DIR (see x7_run_all.sh).
// ============================================================================

module x7_tb_driver;
  localparam int FP_W = 128, ADDR_W = 64, SIZE_W = 40, REF_W = 16, VER_W = 8;

  logic                clk;
  logic                rst_n;
  logic                cmd_valid;
  logic                cmd_ready;
  logic [3:0]          cmd_op;
  logic [FP_W-1:0]     cmd_fp;
  logic [2:0]          cmd_tier;
  logic [ADDR_W-1:0]   cmd_addr;
  logic [SIZE_W-1:0]   cmd_size;

  logic                rsp_valid;
  logic [3:0]          rsp_op;
  logic                rsp_hit;
  logic                rsp_err;
  logic [1:0]          rsp_state;
  logic [2:0]          rsp_tier;
  logic [ADDR_W-1:0]   rsp_addr;
  logic [SIZE_W-1:0]   rsp_size;
  logic [REF_W-1:0]    rsp_refcnt;
  logic [VER_W-1:0]    rsp_version;
  logic                rsp_alloc_fail;
  logic                rsp_victim_valid;
  logic [FP_W-1:0]     rsp_victim_fp;
  logic [2:0]          rsp_victim_tier;
  logic [ADDR_W-1:0]   rsp_victim_addr;
  logic [SIZE_W-1:0]   rsp_victim_size;

  opt_placement_table dut (
    .clk, .rst_n,
    .cmd_valid, .cmd_ready, .cmd_op, .cmd_fp, .cmd_tier, .cmd_addr, .cmd_size,
    .rsp_valid, .rsp_op, .rsp_hit, .rsp_err, .rsp_state, .rsp_tier, .rsp_addr,
    .rsp_size, .rsp_refcnt, .rsp_version, .rsp_alloc_fail,
    .rsp_victim_valid, .rsp_victim_fp, .rsp_victim_tier, .rsp_victim_addr,
    .rsp_victim_size
  );

  // 10ns period (100MHz) functional simulation, same convention as the
  // existing regression tb. This is a zero-delay RTL sim (behavioral
  // way memory) or a sim against a foundry SRAM model (+SRAM_MACRO, not
  // public); either way the accepted-ops-per-cycle throughput number is a
  // cycle ratio, independent of the chosen period. Clock period, area and
  // power come from synthesis (src/opt/synth/README.md) and are not
  // re-derived here.
  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  string  opfile_path;
  string  rspfile_path;
  integer fd_in, fd_out, rc;
  logic [3:0]        op_f;
  logic [FP_W-1:0]   fp_f;
  logic [2:0]        tier_f;
  logic [ADDR_W-1:0] addr_f;
  logic [SIZE_W-1:0] size_f;

  longint unsigned total_ops;
  longint unsigned responses_written;
  longint unsigned reset_cycles;

  initial begin
    total_ops         = 0;
    responses_written = 0;

    if (!$value$plusargs("OPFILE=%s", opfile_path))
      $fatal(1, "missing +OPFILE=<path>");
    if (!$value$plusargs("RSPFILE=%s", rspfile_path))
      $fatal(1, "missing +RSPFILE=<path>");

    fd_in = $fopen(opfile_path, "r");
    if (fd_in == 0) $fatal(1, "cannot open OPFILE %s", opfile_path);
    fd_out = $fopen(rspfile_path, "w");
    if (fd_out == 0) $fatal(1, "cannot open RSPFILE %s", rspfile_path);

    rst_n     = 1'b0;
    cmd_valid = 1'b0;
    cmd_op    = '0;
    cmd_fp    = '0;
    cmd_tier  = '0;
    cmd_addr  = '0;
    cmd_size  = '0;

    repeat (3) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;

    // Same 256-cycle SRAM scrub the existing regression checks for.
    reset_cycles = 0;
    while (cmd_ready !== 1'b1) begin
      @(posedge clk);
      #2;  // let the DUT's NBA-updated cmd_ready settle before re-checking (matches tb_opt_placement_table.sv)
      reset_cycles++;
      if (rsp_valid !== 1'b0) $fatal(1, "response asserted during SRAM scrub");
      if (reset_cycles > 1000) $fatal(1, "SRAM scrub did not finish");
    end
    if (reset_cycles != 256)
      $fatal(1, "expected 256 scrub cycles, got %0d", reset_cycles);
    $display("X7_STAT reset_cycles=%0d", reset_cycles);

    begin : driving
      forever begin
        rc = $fscanf(fd_in, "%h %h %h %h %h", op_f, fp_f, tier_f, addr_f, size_f);
        if (rc != 5) disable driving;
        total_ops = total_ops + 1;
        @(negedge clk);
        if (cmd_ready !== 1'b1)
          $fatal(1, "cmd_ready dropped mid-stream before op %0d (1 op/cycle assumption broken)",
                 total_ops);
        cmd_valid = 1'b1;
        cmd_op    = op_f;
        cmd_fp    = fp_f;
        cmd_tier  = tier_f;
        cmd_addr  = addr_f;
        cmd_size  = size_f;
      end
    end

    @(negedge clk);
    cmd_valid = 1'b0;

    // Drain: the last accepted op's response appears 1 cycle after its
    // acceptance edge; wait a few extra full cycles (generous margin) so the
    // response-capture process below has definitely flushed it, then close.
    repeat (4) @(posedge clk);
    #3;

    $display("X7_STAT total_ops=%0d responses_written=%0d", total_ops, responses_written);
    if (responses_written != total_ops)
      $fatal(1, "response count %0d != accepted op count %0d", responses_written, total_ops);

    $fclose(fd_in);
    $fclose(fd_out);
    $finish;
  end

  // Independent response-capture process: every accepted op produces exactly
  // one response exactly 1 cycle later (opt_placement_table.sv: rsp_valid <=
  // req_valid_q, unconditionally), so simply logging every cycle rsp_valid is
  // high, in order, reconstructs the full per-op response stream.
  always @(posedge clk) begin
    #2;
    if (rst_n === 1'b1 && rsp_valid === 1'b1) begin
      $fdisplay(fd_out,
        "%01x %01b %01b %01x %01x %016x %010x %04x %02x %01b %01b %032x %01x %016x %010x",
        rsp_op, rsp_hit, rsp_err, rsp_state, rsp_tier, rsp_addr, rsp_size,
        rsp_refcnt, rsp_version, rsp_alloc_fail, rsp_victim_valid,
        rsp_victim_fp, rsp_victim_tier, rsp_victim_addr, rsp_victim_size);
      responses_written = responses_written + 1;
    end
  end

  initial begin
    #200_000_000;  // generous absolute safety net; real runs end via $finish above
    $fatal(1, "x7_tb_driver timeout");
  end

endmodule
