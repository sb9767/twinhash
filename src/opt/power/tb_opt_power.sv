`timescale 1ns/1ps

// Stimulus-file testbench for activity-based (SAIF) power runs of
// opt_placement_table.  It runs on the RTL or on the mapped netlist.
//
// Stimulus files come from gen_micro.py (see opt_model.py).  One record per
// line:
//   C <op> <fp> <tier> <addr> <size> <rsp>  one request in one cycle; fp, addr,
//                                           size and the packed expected
//                                           response are hex ('-' skips the check)
//   I <n>                                   n idle cycles
//   S / E                                   start / end of the measured window
//   # ...                                   comment
// Requests are driven on the falling edge.  Idle cycles drop cmd_valid and hold
// the other request pins, so idle inputs do not toggle.  Every response is
// compared with the expected one on the edge after acceptance, as in
// tb/tb_opt_placement_table_rand.sv.  Toggles of the DUT are recorded only
// inside the S..E window.
//
// Plusargs: +OPS=<file> +SAIF=<file> +CLK_PS=<period, default 2250> +NO_SAIF
module tb_opt_power;
  localparam int FP_W   = 128;
  localparam int ADDR_W = 64;
  localparam int SIZE_W = 40;
  localparam int REF_W  = 16;
  localparam int VER_W  = 8;
  localparam int RSP_W  = 376;

  logic              clk;
  logic              rst_n;
  logic              cmd_valid;
  logic              cmd_ready;
  logic [3:0]        cmd_op;
  logic [FP_W-1:0]   cmd_fp;
  logic [2:0]        cmd_tier;
  logic [ADDR_W-1:0] cmd_addr;
  logic [SIZE_W-1:0] cmd_size;

  logic              rsp_valid;
  logic [3:0]        rsp_op;
  logic              rsp_hit;
  logic              rsp_err;
  logic [1:0]        rsp_state;
  logic [2:0]        rsp_tier;
  logic [ADDR_W-1:0] rsp_addr;
  logic [SIZE_W-1:0] rsp_size;
  logic [REF_W-1:0]  rsp_refcnt;
  logic [VER_W-1:0]  rsp_version;
  logic              rsp_alloc_fail;
  logic              rsp_victim_valid;
  logic [FP_W-1:0]   rsp_victim_fp;
  logic [2:0]        rsp_victim_tier;
  logic [ADDR_W-1:0] rsp_victim_addr;
  logic [SIZE_W-1:0] rsp_victim_size;

  logic [RSP_W-1:0]  got;
  assign got = {rsp_op, rsp_hit, rsp_err, rsp_state, rsp_tier, rsp_addr,
                rsp_size, rsp_refcnt, rsp_version, rsp_alloc_fail,
                rsp_victim_valid, rsp_victim_fp, rsp_victim_tier,
                rsp_victim_addr, rsp_victim_size};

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

  int unsigned clk_ps;
  initial begin
    clk_ps = 2250;
    void'($value$plusargs("CLK_PS=%d", clk_ps));
    clk = 1'b0;
    forever #(clk_ps / 2000.0) clk = ~clk;
  end

  // Values the driver puts on the pins for the current cycle.
  logic [RSP_W-1:0] drv_exp;
  bit               drv_chk;
  bit               in_window;

  // --------------------------------------------------------------------------
  // Response check and window statistics
  // --------------------------------------------------------------------------
  bit               pend_valid;
  bit               pend_chk;
  logic [RSP_W-1:0] pend_exp;
  longint unsigned  win_cycles, win_reqs, win_hit, win_err, win_alloc_fail;
  longint unsigned  win_victim;
  longint unsigned  win_ops [16];
  longint unsigned  checked, mismatches;

  always @(posedge clk) begin
    bit               acc;
    bit               chk_now;
    logic [RSP_W-1:0] exp_now;
    bit               win_now;
    acc     = rst_n && cmd_valid && cmd_ready;
    chk_now = drv_chk;
    exp_now = drv_exp;
    win_now = in_window;
    if (acc && win_now) begin
      win_reqs++;
      win_ops[cmd_op]++;
    end
    if (win_now) win_cycles++;
    #0.2;  // registered outputs have settled
    if (rst_n) begin
      if (rsp_valid !== pend_valid) begin
        mismatches++;
        if (mismatches <= 10)
          $display("ERROR: rsp_valid=%b, expected %b at %0t", rsp_valid,
                   pend_valid, $time);
      end else if (pend_valid) begin
        checked++;
        if (pend_chk && (got !== pend_exp)) begin
          mismatches++;
          if (mismatches <= 10)
            $display("ERROR: response mismatch at %0t\n  got %h\n  exp %h",
                     $time, got, pend_exp);
        end
        if (win_now) begin
          win_hit        += rsp_hit;
          win_err        += rsp_err;
          win_alloc_fail += rsp_alloc_fail;
          win_victim     += rsp_victim_valid;
        end
      end
    end
    pend_valid = acc;
    pend_chk   = chk_now;
    pend_exp   = exp_now;
  end

  // --------------------------------------------------------------------------
  // Stimulus driver
  // --------------------------------------------------------------------------
  string ops_file, saif_file, line, rsp_str;
  int    fd, n, op, tier, lineno;
  bit    do_saif, win_started, win_ended;
  logic [FP_W-1:0]   fp;
  logic [ADDR_W-1:0] addr;
  logic [SIZE_W-1:0] size;
  logic [RSP_W-1:0]  rsp_exp;

  initial begin
    if (!$value$plusargs("OPS=%s", ops_file)) $fatal(1, "missing +OPS=<file>");
    if (!$value$plusargs("SAIF=%s", saif_file)) saif_file = "opt_power.saif";
    do_saif = !$test$plusargs("NO_SAIF");
    fd = $fopen(ops_file, "r");
    if (fd == 0) $fatal(1, "cannot open %s", ops_file);
    if (do_saif) begin
      $set_gate_level_monitoring("on");
      $set_toggle_region(tb_opt_power.dut);
    end

    rst_n     = 1'b0;
    cmd_valid = 1'b0;
    cmd_op    = '0;
    cmd_fp    = '0;
    cmd_tier  = '0;
    cmd_addr  = '0;
    cmd_size  = '0;
    drv_chk   = 1'b0;
    drv_exp   = '0;
    in_window = 1'b0;
    repeat (4) @(negedge clk);
    rst_n = 1'b1;
    @(negedge clk);
    while (cmd_ready !== 1'b1) @(negedge clk);  // 256-cycle table clear

    lineno = 0;
    while ($fgets(line, fd)) begin
      lineno++;
      if (line.len() == 0 || line[0] == "#" || line[0] == "\n") continue;
      case (line[0])
        "C": begin
          if ($sscanf(line, "C %d %h %d %h %h %s", op, fp, tier, addr, size,
                      rsp_str) != 6)
            $fatal(1, "%s:%0d: bad request record", ops_file, lineno);
          if (cmd_ready !== 1'b1)
            $fatal(1, "%s:%0d: cmd_ready is low", ops_file, lineno);
          drv_chk = (rsp_str != "-");
          if (drv_chk) void'($sscanf(rsp_str, "%h", rsp_exp));
          drv_exp   = rsp_exp;
          cmd_valid = 1'b1;
          cmd_op    = 4'(op);
          cmd_fp    = fp;
          cmd_tier  = 3'(tier);
          cmd_addr  = addr;
          cmd_size  = size;
          @(negedge clk);
        end
        "I": begin
          if ($sscanf(line, "I %d", n) != 1)
            $fatal(1, "%s:%0d: bad idle record", ops_file, lineno);
          cmd_valid = 1'b0;
          drv_chk   = 1'b0;
          repeat (n) @(negedge clk);
        end
        "S": begin
          if (win_started) $fatal(1, "%s:%0d: second S record", ops_file, lineno);
          win_started = 1'b1;
          in_window   = 1'b1;
          if (do_saif) $toggle_start();
        end
        "E": begin
          if (!in_window) $fatal(1, "%s:%0d: E without S", ops_file, lineno);
          in_window = 1'b0;
          win_ended = 1'b1;
          if (do_saif) $toggle_stop();
        end
        default: $fatal(1, "%s:%0d: unknown record '%s'", ops_file, lineno, line);
      endcase
    end
    $fclose(fd);
    cmd_valid = 1'b0;
    drv_chk   = 1'b0;
    repeat (4) @(negedge clk);
    if (in_window) begin
      in_window = 1'b0;
      win_ended = 1'b1;
      if (do_saif) $toggle_stop();
    end
    if (do_saif && win_started)
      $toggle_report(saif_file, 1.0e-9, "tb_opt_power.dut");

    $display("WINDOW: cycles=%0d requests=%0d clk_ps=%0d", win_cycles, win_reqs,
             clk_ps);
    $display("WINDOW_OPS: LOOKUP=%0d FILL_START=%0d FILL_COMMIT=%0d INSERT=%0d PROMOTE=%0d DEMOTE=%0d EVICT=%0d REF_INC=%0d REF_DEC=%0d VER_BUMP=%0d",
             win_ops[0], win_ops[1], win_ops[2], win_ops[3], win_ops[4],
             win_ops[5], win_ops[6], win_ops[7], win_ops[8], win_ops[9]);
    $display("WINDOW_RSP: hit=%0d err=%0d alloc_fail=%0d victim=%0d", win_hit,
             win_err, win_alloc_fail, win_victim);
    if (mismatches != 0)
      $fatal(1, "FAIL: %0d mismatches in %0d responses", mismatches, checked);
    if (!win_started || !win_ended)
      $fatal(1, "FAIL: the stimulus has no complete S..E window");
    $display("PASS: %0d responses checked (%s)", checked, ops_file);
    $finish;
  end

endmodule
