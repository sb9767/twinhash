`timescale 1ns/1ps

// Reference-model random regression for opt_placement_table.
//
// A sequential golden model applies one request at a time and predicts every
// response.  Responses are compared in order, so the check does not depend on
// how the DUT overlaps reads and writebacks internally; the protocol latency
// (response on the edge after acceptance) is checked separately.  Stimulus is
// concentrated on a few sets with a fingerprint pool larger than the
// associativity, so back-to-back same-set requests, full sets, PLRU victims,
// allocation failures and the error paths all occur often.  The run fails if
// any of those cases is never exercised.
//
// Plusargs: +SEED=<n> +NUM_OPS=<n> +NSETS=<n> +POOL=<n>
module tb_opt_placement_table_rand;
  localparam int FP_W   = 128;
  localparam int ADDR_W = 64;
  localparam int SIZE_W = 40;
  localparam int REF_W  = 16;
  localparam int VER_W  = 8;
  localparam int WAYS   = 8;
  localparam int SETS   = 256;

  localparam logic [3:0] OP_LOOKUP      = 4'd0;
  localparam logic [3:0] OP_FILL_START  = 4'd1;
  localparam logic [3:0] OP_FILL_COMMIT = 4'd2;
  localparam logic [3:0] OP_INSERT      = 4'd3;
  localparam logic [3:0] OP_PROMOTE     = 4'd4;
  localparam logic [3:0] OP_DEMOTE      = 4'd5;
  localparam logic [3:0] OP_EVICT       = 4'd6;
  localparam logic [3:0] OP_REF_INC     = 4'd7;
  localparam logic [3:0] OP_REF_DEC     = 4'd8;
  localparam logic [3:0] OP_VER_BUMP    = 4'd9;

  localparam logic [1:0] ST_INVALID  = 2'd0;
  localparam logic [1:0] ST_FILLING  = 2'd1;
  localparam logic [1:0] ST_RESIDENT = 2'd2;

  typedef struct packed {
    logic [1:0]        state;
    logic [FP_W-1:0]   fp;
    logic [2:0]        tier;
    logic [ADDR_W-1:0] addr;
    logic [SIZE_W-1:0] size;
    logic [REF_W-1:0]  refcnt;
    logic [VER_W-1:0]  ver;
  } entry_t;

  typedef struct packed {
    logic [3:0]        op;
    logic              hit;
    logic              err;
    logic [1:0]        state;
    logic [2:0]        tier;
    logic [ADDR_W-1:0] addr;
    logic [SIZE_W-1:0] size;
    logic [REF_W-1:0]  refcnt;
    logic [VER_W-1:0]  version;
    logic              alloc_fail;
    logic              victim_valid;
    logic [FP_W-1:0]   victim_fp;
    logic [2:0]        victim_tier;
    logic [ADDR_W-1:0] victim_addr;
    logic [SIZE_W-1:0] victim_size;
  } rsp_t;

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

  rsp_t got;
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

  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  // --------------------------------------------------------------------------
  // Sequential golden model (same semantics as the original single-cycle RTL)
  // --------------------------------------------------------------------------
  entry_t     mdl_entry [SETS][WAYS];
  logic [6:0] mdl_plru  [SETS];

  function automatic logic [2:0] plru_pick(input logic [6:0] tree);
    logic [2:0] way;
    int node;
    way  = '0;
    node = 0;
    for (int level = 0; level < 3; level++) begin
      way  = {way[1:0], tree[node]};
      node = 2*node + 1 + int'(tree[node]);
    end
    return way;
  endfunction

  function automatic logic [6:0] plru_touch(input logic [6:0] tree,
                                            input logic [2:0] way);
    logic [6:0] touched;
    int node;
    touched = tree;
    node    = 0;
    for (int level = 2; level >= 0; level--) begin
      touched[node] = ~way[level];
      node = 2*node + 1 + int'(way[level]);
    end
    return touched;
  endfunction

  function automatic void model_reset();
    for (int s = 0; s < SETS; s++) begin
      mdl_plru[s] = '0;
      for (int w = 0; w < WAYS; w++)
        mdl_entry[s][w] = '0;
    end
  endfunction

  // Applies one request to the model.  `wrote`/`wr_way` report the writeback.
  function automatic rsp_t model_exec(input  logic [3:0]        op,
                                      input  logic [FP_W-1:0]   fp,
                                      input  logic [2:0]        tier,
                                      input  logic [ADDR_W-1:0] addr,
                                      input  logic [SIZE_W-1:0] size,
                                      output bit                wrote,
                                      output int                wr_way);
    rsp_t       r;
    entry_t     e;
    int         set;
    logic [WAYS-1:0] hit_v, free_v, evict_v;
    bit         hit_any, free_any, victim_any, do_alloc, alloc_via_victim;
    int         hit_way, free_way, victim_way, target_way;

    set = int'(fp[7:0]);
    for (int w = 0; w < WAYS; w++) begin
      e = mdl_entry[set][w];
      hit_v[w]   = (e.state != ST_INVALID) && (e.fp == fp);
      free_v[w]  = (e.state == ST_INVALID);
      evict_v[w] = (e.state == ST_RESIDENT) && (e.refcnt == '0);
    end

    // Same tie-breaks as the RTL: the last matching way wins for a hit, the
    // lowest free way for allocation, and the lowest evictable way when the
    // PLRU choice cannot be evicted.
    hit_any = |hit_v;
    hit_way = 0;
    for (int w = 0; w < WAYS; w++)
      if (hit_v[w]) hit_way = w;
    free_any = |free_v;
    free_way = 0;
    for (int w = WAYS-1; w >= 0; w--)
      if (free_v[w]) free_way = w;
    victim_any = |evict_v;
    victim_way = int'(plru_pick(mdl_plru[set]));
    if (!evict_v[victim_way])
      for (int w = WAYS-1; w >= 0; w--)
        if (evict_v[w]) victim_way = w;

    do_alloc = ((op == OP_INSERT) || (op == OP_FILL_START)) && !hit_any;
    alloc_via_victim = do_alloc && !free_any && victim_any;
    target_way = hit_way;
    if (do_alloc)
      target_way = free_any ? free_way : victim_way;

    r      = '0;
    r.op   = op;
    r.hit  = hit_any;
    wrote  = 1'b0;
    wr_way = target_way;
    if (hit_any) begin
      e         = mdl_entry[set][hit_way];
      r.state   = e.state;
      r.tier    = e.tier;
      r.addr    = e.addr;
      r.size    = e.size;
      r.refcnt  = e.refcnt;
      r.version = e.ver;
    end

    case (op)
      OP_LOOKUP: begin
        if (hit_any)
          mdl_plru[set] = plru_touch(mdl_plru[set], 3'(hit_way));
      end

      OP_FILL_START, OP_INSERT: begin
        if (hit_any) begin
          r.err = 1'b1;
        end else if (!free_any && !victim_any) begin
          r.alloc_fail = 1'b1;
        end else begin
          if (alloc_via_victim) begin
            e              = mdl_entry[set][target_way];
            r.victim_valid = 1'b1;
            r.victim_fp    = e.fp;
            r.victim_tier  = e.tier;
            r.victim_addr  = e.addr;
            r.victim_size  = e.size;
          end
          e       = '0;
          e.state = (op == OP_INSERT) ? ST_RESIDENT : ST_FILLING;
          e.fp    = fp;
          e.tier  = tier;
          e.addr  = addr;
          e.size  = size;
          mdl_entry[set][target_way] = e;
          mdl_plru[set] = plru_touch(mdl_plru[set], 3'(target_way));
          wrote = 1'b1;
        end
      end

      OP_FILL_COMMIT: begin
        if (!hit_any || (mdl_entry[set][hit_way].state != ST_FILLING)) begin
          r.err = 1'b1;
        end else begin
          e       = mdl_entry[set][hit_way];
          e.state = ST_RESIDENT;
          e.tier  = tier;
          e.addr  = addr;
          e.size  = size;
          mdl_entry[set][hit_way] = e;
          wrote = 1'b1;
        end
      end

      OP_PROMOTE, OP_DEMOTE: begin
        if (!hit_any || (mdl_entry[set][hit_way].state != ST_RESIDENT)) begin
          r.err = 1'b1;
        end else begin
          e      = mdl_entry[set][hit_way];
          e.tier = tier;
          e.addr = addr;
          mdl_entry[set][hit_way] = e;
          if (op == OP_PROMOTE)
            mdl_plru[set] = plru_touch(mdl_plru[set], 3'(hit_way));
          wrote = 1'b1;
        end
      end

      OP_EVICT: begin
        if (!hit_any || (mdl_entry[set][hit_way].refcnt != '0)) begin
          r.err = 1'b1;
        end else begin
          e       = mdl_entry[set][hit_way];
          e.state = ST_INVALID;
          mdl_entry[set][hit_way] = e;
          wrote = 1'b1;
        end
      end

      OP_REF_INC: begin
        if (!hit_any || (mdl_entry[set][hit_way].refcnt == '1)) begin
          r.err = 1'b1;
        end else begin
          e        = mdl_entry[set][hit_way];
          e.refcnt = e.refcnt + REF_W'(1);
          mdl_entry[set][hit_way] = e;
          wrote = 1'b1;
        end
      end

      OP_REF_DEC: begin
        if (!hit_any || (mdl_entry[set][hit_way].refcnt == '0)) begin
          r.err = 1'b1;
        end else begin
          e        = mdl_entry[set][hit_way];
          e.refcnt = e.refcnt - REF_W'(1);
          mdl_entry[set][hit_way] = e;
          wrote = 1'b1;
        end
      end

      OP_VER_BUMP: begin
        if (!hit_any) begin
          r.err = 1'b1;
        end else begin
          e     = mdl_entry[set][hit_way];
          e.ver = e.ver + VER_W'(1);
          mdl_entry[set][hit_way] = e;
          wrote = 1'b1;
        end
      end

      default: r.err = 1'b1;
    endcase
    return r;
  endfunction

  function automatic string fmt_rsp(input rsp_t r);
    return $sformatf("op=%0d hit=%0b err=%0b state=%0d tier=%0d addr=%h size=%h ref=%0d ver=%0d alloc_fail=%0b victim=%0b vfp=%h vtier=%0d vaddr=%h vsize=%h",
                     r.op, r.hit, r.err, r.state, r.tier, r.addr, r.size,
                     r.refcnt, r.version, r.alloc_fail, r.victim_valid,
                     r.victim_fp, r.victim_tier, r.victim_addr, r.victim_size);
  endfunction

  // --------------------------------------------------------------------------
  // Acceptance monitor, latency check, and in-order response scoreboard
  // --------------------------------------------------------------------------
  rsp_t        exp_q [$];
  bit          acc_prev;
  longint      checks;
  longint      cov_ops [16];
  longint      cov_hit, cov_err, cov_alloc, cov_victim, cov_alloc_fail;
  longint      cov_d1, cov_d2, cov_d1d2_same_way;

  // Writebacks of the requests accepted one and two cycles ago (coverage of the
  // DUT's distance-1 and distance-2 forwarding cases).
  bit          h_wrote [2];
  int          h_set   [2];
  int          h_way   [2];

  initial begin
    acc_prev = 1'b0;
    checks   = 0;
    foreach (cov_ops[i]) cov_ops[i] = 0;
    cov_hit           = 0;
    cov_err           = 0;
    cov_alloc         = 0;
    cov_victim        = 0;
    cov_alloc_fail    = 0;
    cov_d1            = 0;
    cov_d2            = 0;
    cov_d1d2_same_way = 0;
    h_wrote = '{1'b0, 1'b0};
    h_set   = '{0, 0};
    h_way   = '{0, 0};
  end

  always @(posedge clk) begin : monitor
    bit   acc_now;
    bit   wrote;
    int   wr_way;
    int   set;
    rsp_t exp;

    // Sampled before this edge's register updates.
    acc_now = rst_n && cmd_valid && cmd_ready;
    if (acc_now) begin
      set = int'(cmd_fp[7:0]);
      exp = model_exec(cmd_op, cmd_fp, cmd_tier, cmd_addr, cmd_size,
                       wrote, wr_way);
      exp_q.push_back(exp);

      cov_ops[cmd_op]++;
      if (exp.hit)          cov_hit++;
      if (exp.err)          cov_err++;
      if (exp.alloc_fail)   cov_alloc_fail++;
      if (exp.victim_valid) cov_victim++;
      if (wrote && ((cmd_op == OP_INSERT) || (cmd_op == OP_FILL_START)))
        cov_alloc++;
      if (h_wrote[0] && (h_set[0] == set)) cov_d1++;
      if (h_wrote[1] && (h_set[1] == set)) cov_d2++;
      if (h_wrote[0] && h_wrote[1] && (h_set[0] == set) && (h_set[1] == set) &&
          (h_way[0] == h_way[1]))
        cov_d1d2_same_way++;
    end
    h_wrote[1] = h_wrote[0];
    h_set[1]   = h_set[0];
    h_way[1]   = h_way[0];
    h_wrote[0] = acc_now && wrote;
    h_set[0]   = acc_now ? set : 0;
    h_way[0]   = acc_now ? wr_way : 0;

    #1;
    if (!rst_n) begin
      acc_prev = 1'b0;
    end else begin
      if (rsp_valid !== acc_prev)
        $fatal(1, "t=%0t rsp_valid latency mismatch: expected=%0b got=%0b",
               $time, acc_prev, rsp_valid);
      if (rsp_valid === 1'b1) begin
        if (exp_q.size() == 0)
          $fatal(1, "t=%0t response without a pending request", $time);
        exp = exp_q.pop_front();
        if (got !== exp)
          $fatal(1, "t=%0t response mismatch (check #%0d)\n  exp: %s\n  got: %s",
                 $time, checks, fmt_rsp(exp), fmt_rsp(got));
        checks++;
      end
      acc_prev = acc_now;
    end
  end

  // --------------------------------------------------------------------------
  // Stimulus
  // --------------------------------------------------------------------------
  int unsigned seed;
  int unsigned num_ops;
  int unsigned nsets;
  int unsigned pool;
  int unsigned resets;
  int          act_set [];
  logic [FP_W-1:0] fp_pool [][];

  task automatic drive_idle_junk();
    cmd_valid = 1'b0;
    cmd_op    = 4'($urandom);
    cmd_fp    = {$urandom, $urandom, $urandom, $urandom};
    cmd_tier  = 3'($urandom);
    cmd_addr  = {$urandom, $urandom};
    cmd_size  = 40'({$urandom, $urandom});
  endtask

  task automatic do_reset();
    int init_cycles;
    @(negedge clk);
    drive_idle_junk();
    rst_n = 1'b0;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    model_reset();
    init_cycles = 0;
    while (cmd_ready !== 1'b1) begin
      @(negedge clk);
      drive_idle_junk();
      init_cycles++;
      if (init_cycles > 300) $fatal(1, "SRAM scrub did not finish");
    end
    resets++;
  endtask

  task automatic drain();
    @(negedge clk);
    drive_idle_junk();
    repeat (3) @(negedge clk);
    if (exp_q.size() != 0)
      $fatal(1, "%0d responses still pending after drain", exp_q.size());
  endtask

  // Weighted opcode choice.  Index i < 10 is opcode i; the last slot is an
  // unsupported opcode.  Profiles shift the table between filling, churning,
  // and pinning (high REF_INC) so sets also run full of unevictable entries.
  function automatic logic [3:0] pick_op(input int profile);
    int w [11];
    int total;
    int r;
    int acc;
    case (profile)
      0:       w = '{15, 15, 10, 30, 4, 3,  5, 10,  5, 2, 1};
      1:       w = '{15,  5, 10, 15, 5, 4, 15, 10, 15, 5, 1};
      default: w = '{10, 15,  5, 25, 4, 2,  3, 30,  3, 2, 1};
    endcase
    total = 0;
    foreach (w[i]) total += w[i];
    r   = $urandom_range(total - 1, 0);
    acc = 0;
    for (int i = 0; i < 11; i++) begin
      acc += w[i];
      if (r < acc)
        return (i < 10) ? 4'(i) : 4'($urandom_range(15, 10));
    end
    return OP_LOOKUP;
  endfunction

  initial begin : stimulus
    int unsigned n;
    int          profile;
    int          valid_pct;
    int          s;
    bit          mid_reset_done;

    seed    = 1;
    num_ops = 200000;
    nsets   = 3;
    pool    = 12;
    void'($value$plusargs("SEED=%d", seed));
    void'($value$plusargs("NUM_OPS=%d", num_ops));
    void'($value$plusargs("NSETS=%d", nsets));
    void'($value$plusargs("POOL=%d", pool));
`ifdef VERILATOR
    void'($urandom(seed));  // no process::srandom in this simulator
`else
    process::self().srandom(seed);
`endif
    resets = 0;

    // Active sets: one random set plus the scrub-boundary sets 0 and 255 when
    // more than one set is requested.
    act_set = new[nsets];
    for (int i = 0; i < nsets; i++) begin
      if (i == 1)      act_set[i] = 255;
      else if (i == 2) act_set[i] = 0;
      else             act_set[i] = $urandom_range(254, 1);
    end
    fp_pool = new[nsets];
    for (int i = 0; i < nsets; i++) begin
      fp_pool[i] = new[pool];
      for (int j = 0; j < pool; j++)
        fp_pool[i][j] = {$urandom, $urandom, $urandom, 24'($urandom),
                         8'(act_set[i])};
    end

    $display("RAND: seed=%0d num_ops=%0d nsets=%0d pool=%0d", seed, num_ops,
             nsets, pool);

    cmd_valid = 1'b0;
    rst_n     = 1'b0;
    drive_idle_junk();
    do_reset();

    mid_reset_done = 1'b0;
    n = 0;
    while (n < num_ops) begin
      if (!mid_reset_done && (n >= num_ops / 2)) begin
        drain();
        do_reset();
        mid_reset_done = 1'b1;
      end
      profile = (n / 2000) % 3;
      case ((n / 1500) % 3)
        0:       valid_pct = 100;
        1:       valid_pct = 85;
        default: valid_pct = 55;
      endcase

      @(negedge clk);
      if ($urandom_range(99, 0) < valid_pct) begin
        if (cmd_ready !== 1'b1) $fatal(1, "cmd_ready dropped during traffic");
        cmd_valid = 1'b1;
        cmd_op    = pick_op(profile);
        if ($urandom_range(99, 0) < 95) begin
          s      = $urandom_range(nsets - 1, 0);
          cmd_fp = ($urandom_range(99, 0) < 90)
                     ? fp_pool[s][$urandom_range(pool - 1, 0)]
                     : {$urandom, $urandom, $urandom, 24'($urandom),
                        8'(act_set[s])};
        end else begin
          cmd_fp = {$urandom, $urandom, $urandom, $urandom};
        end
        cmd_tier = 3'($urandom);
        cmd_addr = {$urandom, $urandom};
        cmd_size = 40'({$urandom, $urandom});
        n++;
      end else begin
        drive_idle_junk();
      end
    end
    drain();

    $display("COVERAGE: ops=%0d hit=%0d err=%0d alloc=%0d victim=%0d alloc_fail=%0d",
             checks, cov_hit, cov_err, cov_alloc, cov_victim, cov_alloc_fail);
    $display("COVERAGE: same-set writeback 1 cycle earlier=%0d, 2 cycles earlier=%0d, both same way=%0d, resets=%0d",
             cov_d1, cov_d2, cov_d1d2_same_way, resets);
    $display("COVERAGE: per-op LOOKUP=%0d FILL_START=%0d FILL_COMMIT=%0d INSERT=%0d PROMOTE=%0d DEMOTE=%0d EVICT=%0d REF_INC=%0d REF_DEC=%0d VER_BUMP=%0d",
             cov_ops[0], cov_ops[1], cov_ops[2], cov_ops[3], cov_ops[4],
             cov_ops[5], cov_ops[6], cov_ops[7], cov_ops[8], cov_ops[9]);
    if (checks != num_ops)
      $fatal(1, "checked %0d responses, expected %0d", checks, num_ops);
    if (cov_victim == 0 || cov_alloc_fail == 0 || cov_err == 0 ||
        cov_d1 == 0 || cov_d2 == 0 || cov_d1d2_same_way == 0 || resets < 2)
      $fatal(1, "coverage hole: a required corner case was never exercised");
    $display("PASS: opt_placement_table random regression (%0d responses checked, seed %0d)",
             checks, seed);
    $finish;
  end

  initial begin
    int unsigned limit_ops;
    limit_ops = 200000;
    void'($value$plusargs("NUM_OPS=%d", limit_ops));
    #(64'(limit_ops) * 40 + 200000);
    $fatal(1, "testbench timeout");
  end

endmodule
