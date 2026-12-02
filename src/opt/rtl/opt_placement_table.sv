`timescale 1ns/1ps
// ============================================================================
// opt_placement_table.sv: TwinHash OPT (Object Placement Table)
//
// An exclusive, tiered placement directory tagged by content fingerprint
// (BLAKE2b-128). For each object it records which tier and physical address
// hold its bytes, its size, and how many users reference it. The table does
// not move bytes. An external mover performs the copy, and this module is the
// map that the move reads and updates (Section IV-C).
//
// Operations: LOOKUP, FILL_START, FILL_COMMIT, INSERT, PROMOTE, DEMOTE, EVICT,
// REF_INC, REF_DEC, VER_BUMP. An entry goes from FILLING to RESIDENT. When a
// set is full, INSERT evicts a tree-PLRU victim among entries with refcount 0
// and reports it.
//
// Configuration:
//   2048 entries / 8 ways = 256 sets
//   entry = state(2) + fingerprint(128) + tier(3) + address(64)
//         + size(40) + refcount(16) + version(8) = 261 bits
//   one 256-row two-port SRAM per way, 8 in total
//
// The SRAM size in the paper adds ECC and alignment to this 261-bit logical
// payload. This implementation has no ECC.
//
// Each way memory has independent synchronous read and write ports. A request
// reads every way and responds on the next cycle. The writeback of one request
// overlaps the read of the next, so the table accepts one request per cycle.
//
// Write-behind: the writeback computed in the response cycle is held in wb_*
// and written to the way memory on the next edge. The critical loop therefore
// ends at a flop (SRAM read, compare and update, flop), and the write wiring to
// the eight memories and the next request's read-suppression decision are out
// of the loop. Back-to-back requests to the same set use two levels of
// forwarding:
//   - distance 1: the previous write is still in wb_*, so the memory read is
//     stale. Use wb_*.
//   - distance 2: that write is committed on this read edge. The same way's
//     read is turned off to avoid a same-row read/write collision, and fw2_*
//     supplies the value.
//   Priority: distance 1, then distance 2, then the memory read. The response
//   latency stays one cycle.
//
// The SRAM has no reset pin, so after reset the eight ways are cleared in
// parallel for 256 cycles, with cmd_ready low. Tree-PLRU state is held in
// standard cells.
// ============================================================================


module opt_placement_table #(
  parameter int FP_W    = 128,
  parameter int ENTRIES = 2048,
  parameter int WAYS    = 8,
  parameter int ADDR_W  = 64,
  parameter int SIZE_W  = 40,
  parameter int REF_W   = 16,
  parameter int VER_W   = 8
) (
  input  logic                clk,
  input  logic                rst_n,

  input  logic                cmd_valid,
  output logic                cmd_ready,
  input  logic [3:0]          cmd_op,
  input  logic [FP_W-1:0]     cmd_fp,
  input  logic [2:0]          cmd_tier,
  input  logic [ADDR_W-1:0]   cmd_addr,
  input  logic [SIZE_W-1:0]   cmd_size,

  output logic                rsp_valid,
  output logic [3:0]          rsp_op,
  output logic                rsp_hit,
  output logic                rsp_err,
  output logic [1:0]          rsp_state,
  output logic [2:0]          rsp_tier,
  output logic [ADDR_W-1:0]   rsp_addr,
  output logic [SIZE_W-1:0]   rsp_size,
  output logic [REF_W-1:0]    rsp_refcnt,
  output logic [VER_W-1:0]    rsp_version,
  output logic                rsp_alloc_fail,
  output logic                rsp_victim_valid,
  output logic [FP_W-1:0]     rsp_victim_fp,
  output logic [2:0]          rsp_victim_tier,
  output logic [ADDR_W-1:0]   rsp_victim_addr,
  output logic [SIZE_W-1:0]   rsp_victim_size
);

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

  localparam int SETS    = ENTRIES / WAYS;
  localparam int SET_W   = (SETS <= 2) ? 1 : $clog2(SETS);
  localparam int WAY_W   = (WAYS <= 2) ? 1 : $clog2(WAYS);
  localparam int PLRU_W  = WAYS - 1;
  localparam int ENTRY_W = 2 + FP_W + 3 + ADDR_W + SIZE_W + REF_W + VER_W;

  localparam int VER_L   = 0;
  localparam int VER_H   = VER_L + VER_W - 1;
  localparam int REF_L   = VER_H + 1;
  localparam int REF_H   = REF_L + REF_W - 1;
  localparam int SIZE_L  = REF_H + 1;
  localparam int SIZE_H  = SIZE_L + SIZE_W - 1;
  localparam int ADDR_L  = SIZE_H + 1;
  localparam int ADDR_H  = ADDR_L + ADDR_W - 1;
  localparam int TIER_L  = ADDR_H + 1;
  localparam int TIER_H  = TIER_L + 3 - 1;
  localparam int FP_L    = TIER_H + 1;
  localparam int FP_H    = FP_L + FP_W - 1;
  localparam int STATE_L = FP_H + 1;
  localparam int STATE_H = STATE_L + 2 - 1;

  // This implementation is bound to the synthesized 2048-entry, 8-way configuration.
  initial begin : p_macro_configuration_check
    if (FP_W != 128 || ENTRIES != 2048 || WAYS != 8 || ADDR_W != 64 ||
        SIZE_W != 40 || REF_W != 16 || VER_W != 8 || SETS != 256 ||
        ENTRY_W != 261)
      $fatal(1, "opt_placement_table parameters do not match the 2048-entry, 8-way configuration");
  end

  function automatic logic [ENTRY_W-1:0] pack_entry(
    input logic [1:0]        state,
    input logic [FP_W-1:0]   fp,
    input logic [2:0]        tier,
    input logic [ADDR_W-1:0] addr,
    input logic [SIZE_W-1:0] size,
    input logic [REF_W-1:0]  refcnt,
    input logic [VER_W-1:0]  version
  );
    pack_entry = {state, fp, tier, addr, size, refcnt, version};
  endfunction

  function automatic logic [WAY_W-1:0] plru_pick(
    input logic [PLRU_W-1:0] tree
  );
    logic [WAY_W-1:0] way;
    int node;
    begin
      way = '0;
      node = 0;
      for (int level = 0; level < WAY_W; level++) begin
        way = {way[WAY_W-2:0], tree[node]};
        node = 2*node + 1 + int'(tree[node]);
      end
      plru_pick = way;
    end
  endfunction

  function automatic logic [PLRU_W-1:0] plru_touch(
    input logic [PLRU_W-1:0] tree,
    input logic [WAY_W-1:0]  way
  );
    logic [PLRU_W-1:0] touched;
    int node;
    begin
      touched = tree;
      node = 0;
      for (int level = WAY_W-1; level >= 0; level--) begin
        touched[node] = ~way[level];
        node = 2*node + 1 + int'(way[level]);
      end
      plru_touch = touched;
    end
  endfunction

  logic [PLRU_W-1:0] plru_q [0:SETS-1];

  logic               init_active_q;
  logic [SET_W-1:0]   init_addr_q;

  logic               req_valid_q;
  logic [3:0]         req_op_q;
  logic [FP_W-1:0]    req_fp_q;
  logic [2:0]         req_tier_q;
  logic [ADDR_W-1:0]  req_addr_q;
  logic [SIZE_W-1:0]  req_size_q;
  logic [SET_W-1:0]   req_set_q;

  // Write-behind register: the writeback computed in the response cycle is
  // written to the way memory on the following edge.
  logic               wb_valid_q;
  logic [WAY_W-1:0]   wb_way_q;
  logic [SET_W-1:0]   wb_set_q;
  logic [ENTRY_W-1:0] wb_data_q;

  // The write the way memory took on the most recent edge.  A read issued on that
  // same edge had its colliding way suppressed and takes the value from here.
  logic               fw2_valid_q;
  logic [WAY_W-1:0]   fw2_way_q;
  logic [SET_W-1:0]   fw2_set_q;
  logic [ENTRY_W-1:0] fw2_data_q;

  logic [ENTRY_W-1:0] macro_rdata [0:WAYS-1];
  logic [ENTRY_W-1:0] way_data    [0:WAYS-1];
  logic [1:0]         way_state   [0:WAYS-1];
  logic [FP_W-1:0]    way_fp      [0:WAYS-1];
  logic [2:0]         way_tier    [0:WAYS-1];
  logic [ADDR_W-1:0]  way_addr    [0:WAYS-1];
  logic [SIZE_W-1:0]  way_size    [0:WAYS-1];
  logic [REF_W-1:0]   way_ref     [0:WAYS-1];
  logic [VER_W-1:0]   way_ver     [0:WAYS-1];

  logic [WAYS-1:0]    macro_rd_en;
  logic [SET_W-1:0]   macro_rd_addr;
  logic [WAYS-1:0]    macro_wr_en;
  logic [SET_W-1:0]   macro_wr_addr;
  logic [ENTRY_W-1:0] macro_wr_data;

  logic               op_wr_en;
  logic [WAY_W-1:0]   op_wr_way;
  logic [SET_W-1:0]   op_wr_set;
  logic [ENTRY_W-1:0] op_wr_data;

  logic               plru_wr_en;
  logic [SET_W-1:0]   plru_wr_set;
  logic [PLRU_W-1:0]  plru_wr_data;

  logic               accept;
  assign cmd_ready     = ~init_active_q;
  assign accept        = cmd_valid && cmd_ready;
  assign macro_rd_addr = cmd_fp[SET_W-1:0];
  assign macro_wr_addr = init_active_q ? init_addr_q : wb_set_q;
  assign macro_wr_data = init_active_q ? '0 : wb_data_q;

  always_comb begin
    for (int way = 0; way < WAYS; way++) begin
      // The write held in wb_* commits on this edge.  A same-row read of the
      // same way would collide with that write (an SRAM model flags it as a
      // read/write conflict), so suppress it; fw2_* supplies the value instead.
      macro_rd_en[way] = accept &&
                         !(wb_valid_q && (wb_way_q == WAY_W'(way)) &&
                           (cmd_fp[SET_W-1:0] == wb_set_q));
      macro_wr_en[way] = init_active_q ||
                         (wb_valid_q && (wb_way_q == WAY_W'(way)));
    end
  end

  generate
    for (genvar way = 0; way < WAYS; way++) begin : g_way_sram
      opt_placement_table_rf2_way u_way_sram (
        .clk     (clk),
        .rd_en   (macro_rd_en[way]),
        .rd_addr (macro_rd_addr),
        .rd_data (macro_rdata[way]),
        .wr_en   (macro_wr_en[way]),
        .wr_addr (macro_wr_addr),
        .wr_data (macro_wr_data)
      );
    end
  endgenerate

  logic [WAYS-1:0] way_hit;
  logic [WAYS-1:0] way_free;
  logic [WAYS-1:0] way_evictable;

  always_comb begin
    for (int way = 0; way < WAYS; way++) begin
      // Youngest write wins: wb_* (previous request, not yet in the memory, so
      // the memory read is stale) over fw2_* (written on the read edge, read
      // suppressed) over the memory read data.
      if (wb_valid_q && (wb_set_q == req_set_q) &&
          (wb_way_q == WAY_W'(way)))
        way_data[way] = wb_data_q;
      else if (fw2_valid_q && (fw2_set_q == req_set_q) &&
               (fw2_way_q == WAY_W'(way)))
        way_data[way] = fw2_data_q;
      else
        way_data[way] = macro_rdata[way];

      way_ver[way]   = way_data[way][VER_H:VER_L];
      way_ref[way]   = way_data[way][REF_H:REF_L];
      way_size[way]  = way_data[way][SIZE_H:SIZE_L];
      way_addr[way]  = way_data[way][ADDR_H:ADDR_L];
      way_tier[way]  = way_data[way][TIER_H:TIER_L];
      way_fp[way]    = way_data[way][FP_H:FP_L];
      way_state[way] = way_data[way][STATE_H:STATE_L];

      way_hit[way]       = (way_state[way] != ST_INVALID) &&
                           (way_fp[way] == req_fp_q);
      way_free[way]      = (way_state[way] == ST_INVALID);
      way_evictable[way] = (way_state[way] == ST_RESIDENT) &&
                           (way_ref[way] == '0);
    end
  end

  logic             hit_any;
  logic [WAY_W-1:0] hit_way;
  logic             free_any;
  logic [WAY_W-1:0] free_way;
  logic             victim_any;
  logic [WAY_W-1:0] victim_way;

  always_comb begin
    hit_any = 1'b0;
    hit_way = '0;
    for (int way = 0; way < WAYS; way++) begin
      if (way_hit[way]) begin
        hit_any = 1'b1;
        hit_way = WAY_W'(way);
      end
    end

    free_any = 1'b0;
    free_way = '0;
    for (int way = WAYS-1; way >= 0; way--) begin
      if (way_free[way]) begin
        free_any = 1'b1;
        free_way = WAY_W'(way);
      end
    end

    victim_any = |way_evictable;
    victim_way = plru_pick(plru_q[req_set_q]);
    if (!way_evictable[victim_way]) begin
      for (int way = WAYS-1; way >= 0; way--)
        if (way_evictable[way])
          victim_way = WAY_W'(way);
    end
  end

  logic [WAY_W-1:0] target_way;
  logic             do_alloc;
  logic             alloc_via_victim;

  always_comb begin
    target_way = hit_way;
    do_alloc = ((req_op_q == OP_INSERT) ||
                (req_op_q == OP_FILL_START)) && !hit_any;
    alloc_via_victim = do_alloc && !free_any && victim_any;
    if (do_alloc)
      target_way = free_any ? free_way : victim_way;
  end

  logic [3:0]        rsp_op_d;
  logic              rsp_hit_d;
  logic              rsp_err_d;
  logic [1:0]        rsp_state_d;
  logic [2:0]        rsp_tier_d;
  logic [ADDR_W-1:0] rsp_addr_d;
  logic [SIZE_W-1:0] rsp_size_d;
  logic [REF_W-1:0]  rsp_refcnt_d;
  logic [VER_W-1:0]  rsp_version_d;
  logic              rsp_alloc_fail_d;
  logic              rsp_victim_valid_d;
  logic [FP_W-1:0]   rsp_victim_fp_d;
  logic [2:0]        rsp_victim_tier_d;
  logic [ADDR_W-1:0] rsp_victim_addr_d;
  logic [SIZE_W-1:0] rsp_victim_size_d;

  always_comb begin
    rsp_op_d           = req_op_q;
    rsp_hit_d          = hit_any;
    rsp_err_d          = 1'b0;
    rsp_state_d        = ST_INVALID;
    rsp_tier_d         = '0;
    rsp_addr_d         = '0;
    rsp_size_d         = '0;
    rsp_refcnt_d       = '0;
    rsp_version_d      = '0;
    rsp_alloc_fail_d   = 1'b0;
    rsp_victim_valid_d = 1'b0;
    rsp_victim_fp_d    = '0;
    rsp_victim_tier_d  = '0;
    rsp_victim_addr_d  = '0;
    rsp_victim_size_d  = '0;

    op_wr_en   = 1'b0;
    op_wr_way  = target_way;
    op_wr_set  = req_set_q;
    op_wr_data = '0;

    plru_wr_en   = 1'b0;
    plru_wr_set  = req_set_q;
    plru_wr_data = plru_q[req_set_q];

    if (hit_any) begin
      rsp_state_d   = way_state[hit_way];
      rsp_tier_d    = way_tier[hit_way];
      rsp_addr_d    = way_addr[hit_way];
      rsp_size_d    = way_size[hit_way];
      rsp_refcnt_d  = way_ref[hit_way];
      rsp_version_d = way_ver[hit_way];
    end

    if (req_valid_q) begin
      unique case (req_op_q)
        OP_LOOKUP: begin
          if (hit_any) begin
            plru_wr_en   = 1'b1;
            plru_wr_data = plru_touch(plru_q[req_set_q], hit_way);
          end
        end

        OP_FILL_START, OP_INSERT: begin
          if (hit_any) begin
            rsp_err_d = 1'b1;
          end else if (!free_any && !victim_any) begin
            rsp_alloc_fail_d = 1'b1;
          end else begin
            if (alloc_via_victim) begin
              rsp_victim_valid_d = 1'b1;
              rsp_victim_fp_d    = way_fp[target_way];
              rsp_victim_tier_d  = way_tier[target_way];
              rsp_victim_addr_d  = way_addr[target_way];
              rsp_victim_size_d  = way_size[target_way];
            end
            op_wr_en   = 1'b1;
            op_wr_way  = target_way;
            op_wr_data = pack_entry(
              (req_op_q == OP_INSERT) ? ST_RESIDENT : ST_FILLING,
              req_fp_q, req_tier_q, req_addr_q, req_size_q, '0, '0
            );
            plru_wr_en   = 1'b1;
            plru_wr_data = plru_touch(plru_q[req_set_q], target_way);
          end
        end

        OP_FILL_COMMIT: begin
          if (!hit_any || (way_state[hit_way] != ST_FILLING)) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[STATE_H:STATE_L] = ST_RESIDENT;
            op_wr_data[TIER_H:TIER_L]   = req_tier_q;
            op_wr_data[ADDR_H:ADDR_L]   = req_addr_q;
            op_wr_data[SIZE_H:SIZE_L]   = req_size_q;
          end
        end

        OP_PROMOTE, OP_DEMOTE: begin
          if (!hit_any || (way_state[hit_way] != ST_RESIDENT)) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[TIER_H:TIER_L] = req_tier_q;
            op_wr_data[ADDR_H:ADDR_L] = req_addr_q;
            if (req_op_q == OP_PROMOTE) begin
              plru_wr_en   = 1'b1;
              plru_wr_data = plru_touch(plru_q[req_set_q], hit_way);
            end
          end
        end

        OP_EVICT: begin
          if (!hit_any || (way_ref[hit_way] != '0)) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[STATE_H:STATE_L] = ST_INVALID;
          end
        end

        OP_REF_INC: begin
          if (!hit_any || (way_ref[hit_way] == '1)) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[REF_H:REF_L] = way_ref[hit_way] + REF_W'(1);
          end
        end

        OP_REF_DEC: begin
          if (!hit_any || (way_ref[hit_way] == '0)) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[REF_H:REF_L] = way_ref[hit_way] - REF_W'(1);
          end
        end

        OP_VER_BUMP: begin
          if (!hit_any) begin
            rsp_err_d = 1'b1;
          end else begin
            op_wr_en   = 1'b1;
            op_wr_way  = hit_way;
            op_wr_data = way_data[hit_way];
            op_wr_data[VER_H:VER_L] = way_ver[hit_way] + VER_W'(1);
          end
        end

        default: rsp_err_d = 1'b1;
      endcase
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      init_active_q <= 1'b1;
      init_addr_q   <= '0;
      req_valid_q   <= 1'b0;
      req_op_q      <= '0;
      req_fp_q      <= '0;
      req_tier_q    <= '0;
      req_addr_q    <= '0;
      req_size_q    <= '0;
      req_set_q     <= '0;
      wb_valid_q    <= 1'b0;
      wb_way_q      <= '0;
      wb_set_q      <= '0;
      wb_data_q     <= '0;
      fw2_valid_q   <= 1'b0;
      fw2_way_q     <= '0;
      fw2_set_q     <= '0;
      fw2_data_q    <= '0;
      rsp_valid     <= 1'b0;
      rsp_op        <= '0;
      rsp_hit       <= 1'b0;
      rsp_err       <= 1'b0;
      rsp_state     <= ST_INVALID;
      rsp_tier      <= '0;
      rsp_addr      <= '0;
      rsp_size      <= '0;
      rsp_refcnt    <= '0;
      rsp_version   <= '0;
      rsp_alloc_fail   <= 1'b0;
      rsp_victim_valid <= 1'b0;
      rsp_victim_fp    <= '0;
      rsp_victim_tier  <= '0;
      rsp_victim_addr  <= '0;
      rsp_victim_size  <= '0;
      for (int set = 0; set < SETS; set++)
        plru_q[set] <= '0;
    end else begin
      if (init_active_q) begin
        if (init_addr_q == SET_W'(SETS-1)) begin
          init_active_q <= 1'b0;
          init_addr_q   <= '0;
        end else begin
          init_addr_q <= init_addr_q + SET_W'(1);
        end
      end

      req_valid_q <= accept;
      if (accept) begin
        req_op_q   <= cmd_op;
        req_fp_q   <= cmd_fp;
        req_tier_q <= cmd_tier;
        req_addr_q <= cmd_addr;
        req_size_q <= cmd_size;
        req_set_q  <= cmd_fp[SET_W-1:0];
      end

      // This edge writes wb_* to the way memory (macro_wr_* above) and loads the
      // writeback computed in this cycle.  fw2_* keeps the committed write for
      // the request whose read was issued on this same edge.
      wb_valid_q <= op_wr_en;
      if (op_wr_en) begin
        wb_way_q  <= op_wr_way;
        wb_set_q  <= op_wr_set;
        wb_data_q <= op_wr_data;
      end
      fw2_valid_q <= wb_valid_q;
      if (wb_valid_q) begin
        fw2_way_q  <= wb_way_q;
        fw2_set_q  <= wb_set_q;
        fw2_data_q <= wb_data_q;
      end

      if (plru_wr_en)
        plru_q[plru_wr_set] <= plru_wr_data;

      rsp_valid <= req_valid_q;
      if (req_valid_q) begin
        rsp_op           <= rsp_op_d;
        rsp_hit          <= rsp_hit_d;
        rsp_err          <= rsp_err_d;
        rsp_state        <= rsp_state_d;
        rsp_tier         <= rsp_tier_d;
        rsp_addr         <= rsp_addr_d;
        rsp_size         <= rsp_size_d;
        rsp_refcnt       <= rsp_refcnt_d;
        rsp_version      <= rsp_version_d;
        rsp_alloc_fail   <= rsp_alloc_fail_d;
        rsp_victim_valid <= rsp_victim_valid_d;
        rsp_victim_fp    <= rsp_victim_fp_d;
        rsp_victim_tier  <= rsp_victim_tier_d;
        rsp_victim_addr  <= rsp_victim_addr_d;
        rsp_victim_size  <= rsp_victim_size_d;
      end
    end
  end

endmodule
