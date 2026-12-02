`timescale 1ns/1ps

// One 256-row OPT way: a two-port memory with one synchronous read port and
// one write port, and a read latency of one cycle.
//
// This is the behavioral model used for RTL simulation. In the synthesized
// design each way is a foundry SRAM macro with the same ports and timing. That
// macro and its views are under NDA and are not part of this repository.
//
// A read and a write to the same row on one edge return X, as the SRAM does.
// The parent never relies on that read: it suppresses it and forwards the
// written value instead.
module opt_placement_table_rf2_way (
  input  logic         clk,
  input  logic         rd_en,
  input  logic [7:0]   rd_addr,
  output logic [260:0] rd_data,
  input  logic         wr_en,
  input  logic [7:0]   wr_addr,
  input  logic [260:0] wr_data
);

  logic [260:0] mem [0:255];
  logic [260:0] rd_data_q;

  always_ff @(posedge clk) begin
    if (rd_en) begin
      if (wr_en && (rd_addr == wr_addr))
        rd_data_q <= 'x;
      else
        rd_data_q <= mem[rd_addr];
    end
    if (wr_en)
      mem[wr_addr] <= wr_data;
  end

  assign rd_data = rd_data_q;

endmodule
