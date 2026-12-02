"""OPT: the hardware Object Placement Table for TwinHash.

Fixed configuration: 2,048 entries, 8-way set-associative (256 sets),
tree-PLRU replacement, three residency states (INVALID/FILLING/RESIDENT).
See opt.model for the reference (golden) models and opt.power for the
activity-based power characterization flow. The RTL itself (opt.rtl),
testbenches (opt.tb) and synthesis scripts (opt.synth) ship empty here:
the checked-in netlist predates the final SRAM-macro-to-behavioral-model
change and will be replaced when the user delivers the final RTL.
"""
