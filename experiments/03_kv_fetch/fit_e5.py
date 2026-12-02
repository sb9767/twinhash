#!/usr/bin/env python3
"""Power-law fit for Fig. 11's modeled 70B/405B TTFT-speedup points.

Fig. 11 draws 32B as its largest *measured/anchored* dense point (5.61x) and extrapolates
70B and 405B with a power law anchored on that point:

    speedup(N) = 5.61 * (N / 32) ** 0.34        (N = dense params, in billions)

This is a different, simpler model than the older e5.py pipeline next to this file. That
pipeline's own end-to-end estimate for 70B/405B
is 11.66x / 42.82x, which is NOT what Fig. 11 draws. 0.34 was picked as the exponent that
reproduces the two modeled points the figure actually shows (7.32x at 70B, 13.3x at 405B);
see build_fig11_points.py, which uses modeled_speedup() below to fill those two rows of
fig11_points.csv.
"""
from __future__ import annotations

ANCHOR_PARAMS_B = 32.0
ANCHOR_SPEEDUP = 5.61
EXPONENT = 0.34


def modeled_speedup(params_b: float, anchor_params_b: float = ANCHOR_PARAMS_B,
                     anchor_speedup: float = ANCHOR_SPEEDUP, exponent: float = EXPONENT) -> float:
    return anchor_speedup * (params_b / anchor_params_b) ** exponent


def main() -> None:
    v70 = modeled_speedup(70)
    v405 = modeled_speedup(405)
    print(f"70B:  {v70:.4f} -> rounds to {round(v70, 2)} (drawn: 7.32)")
    print(f"405B: {v405:.4f} -> rounds to {round(v405, 2)} (drawn: 13.3)")
    assert round(v70, 2) == 7.32, v70
    assert round(v405, 2) == 13.3, v405
    print("ok: formula reproduces the drawn 70B/405B values")


if __name__ == "__main__":
    main()
