Clock 2.25 ns (444.4 MHz).  Idle: 3.834 mW = 8.63 pJ/cycle (range 3.627-4.041 mW: idle 3.627, idle_busy 4.041), leakage 0.242 mW.

| Scenario | Requests | SRAM writes | Energy/request (pJ) | SRAM | Logic | Flop clock | Power at 1 request/cycle (mW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| lookup_hit | 4096 | 0 | 91.4 | 83.2 | 7.9 | 0.2 | 44.4 |
| lookup_miss | 4096 | 0 | 87.3 | 83.2 | 4.6 | -0.5 | 42.6 |
| insert_free | 1024 | 1024 | 116.5 | 109.0 | 7.8 | -0.2 | 55.6 |
| fill_start_free | 1024 | 1024 | 116.7 | 109.0 | 7.8 | -0.2 | 55.7 |
| fill_commit | 1024 | 1024 | 124.8 | 111.5 | 13.8 | -0.4 | 59.3 |
| insert_victim | 4096 | 4096 | 123.6 | 111.6 | 11.7 | 0.4 | 58.8 |
| insert_fail | 4096 | 0 | 87.3 | 83.2 | 4.7 | -0.5 | 42.6 |
| promote | 4096 | 4096 | 125.6 | 111.4 | 13.8 | 0.3 | 59.7 |
| demote | 4096 | 4096 | 124.2 | 111.4 | 13.2 | -0.4 | 59.1 |
| evict | 2048 | 2048 | 124.4 | 111.5 | 13.3 | -0.4 | 59.1 |
| ref_inc | 4096 | 4096 | 124.7 | 111.6 | 13.4 | -0.4 | 59.3 |
| ref_dec | 4096 | 4096 | 124.5 | 111.6 | 13.4 | -0.4 | 59.2 |
| ver_bump | 4096 | 4096 | 124.5 | 111.6 | 13.2 | -0.4 | 59.2 |
| err | 4096 | 0 | 87.3 | 83.2 | 4.6 | -0.5 | 42.6 |

| Follow-up on the same object | Energy (pJ) |
|---|---:|
| REF_INC_after_LOOKUP | 109.4 |
| REF_DEC_after_REF_INC | 82.8 |
| LOOKUP_HIT_after_LOOKUP | 73.8 |

| Check | Requests | Cycles | Measured (nJ) | Predicted (nJ) | Error | Average power (mW) |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 4096 | 8052 | 532.6 | 522.4 | -1.92% | 29.400 |
| sparse | 1024 | 62244 | 649.1 | 649.1 | -0.00% | 4.635 |
| chain | 4095 | 4099 | 423.3 | 500.2 | +18.16% | 45.900 |
| chain, follow-up energies | | | | 422.4 | -0.22% | |
