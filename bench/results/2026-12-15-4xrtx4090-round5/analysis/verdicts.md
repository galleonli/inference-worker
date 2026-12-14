# Verdicts

| criterion | result | measured |
|---|---|---|
| R1 | **pass** | seed 21 1.2x 0.0%, seed 21 1.5x 0.5%, seed 24 1.2x 0.8%, seed 24 1.5x 0.6%, seed 52 1.2x 1.3%, seed 52 1.5x 0.0% |
| R2 | **pass** | drop with none: 1 s: seed 21 25.9%, seed 24 25.2%, seed 52 -0.2%; 5 s: seed 21 33.9%, seed 24 53.2%, seed 52 31.2% |
| R3 | **pass** | 1 s seed 21 0.0%, 1 s seed 24 0.2%, 1 s seed 52 1.3%, 5 s seed 21 0.0%, 5 s seed 24 0.2%, 5 s seed 52 1.3% |
| R4 | **pass** | 1 s seed 21 0.0%, 1 s seed 24 0.1%, 1 s seed 52 0.0%, 5 s seed 21 0.0%, 5 s seed 24 0.2%, 5 s seed 52 0.0% |
| R5 | **fail** | mean \|error\| 2.2% over 54 runs, largest +35.1% (seed24-x1.2-predicted_wait-none-poll5000) |

Runs with p99 send lateness over 5 ms: seed21-x1.2-predicted_wait-seq-poll50 (5.0 ms), seed21-x1.5-p2c-seq-poll50 (5.9 ms), seed21-x1.5-least_pending-seq-poll50 (8.1 ms), seed24-x1.2-round_robin-seq-poll50 (5.0 ms), seed24-x1.2-predicted_wait-seq-poll50 (7.4 ms), seed24-x1.5-least_pending-seq-poll50 (37.2 ms), seed24-x1.5-predicted_wait-seq-poll50 (8.3 ms), seed52-x1.2-predicted_wait-seq-poll50 (42.0 ms), seed52-x1.5-round_robin-seq-poll50 (17.0 ms), seed21-x1.2-predicted_wait-none-poll1000 (79.8 ms), seed21-x1.2-predicted_wait-seq-poll5000 (6.5 ms), seed24-x1.2-predicted_wait-seq-poll1000 (19.5 ms), seed21-x1.5-predicted_wait-seq-poll50-r1 (10.1 ms), seed24-x1.5-round_robin-seq-poll50-r1 (7.7 ms).
