# Verdicts

| criterion | result | measured |
|---|---|---|
| R1 | **pass** | seed 21 1.2x 0.9%, seed 21 1.5x 2.3%, seed 24 1.2x 0.4%, seed 24 1.5x 0.3%, seed 52 1.2x 0.0%, seed 52 1.5x 0.2% |
| R2 | **pass** | drop with none: 1 s: seed 21 24.5%, seed 24 20.4%, seed 52 17.9%; 5 s: seed 21 53.0%, seed 24 48.4%, seed 52 44.6% |
| R3 | **pass** | 1 s seed 21 0.5%, 1 s seed 24 0.2%, 1 s seed 52 0.0%, 5 s seed 21 0.1%, 5 s seed 24 1.0%, 5 s seed 52 0.0% |
| R4 | **pass** | 1 s seed 21 0.7%, 1 s seed 24 0.1%, 1 s seed 52 0.0%, 5 s seed 21 0.2%, 5 s seed 24 0.2%, 5 s seed 52 0.0% |
| R5 | **fail** | mean \|error\| 3.4% over 54 runs, largest +14.8% (seed21-x1.2-predicted_wait-none-poll5000) |

Runs with p99 send lateness over 5 ms: none.
