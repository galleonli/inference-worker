# Verdicts

Measured:

| criterion | result | found |
|---|---|---|
| Q1 | **pass** | (max - min) / min of the four strategies without bypass: seed 21 1.7%, seed 24 0.2%, seed 52 0.0% |
| Q2 | **pass** | bypassed SLO rate, least_pending at 50 ms minus round_robin: seed 21 +33.0 pp, seed 24 +15.1 pp, seed 52 +12.4 pp |
| Q3 | **pass** | goodput, least_pending at 50 ms minus round_robin: seed 21 +1.89 req/s, seed 24 +1.27 req/s, seed 52 +1.92 req/s |
| Q4 | **pass** | bypassed SLO rate, least_pending at 50 ms minus local_count: seed 21 +29.0 pp, seed 24 +9.6 pp, seed 52 +0.0 pp |
| Q5 | **pass** | mean |goodput error| 1.5% over 30 runs (limit 5%); largest +4.7% (seed21-predicted_wait-seq-poll50-bypass0), limit 10% |

Judged on the predictions alone:

| criterion | result | found |
|---|---|---|
| Q1 | **pass** | (max - min) / min of the four strategies without bypass: seed 21 0.5%, seed 24 0.4%, seed 52 0.0% |
| Q2 | **pass** | bypassed SLO rate, least_pending at 50 ms minus round_robin: seed 21 +33.1 pp, seed 24 +17.4 pp, seed 52 +13.0 pp |
| Q3 | **pass** | goodput, least_pending at 50 ms minus round_robin: seed 21 +1.66 req/s, seed 24 +1.80 req/s, seed 52 +2.23 req/s |
| Q4 | **pass** | bypassed SLO rate, least_pending at 50 ms minus local_count: seed 21 +25.2 pp, seed 24 +7.8 pp, seed 52 +0.0 pp |

Runs with p50 or p99 send lateness over 5 ms:

- none
