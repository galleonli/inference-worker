# Round 4: engine simulator, directly measured steps, same-machine validation

Qwen2.5-7B-Instruct on one RTX 4090, vLLM 0.34.0. Results are added below
once the runs are done; this file first records the criteria and the rules for
judging them, written before any measurement of this round.

## Pre-registered criteria

Copied unchanged. The EngineCost form and parameters are not changed after the
validation runs are seen; any improvement would be a separate version marked
"事后" (post hoc), with both versions kept.

- S1：五参数模型在测量格点上的平均绝对残差不超过 8%，没有格点超过 20%。
- S2：30 个验证点上，预测的 SLO goodput 与实测的平均绝对误差不超过 5%，单点不超过 15%。
- S3：每个点上，预测的"成功请求中 TPOT 超标比例"与实测相差不超过 15 个百分点。
- S4：按预算分组，预测的 p99 TPOT 与实测相差不超过 15%。

## Judging rules

Fixed in `scripts/analyze4.py` before the runs:

- S1: residual = (fitted - measured) / measured step, over every measured grid
  point of `bench/step_cost.py`.
- S2: per run, error = (predicted - measured) / measured SLO goodput; mean of
  |error| over the 30 runs, and the largest.
- S3: per run, |predicted - measured| share, in percentage points, of
  successes with a TPOT that are over the 50 ms TPOT SLO.
- S4: runs grouped by token budget: a0 (2048), g-B-half (B*/2), g-B and j
  (B*), g-B-double (2B*). Per group, the mean over its runs of
  |predicted - measured| / measured p99 TPOT.

The predictions (`predictions/predictions.csv`) are committed before the
first validation run starts; that commit's time is the evidence.
