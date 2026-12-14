"""Fit the five EngineCost parameters to the steps bench/step_cost.py measured.

Ordinary least squares over the measured points, in nanoseconds:
step_ns = base + a * N + a2 * N**2 + b * L + c * context_tokens, with N the
decoding requests, L the prefilled tokens and context_tokens the decoding
requests' prompt and generated tokens. engine_cost.json holds the five
parameters and, for every point, the measured and fitted step and the
residual (fitted - measured) / measured, with the mean and largest absolute
residual. The model has these five terms and no others.
"""

import argparse
import json
from pathlib import Path
import statistics

from bench.sim.engine_cost import ENGINE_COST_FIELDS


def features(point: dict) -> list[float]:
    """Return the point's value for each parameter of the model, in ENGINE_COST_FIELDS order."""
    count = point["decoding_count"]
    return [1.0, count, count**2, point["prefill_tokens"], point["context_tokens"]]


def least_squares(rows: list[list[float]], targets: list[float]) -> list[float]:
    """Return the coefficients minimising the squared error of rows @ coefficients - targets.

    Solves the normal equations by Gaussian elimination with partial
    pivoting, after scaling each column to a largest magnitude of 1 so that
    the very different column sizes do not swamp each other. Raises
    ValueError if the columns are linearly dependent.
    """
    width = len(rows[0])
    scales = [max(abs(row[j]) for row in rows) or 1.0 for j in range(width)]
    scaled = [[row[j] / scales[j] for j in range(width)] for row in rows]
    # The augmented normal equations: [X^T X | X^T y].
    matrix = [
        [sum(row[i] * row[j] for row in scaled) for j in range(width)]
        + [sum(row[i] * y for row, y in zip(scaled, targets))]
        for i in range(width)
    ]
    for column in range(width):
        pivot = max(range(column, width), key=lambda r: abs(matrix[r][column]))
        if abs(matrix[pivot][column]) < 1e-12:
            raise ValueError("the measured points do not determine every parameter")
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        for row in range(column + 1, width):
            factor = matrix[row][column] / matrix[column][column]
            for j in range(column, width + 1):
                matrix[row][j] -= factor * matrix[column][j]
    solution = [0.0] * width
    for row in reversed(range(width)):
        known = sum(matrix[row][j] * solution[j] for j in range(row + 1, width))
        solution[row] = (matrix[row][width] - known) / matrix[row][row]
    return [value / scale for value, scale in zip(solution, scales)]


def fit(points: list[dict]) -> dict:
    """Return the five parameters and each point's fitted step and residual."""
    coefficients = least_squares([features(p) for p in points], [p["step_ns"] for p in points])
    fitted_points = []
    for point in points:
        fitted = sum(c * x for c, x in zip(coefficients, features(point)))
        fitted_points.append({
            "decoding_count": point["decoding_count"],
            "context_prompt_tokens": point["context_prompt_tokens"],
            "prefill_tokens": point["prefill_tokens"],
            "context_tokens": point["context_tokens"],
            "measured_ns": point["step_ns"],
            "fitted_ns": fitted,
            "residual": (fitted - point["step_ns"]) / point["step_ns"],
        })
    residuals = [abs(point["residual"]) for point in fitted_points]
    return {
        **dict(zip(ENGINE_COST_FIELDS, coefficients)),
        "mean_abs_residual": statistics.fmean(residuals),
        "max_abs_residual": max(residuals),
        "points": fitted_points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-cost", type=Path, required=True, help="from bench/step_cost.py")
    parser.add_argument("--output", type=Path, required=True, help="engine_cost.json")
    args = parser.parse_args()
    points = json.loads(args.step_cost.read_text(encoding="utf-8"))["points"]
    if len(points) < len(ENGINE_COST_FIELDS):
        parser.error("need at least as many points as parameters")
    try:
        result = fit(points)
    except ValueError as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "points"}))
    for point in result["points"]:
        print(f"N={point['decoding_count']} C={point['context_prompt_tokens']} "
              f"L={point['prefill_tokens']}: measured {point['measured_ns'] / 1e6:.2f} ms, "
              f"fitted {point['fitted_ns'] / 1e6:.2f} ms, residual {100 * point['residual']:+.1f}%")


if __name__ == "__main__":
    main()
