import math

import numpy as np
import torch


# 1. Calculate effective SINR using EESM

def effective_sinr_db(sinr_linear, beta=1.0):

    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Beta must be positive")

    if not torch.isfinite(sinr_linear).all():
        raise ValueError("Invalid SINR values")

    if (sinr_linear < 0).any():
        raise ValueError("SINR cannot be negative")

    num_symbols = sinr_linear.shape[-1]

    if num_symbols == 0:
        raise ValueError("Empty SINR tensor")

    effective = -beta * (
        torch.logsumexp(
            -sinr_linear / beta, dim=-1
        )
        - math.log(num_symbols)
    )

    effective = effective.clamp_min(1e-12)

    return 10 * torch.log10(effective)


# 2. Enforce decreasing BLER using weighted PAVA

def decreasing_fit(values, weights):

    blocks = []

    for i, (value, weight) in enumerate(
        zip(values, weights)
    ):

        blocks.append([
            i, i, value * weight, weight
        ])

        while len(blocks) >= 2:

            left = blocks[-2]
            right = blocks[-1]

            if left[2] / left[3] >= right[2] / right[3]:
                break

            blocks[-2:] = [[
                left[0],
                right[1],
                left[2] + right[2],
                left[3] + right[3],
            ]]

    fitted = np.empty(len(values))

    for start, end, total, weight in blocks:
        fitted[start:end + 1] = total / weight

    return fitted


# 3. Learn a BLER lookup table

def fit_bler_table(sinr_db, failures, bin_width=2.0):

    x = np.asarray(sinr_db, dtype=float).ravel()
    y = np.asarray(failures, dtype=float).ravel()

    if len(x) != len(y) or len(x) == 0:
        raise ValueError("Invalid calibration data")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite SINR")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid failure labels")

    if not math.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("Invalid bin width")

    indices = np.floor(x / bin_width)

    centers = []
    counts = []
    errors = []

    for index in np.unique(indices):

        mask = indices == index

        centers.append(float(x[mask].mean()))
        counts.append(int(mask.sum()))
        errors.append(int(y[mask].sum()))

    if len(centers) < 2:
        raise ValueError("Insufficient SINR coverage")

    counts = np.asarray(counts)
    errors = np.asarray(errors)

    raw_bler = errors / counts

    # Mild smoothing avoids absolute 0/1 predictions
    smoothed = (errors + 0.5) / (counts + 1)

    calibrated = decreasing_fit(
        smoothed, counts + 1
    )

    return {
        "sinr_db": centers,
        "counts": counts.tolist(),
        "errors": errors.tolist(),
        "raw_bler": raw_bler.tolist(),
        "bler": calibrated.tolist(),
        "bin_width_db": bin_width,
    }


# 4. Predict BLER for new effective SINRs

def predict_bler(sinr_db, table):

    x = np.asarray(sinr_db, dtype=float)

    if not np.isfinite(x).all():
        raise ValueError("Invalid prediction input")

    xp = np.asarray(table["sinr_db"])
    fp = np.asarray(table["bler"])

    outside = (x < xp[0]) | (x > xp[-1])

    probabilities = np.interp(x, xp, fp)

    return probabilities, outside