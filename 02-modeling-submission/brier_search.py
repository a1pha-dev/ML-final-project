import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

SEED = 42


def brier(y, p):
    return float(np.mean((y - p) ** 2))


def mix_weight(y, full, coarse):
    delta = full - coarse
    norm = np.dot(delta, delta)

    if norm == 0:
        return 0.5
    return float(np.clip(np.dot(y - coarse, delta) / norm, 0, 1))


def calibrated(p, coefficients):
    intercept, slope = coefficients
    return expit(intercept + slope * logit(np.clip(p, 1e-7, 1 - 1e-7)))


def paired_interval(dates, y, p, ref):
    diff = (p - y) ** 2 - (ref - y) ** 2
    days = (
        pd.DataFrame({"date": dates, "difference": diff})
        .groupby("date")
        .difference.agg(["sum", "count"])
    )

    ix = np.random.default_rng(SEED).integers(len(days), size=(2000, len(days)))
    draws = days["sum"].to_numpy()[ix].sum(axis=1) / days["count"].to_numpy()[ix].sum(axis=1)

    return np.quantile(draws, [0.025, 0.975]).tolist()


def score_table(predictions, actual):
    return {
        name: {
            "Brier": brier(actual, p),
            "AP": float(average_precision_score(actual, p)),
            "mean_probability": float(np.mean(p)),
        }
        for name, p in predictions.items()
    }
