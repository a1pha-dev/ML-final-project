import json
import sqlite3
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
MODELING = HERE.parent
sys.path.insert(0, str(MODELING))

from brier_search import brier, paired_interval
from report_features import KEY, MAN, TYPES, norm, read_period
from report_study import CAL, DBNAME, MAP, NPZNAME, SCENE_MODEL, SHAPS, TYPES_MODEL

BLUE, GRAY = "#275f88", "#424d55"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42})


class Comparison(NamedTuple):
    n: int
    rate: float
    reference_mean: float
    candidate_mean: float
    reference_brier: float
    candidate_brier: float
    difference: float
    low: float
    high: float


def chart(labels, height):
    fig, ax = plt.subplots(figsize=(8, height), layout="constrained")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.55, -0.55)

    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#89949a")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color="#dce1e4", linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def interval_chart(rows, filename, xlabel):
    fig, ax = chart(list(rows), 2.4)
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    for pos, (difference, low, high) in enumerate(rows.values()):
        ax.errorbar(
            difference,
            pos,
            xerr=[[difference - low], [high - difference]],
            fmt="o",
            color=BLUE,
            ms=6,
            lw=2,
            capsize=4,
        )

    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4f}".replace(".", ",")))
    ax.set_xlabel(xlabel)

    fig.savefig(HERE / "figures" / filename)
    plt.close(fig)


def diagnostics():
    with sqlite3.connect(f"file:{MODELING / DBNAME}?mode=ro", uri=True) as db:
        (raw,) = db.execute(
            "SELECT value_json FROM study_user_attributes WHERE key='results'"
        ).fetchone()
    result = json.loads(raw)

    with np.load(MODELING / "data" / NPZNAME) as z:
        idx = pd.Index(z[KEY])
        days, y = z["date"], z["y"]
        pred = {name: z[key].astype(float) for name, key in result["keys"].items()}

    fields = [
        KEY,
        "collision_year",
        "vehicle_type",
        MAN,
        MAN + "_historic",
        "first_point_of_impact",
    ]
    v = read_period(MODELING.parent / "data", "vehicle", fields, 2024)
    v = v.loc[v.collision_year.eq(2024)]

    flags = pd.DataFrame(
        {
            "bike": v.vehicle_type.isin(TYPES["bicycle"]),
            "moto": v.vehicle_type.isin(TYPES["motorbike"]),
            "man": norm(v[MAN], MAN).notna()
            | norm(v[MAN + "_historic"], MAN + "_historic").notna(),
            "impact": norm(v.first_point_of_impact, "first_point_of_impact").notna(),
        }
    )
    g = flags.groupby(v[KEY]).any()
    g = g.loc[idx]

    vehicles = {
        "Мотоцикл, без велосипеда": g.moto & ~g.bike,
        "Велосипед, без мотоцикла": g.bike & ~g.moto,
        "Оба типа": g.bike & g.moto,
        "Ни одного из двух": ~g.bike & ~g.moto,
    }
    coverage = {
        "Оба поля": g.man & g.impact,
        "Только манёвр": g.man & ~g.impact,
        "Только место удара": ~g.man & g.impact,
        "Оба неизвестны": ~g.man & ~g.impact,
    }

    def comparison(mask, candidate, reference):
        observed = y[mask]
        candidate_p = pred[candidate][mask]
        reference_p = pred[reference][mask]

        candidate_brier = brier(observed, candidate_p)
        reference_brier = brier(observed, reference_p)
        low, high = paired_interval(days[mask], observed, candidate_p, reference_p)
        return Comparison(
            int(mask.sum()),
            float(observed.mean()),
            float(reference_p.mean()),
            float(candidate_p.mean()),
            reference_brier,
            candidate_brier,
            candidate_brier - reference_brier,
            low,
            high,
        )

    for label, mask in vehicles.items():
        print("Тип транспорта", label, comparison(mask, TYPES_MODEL, MAP))

    intervals = {}

    for label, mask in coverage.items():
        row = comparison(mask, CAL, SCENE_MODEL)
        print("Заполненность", label, row)
        intervals[label] = (row.difference, row.low, row.high)
    interval_chart(
        intervals,
        "first-report-missing.pdf",
        "Разность Brier (выбранная модель минус модель с типами и условиями)",
    )

    raw, shap, both = SHAPS
    all_rows = np.ones(len(y), dtype=bool)
    intervals = {}

    for candidate, reference, label in [
        (shap, raw, "SHAP минус исходные"),
        (both, raw, "Оба набора минус исходные"),
        (both, shap, "Оба набора минус SHAP"),
    ]:
        row = comparison(all_rows, candidate, reference)
        print("SHAP", label, row)
        intervals[label] = (row.difference, row.low, row.high)
    interval_chart(intervals, "first-report-shap.pdf", "Разность Brier на одних и тех же ДТП")

    print(
        "Строки ТС / без манёвра / без места удара / без обоих",
        len(v),
        (~flags.man).sum(),
        (~flags.impact).sum(),
        (~flags.impact & ~flags.man).sum(),
    )


if __name__ == "__main__":
    diagnostics()
