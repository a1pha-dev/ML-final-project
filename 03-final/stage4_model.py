"""Reproduce the 2024 validation and evaluate the frozen model recipe on 2025."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import stage4_data as data

DB = data.NOTEBOOK.parent / "collision_severity_optuna.db"
SEED = 42
LOGIT = "Логит L2, все"


@dataclass
class ValidationBundle:
    catboost: object
    calibration: tuple
    logistic: object
    X_train: pd.DataFrame  # Training reference sample for interpretation.
    X_val: pd.DataFrame
    y_val: np.ndarray
    predictions: pd.DataFrame
    groups: dict


def stage3_result():
    with sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT value_json FROM study_user_attributes JOIN studies USING(study_id) "
            "WHERE study_name=? AND key=?", ("reported_fields_catboost", "results"),
        ).fetchone()
    if row is None:
        raise ValueError(f"В {DB.name} отсутствует выбор модели этапа 3")
    result = json.loads(row[0])
    if result["frozen"]["winner"] != "Калибровка CatBoost":
        raise ValueError("Сохранённое решение этапа 3 изменилось: проверьте финальную конфигурацию.")
    return result


def _combined_name(feature, category):
    return f"{feature}::={category}"


def _logistic(x):
    cats = list(x.select_dtypes(include="category"))
    numeric = [column for column in x if column not in cats]
    encode = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=48,
                                  feature_name_combiner=_combined_name), cats),
        ], sparse_threshold=1, verbose_feature_names_out=False,
    )
    return make_pipeline(encode, LogisticRegression(solver="liblinear", C=0.3, max_iter=150, random_state=SEED))


def _sample(rows, limit):
    return np.sort(np.random.default_rng(SEED).choice(rows, min(len(rows), limit), replace=False))


def _fit(year, folder, destination, input_hashes):
    from catboost import CatBoostClassifier

    result = stage3_result()
    frozen = result["frozen"]
    winner = frozen["winner"]
    settings = frozen["settings"]
    features = frozen["info"][winner]["features"]
    print(f"Готовим признаки за {data.FIRST_YEAR}–{year}.", flush=True)
    x, metadata, groups = data.build_matrices(folder, year)
    if set(x) != set(features):
        added = sorted(set(x) - set(features))
        missing = sorted(set(features) - set(x))
        raise ValueError(f"Состав признаков отличается от этапа 3. Добавлены {added}, отсутствуют {missing}")
    x = x.loc[:, features]
    train = np.flatnonzero(metadata.date.dt.year < year)
    evaluate = np.flatnonzero(metadata.date.dt.year == year)
    y = metadata.y.to_numpy()
    print(f"Обучаем по {len(train):,} ДТП, проверяем на {len(evaluate):,} за {year} год.", flush=True)
    model = CatBoostClassifier(
        **settings["params"], task_type="CPU", thread_count=6, verbose=False, random_seed=SEED,
        allow_writing_files=False, loss_function="Logloss", one_hot_max_size=255, max_ctr_complexity=1,
    )
    model.fit(x.iloc[train], y[train], cat_features=list(x.select_dtypes(include="category")))
    logistic = _logistic(x)
    rows = _sample(train, 100000)
    logistic.fit(x.iloc[rows], y[rows])
    xv = x.iloc[evaluate]
    preds = metadata.iloc[evaluate].copy()
    a, b = settings["calibration"]
    raw = model.predict_proba(xv)[:, 1]
    preds["p_catboost"] = expit(a + b * logit(np.clip(raw, 1e-7, 1 - 1e-7)))
    preds["p_logit"] = logistic.predict_proba(xv)[:, 1]

    report = {
        "train_years": [data.FIRST_YEAR, year - 1], "evaluation_year": year,
        "train_n": len(train), "logistic_train_n": len(rows), "evaluation_n": len(evaluate),
        "positive_n": int(preds.y.sum()), "features": len(features),
        "catboost_parameters": settings["params"], "calibration": [a, b],
        "input_sha256": input_hashes,
        "metrics": {},
    }
    if year == 2024:
        report["stage3_validation"] = {"evaluation_n": result["n"], "positive_n": result["positive"]}
    for col, stage3_name in [("p_catboost", winner), ("p_logit", LOGIT)]:
        metric = {
            "Brier": float(np.mean((preds[col] - preds.y) ** 2)),
            "AP": float(average_precision_score(preds.y, preds[col])),
            "mean_probability": float(preds[col].mean()),
        }
        if year == 2024:
            metric["stage3_Brier"] = result["validation"][stage3_name]["Brier"]
            metric["Brier_difference"] = metric["Brier"] - metric["stage3_Brier"]
        report["metrics"][col] = metric
    model.save_model(str(destination / "catboost.cbm"))
    joblib.dump(logistic, destination / "logistic.joblib", compress=3)
    preds.to_csv(destination / "predictions.csv.gz", compression="gzip")
    if year == 2024:
        joblib.dump((x.iloc[_sample(train, 12000)], xv, groups),
                    destination / "interpretation-frames.joblib", compress=3)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2), flush=True)


@lru_cache(maxsize=32)
def _file_sha256(path, size, mtime_ns):
    # Size and modification time invalidate the in-process hash cache after a file changes.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(path):
    stat = path.stat()
    return _file_sha256(path.resolve(), stat.st_size, stat.st_mtime_ns)


def _cache_path(year, folder, cache_dir, input_hashes):
    paths = [Path(__file__), Path(data.__file__), data.NOTEBOOK, DB]
    packages = ["catboost", "numpy", "pandas", "scipy", "scikit-learn"]
    identity = {
        "sources": {path.name: _hash(path) for path in paths},
        "data": input_hashes,
        "packages": {name: version(name) for name in packages},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    base = Path(cache_dir) if cache_dir is not None else folder / "stage4-cache"
    return base / f"{year}-{digest}"


def prepare_year(year, data_dir=None, cache_dir=None):
    """Fit once per data/recipe/environment version and atomically publish a complete cache."""
    if year not in (2024, 2025):
        raise ValueError("Выберите 2024 (валидация) или 2025 (финальный тест).")
    folder = data.ensure_data(data_dir)
    inputs = {name: _hash(folder / name) for name in [*data.RECENT.values(), data.HISTORY_FILE]}
    target = _cache_path(year, folder, cache_dir, inputs)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            out = Path(tmp) / "complete"
            out.mkdir()
            _fit(year, folder, out, inputs)
            try:
                out.rename(target)
            except OSError:
                # A concurrent run may have published the same complete cache.
                if not target.is_dir():
                    raise
    return target


def _load_predictions(folder):
    return pd.read_csv(folder / "predictions.csv.gz", dtype={"collision_index": "string"},
                       index_col="collision_index", parse_dates=["date"])


def predictions_by_year(year, data_dir=None, cache_dir=None):
    return _load_predictions(prepare_year(year, data_dir, cache_dir))


def validation_bundle(data_dir=None, cache_dir=None):
    from catboost import CatBoostClassifier

    folder = prepare_year(2024, data_dir, cache_dir)
    xtr, xv, groups = joblib.load(folder / "interpretation-frames.joblib")
    preds = _load_predictions(folder)
    if not xv.index.equals(preds.index):
        raise ValueError("Не совпадают ключи признаков и прогнозов валидации.")
    model = CatBoostClassifier().load_model(str(folder / "catboost.cbm"))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    return ValidationBundle(model, tuple(metrics["calibration"]), joblib.load(folder / "logistic.joblib"),
                            xtr, xv, preds.y.to_numpy(), preds, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true", help="Only prepare official STATS19 data")
    action.add_argument("--year", type=int, choices=[2024, 2025])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.download:
        print(data.ensure_data(args.data_dir))
    else:
        folder = prepare_year(args.year, args.data_dir, args.cache_dir)
        print(f"Готово: {folder}")


if __name__ == "__main__":
    # Use the importable module name in persisted scikit-learn pipelines.
    from stage4_model import main as run_cli
    run_cli()
