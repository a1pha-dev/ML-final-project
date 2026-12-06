from hashlib import blake2b
from functools import partial
from time import monotonic
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from brier_search import SEED, brier
from report_features import SCENE, XY

CONTROL = dict(
    iterations=400, depth=5, learning_rate=0.08, l2_leaf_reg=3.0, bagging_temperature=1.0
)
METHODS = ["Все", "Без дубликатов", "Корреляция", "MI", "L1", "Шумовые признаки"]
FOLDS = [
    ("2022-07-01", "2023-01-01"),
    ("2023-01-01", "2023-07-01"),
    ("2023-07-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
]


def indices(dates, fold):
    start, end = FOLDS[fold]
    return np.flatnonzero(dates < start), np.flatnonzero((dates >= start) & (dates < end))


def sampled(rows, limit, seed=SEED):
    return np.sort(
        np.random.default_rng(seed).choice(rows, min(len(rows), limit), replace=False)
    )


def categorical(frame):
    return [c for c in frame if isinstance(frame[c].dtype, pd.CategoricalDtype)]


def fit_cb(x, y, params, device):
    opts = {"devices": "0"} if device == "GPU" else {}
    cb = CatBoostClassifier(
        **opts,
        **params,
        task_type=device,
        thread_count=6,
        verbose=False,
        random_seed=SEED,
        allow_writing_files=False,
        loss_function="Logloss",
        one_hot_max_size=255,
        max_ctr_complexity=1,
    )
    return cb.fit(x, y, cat_features=categorical(x))


def predict_cb(d, tr, va, cols, params, device):
    cb = fit_cb(d.x[cols].iloc[tr], d.y[tr], params, device)
    return cb.predict_proba(d.x[cols].iloc[va])[:, 1]


def encoding(frame):
    cats = categorical(frame)
    numerics = [c for c in frame if c not in cats]

    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    enc = OneHotEncoder(
        handle_unknown="ignore",
        max_categories=48,
        feature_name_combiner=lambda c, v: f"{c}::={v}",
    )
    return ColumnTransformer(
        [("num", numeric, numerics), ("cat", enc, cats)],
        sparse_threshold=1,
        verbose_feature_names_out=False,
    )


def duplicate_filter(train):
    by_digest = {}
    keep = []

    for c in train:
        a = train[c]
        if a.nunique(dropna=False) <= 1:
            continue

        key = blake2b(
            pd.util.hash_pandas_object(a, index=False).to_numpy().tobytes(), digest_size=12
        ).digest()
        if key in by_digest and a.equals(train[by_digest[key]]):
            continue
        by_digest[key] = c
        keep.append(c)

    return keep


def selectors(d, tr, device):
    started = monotonic()
    train = d.x.iloc[tr]
    keep = duplicate_filter(train)
    rows = sampled(tr, 32000)
    x = d.x[keep].iloc[rows]
    y = d.y[rows]

    numeric = x.select_dtypes(include=np.number)
    corr = numeric.corr(method="spearman", min_periods=100).abs()
    rejects = set()

    for i, c in enumerate(corr):
        if c not in rejects:
            rejects.update(corr.index[i + 1 :][corr[c].iloc[i + 1 :] >= 0.985])

    binned = {}
    for c in keep:
        s = x[c]
        if c in numeric and s.nunique() > 16:
            codes = pd.qcut(s, 12, labels=False, duplicates="drop")
            binned[c] = codes.fillna(-1).astype(int)
        else:
            codes = s.astype("string").fillna("?")
            freq = codes.value_counts()
            binned[c] = pd.factorize(
                codes.where(codes.isin(freq[freq >= 20].index[:150]), "редкие")
            )[0]
    mi = SelectKBest(
        partial(mutual_info_classif, discrete_features=True, random_state=SEED),
        k=max(1, len(keep) // 2),
    )
    mi.fit(pd.DataFrame(binned), y)

    enc = encoding(x)
    design = enc.fit_transform(x)
    logit = LogisticRegression(
        solver="liblinear", l1_ratio=1.0, C=0.045, max_iter=150, random_state=SEED
    ).fit(design, y)
    active = enc.get_feature_names_out()[np.abs(logit.coef_[0]) > 1e-8]
    l1 = {name.split("::=", 1)[0] for name in active}

    rng = np.random.default_rng(SEED)
    noise = [f"noise_{k}" for k in range(5)]
    augmented = x.assign(**{c: rng.normal(size=len(x)) for c in noise})
    cb = fit_cb(augmented, y, dict(CONTROL, iterations=220), device)
    importance = pd.Series(cb.feature_importances_, index=augmented.columns)
    threshold = importance[noise].max()

    sets = {
        "Все": d.all,
        "Без дубликатов": keep,
        "Корреляция": [c for c in keep if c not in rejects],
        "MI": list(x.columns[mi.get_support()]),
        "L1": [c for c in keep if c in l1],
        "Шумовые признаки": [c for c in keep if importance[c] > threshold],
    }

    return sets, {
        "n_fit": len(tr),
        "n_sample": len(rows),
        "noise_max": float(threshold),
        "seconds": monotonic() - started,
    }


def source_units(d):
    geo = {"collision." + c for c in [*XY, "longitude", "latitude"]}
    units = {s: [s] for s in d.sources if s not in geo}
    units["collision.coordinates"] = sorted(geo)
    return units


def raw_blocks(units):
    blocks = {}
    for name, fields in units.items():
        c = name.split(".", 1)[1]
        if name.startswith("vehicle."):
            if c in ("vehicle_type", "towing_and_articulation", "escooter_flag"):
                group = "Виды и буксировка ТС"
            elif c in ("generic_make_model", "vehicle_left_hand_drive"):
                group = "Марка и руль"
            else:
                group = "Обстоятельства движения"
        elif c in ["date", "time"]:
            group = "Дата и время"
        elif c == "coordinates":
            group = "Координаты"
        elif c in SCENE + [
            "special_conditions_at_site",
            "carriageway_hazards",
            "carriageway_hazards_historic",
        ]:
            group = "Условия на месте"
        elif "junction" in c or "crossing" in c or "second_road" in c:
            group = "Перекрёстки и переходы"
        elif "authority" in c or c in ("lsoa_of_accident_location", "police_force"):
            group = "Территория"
        else:
            group = "Дорога"
        blocks.setdefault(group, []).extend(fields)
    return blocks


def permutations(d, fold, tr, va, device):
    cb = fit_cb(d.x.iloc[tr], d.y[tr], CONTROL, device)
    rows = sampled(va, 1500, SEED + fold)
    base = brier(d.y[rows], cb.predict_proba(d.x.iloc[rows])[:, 1])

    make = d.permuter(rows)
    units = source_units(d)
    output = {}
    for name, fields in {**units, **raw_blocks(units)}.items():
        changes = []
        for repeat in range(3):
            rng = np.random.default_rng(SEED + fold * 100 + repeat)
            changed = make(fields, rng)
            changes.append(brier(d.y[rows], cb.predict_proba(changed)[:, 1]) - base)
        output[name] = changes

    return output
