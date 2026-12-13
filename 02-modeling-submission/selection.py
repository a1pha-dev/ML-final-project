"""Временные разбиения, отбор признаков, настройка и сравнение моделей STATS19."""

import gc
import json
from datetime import datetime, timezone
from functools import partial
from hashlib import blake2b
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from stats19 import (
    BASE, CALENDAR, KEY, MAP_CODES, ROAD, SCENE, TYPES, VEHICLE, XY, load_data, prepare_data,
)

SEED = 42
CONTROL = dict(
    iterations=400, depth=5, learning_rate=0.08, l2_leaf_reg=3.0, bagging_temperature=1.0
)
FOLDS = [
    ("2022-07-01", "2023-01-01"),
    ("2023-01-01", "2023-07-01"),
    ("2023-07-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
]

MASK_STUDY = "masks"
TUNE_STUDY = "catboost"
EXAMPLES = ["motorbike/turn", "speed_if_bicycle", "physical_crossing_map"]
RESULTS_FILE = "optuna_results.json"
NPZNAME = "first-report-2024.npz"
CONST, EDA, LOGIT, TREE, RF = (
    "Константа",
    "Логит EDA",
    "Логит L2, все",
    "Дерево, все",
    "Случайный лес, все",
)
MAP, TYPES_MODEL, SCENE_MODEL = (
    "CatBoost, исходные 35",
    "CatBoost, 35 + типы",
    "CatBoost, типы + условия",
)
FULL, MASK, TUNED, ANOM = (
    "CatBoost, все поля",
    "CatBoost, маска Optuna",
    "CatBoost + тюнинг",
    "CatBoost + аномалии",
)
CAL, MIX = "Калибровка CatBoost", "Смесь с моделью по типам"
SHAPS = ["Ученик, исходные", "Ученик, SHAP", "Ученик, исходные + SHAP"]
REF = "Архив, 35 + типы ТС"
REF_SCENE = "Архив, типы ТС + условия"
FEATURE_NAMES = {
    "Без дубликатов": "CatBoost, без дубликатов",
    "Корреляция": "CatBoost, корреляция",
    "MI": "CatBoost, SelectKBest MI",
    "L1": "CatBoost, отбор L1",
    "Шумовые признаки": "CatBoost, порог по шуму",
}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temp.write_text(text + "\n", encoding="utf-8")
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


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


class Dataset:
    def __init__(self, folder, through=2023):
        if through > 2024:
            raise ValueError("Для подбора модели разрешены только ДТП до конца 2024 года")
        self.q, vehicles, self.y, self.builder = load_data(folder, through)
        self.v = vehicles[[KEY, *VEHICLE]]
        self.x, self.mapped = self.builder.transform(self.q, self.v)

        self.dates = self.q.date
        self.roots = self.builder.roots
        self.group = self.builder.group
        self.all = list(self.x)
        self.cats = [c for c in self.x if isinstance(self.x[c].dtype, pd.CategoricalDtype)]

        self.sources = sorted(set.union(*self.roots.values()))

    def permuter(self, idx):
        q = self.q.iloc[idx]
        v = self.v.loc[self.v[KEY].isin(q.index)]
        mapped = self.mapped.iloc[idx]

        def changed(sources, rng):
            q2, v2 = q.copy(), v.copy()
            override = {}
            a, b = rng.permutation(len(q)), rng.permutation(len(v))
            for s in sources:
                table, field = s.split(".", 1)
                if table == "vehicle":
                    v2[field] = v[field].array[b]
                elif field in MAP_CODES:
                    override[field] = mapped[field].array[a]
                else:
                    q2[field] = q[field].array[a]
            return self.builder.transform(q2, v2, override)[0]

        return changed


# CatBoost, кодирование и отбор признаков

def indices(dates, fold):
    start, end = FOLDS[fold]
    return np.flatnonzero(dates < start), np.flatnonzero((dates >= start) & (dates < end))


def sampled(rows, limit, seed=SEED):
    return np.sort(
        np.random.default_rng(seed).choice(rows, min(len(rows), limit), replace=False)
    )


def categorical(frame):
    return list(frame.select_dtypes(include="category"))


def fit_cb(x, y, params, device="CPU"):
    from catboost import CatBoostClassifier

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


def encoded_name(field, value):
    return f"{field}::={value}"


def encoding(frame):
    cats = categorical(frame)
    numerics = [c for c in frame if c not in cats]

    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    enc = OneHotEncoder(
        handle_unknown="ignore",
        max_categories=48,
        feature_name_combiner=encoded_name,
    )
    return ColumnTransformer(
        [("num", numeric, numerics), ("cat", enc, cats)],
        sparse_threshold=1,
        verbose_feature_names_out=False,
    )


def fit_logit(X, y, train):
    """На всех этапах подвыборка формируется до оценки медиан, масштабов и категорий."""
    rows = sampled(train, 100_000)
    model = LogisticRegression(solver="liblinear", C=.3, max_iter=150, random_state=SEED)
    return make_pipeline(encoding(X), model).fit(X.iloc[rows], y[rows])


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

    return sets


# Группы исходных полей для перестановок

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


# Исследования Optuna и полный прогон

def screen(d, device):
    sets, ablation, methods, impacts = [], {}, {}, []
    for fold in (0, 1):
        tr, va = indices(d.dates, fold)
        variants = selectors(d, tr, device)
        sets.append(variants)
        for name, cols in variants.items():
            score = brier(d.y[va], predict_cb(d, tr, va, cols, CONTROL, device))
            methods.setdefault(name, []).append(score)

        for group in dict.fromkeys(d.group.values()):
            cols = [c for c in d.all if d.group[c] != group]
            score = brier(d.y[va], predict_cb(d, tr, va, cols, CONTROL, device))
            ablation.setdefault(group, []).append(score)

        impacts.append(permutations(d, fold, tr, va, device))
    return dict(sets=sets, ablation=ablation, methods=methods, permutation=impacts)


def subset(d, allowed):
    keep = set(allowed)
    return [c for c in d.all if d.roots[c] <= keep]


def allowed_sources(units, mask):
    return [s for u, raw in units.items() if mask[u] for s in raw]


def mask_from_cols(d, units, cols):
    present = set.union(*(d.roots[c] for c in cols))
    return {u: bool(set(raw) & present) for u, raw in units.items()}


def cv(d, cols, params, device, t=None):
    pred = []
    truth = []
    for f in (0, 1):
        tr, va = indices(d.dates, f)
        p = predict_cb(d, tr, va, cols[f], params, device)
        pred.append(p)
        truth.append(d.y[va])
        if t is not None:
            score = brier(d.y[va], p)
            t.set_user_attr("Brier " + FOLDS[f][0], score)
            t.report(score, step=f)

    if t is not None:
        t.set_user_attr("n_by_fold", [len(x) for x in cols])
    return np.concatenate(pred), np.concatenate(truth)


def study(name):
    import optuna

    return optuna.create_study(
        study_name=name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
    )


def trial_history(study):
    import optuna

    rows = []
    for trial in study.get_trials(states=[optuna.trial.TrialState.COMPLETE]):
        row = dict(
            number=trial.number,
            brier=trial.value,
            brier_by_fold=[trial.user_attrs["Brier " + start] for start, _ in FOLDS[:2]],
            n_by_fold=trial.user_attrs["n_by_fold"],
        )
        if study.study_name == MASK_STUDY:
            row["excluded"] = [key for key, enabled in trial.params.items() if not enabled]
        else:
            row["params"] = trial.params
        rows.append(row)
    return rows


def search(d, audit, device, limits):
    """Обе задачи оптимизируют Brier по объединённым прогнозам двух полугодий."""
    units = source_units(d)
    m = study(MASK_STUDY)
    all_true = dict.fromkeys(units, True)
    blocks = raw_blocks(units)
    seeds = [all_true, mask_from_cols(d, units, BASE + list(TYPES) + SCENE)]
    for name in ("MI", "L1", "Шумовые признаки"):
        seeds.append(mask_from_cols(d, units, audit["sets"][0][name]))
    for block in blocks.values():
        excluded = set(block)
        seeds.append({k: excluded.isdisjoint(fields) for k, fields in units.items()})
    for mask in seeds:
        m.enqueue_trial(mask, skip_if_exists=True)

    def mask_loss(t):
        values = {u: t.suggest_categorical(u, [True, False]) for u in units}
        chosen = allowed_sources(units, values)
        cols = subset(d, chosen)
        if not cols:
            return float("nan")
        p, y = cv(d, [cols, cols], CONTROL, device, t)
        return brier(y, p)

    m.optimize(mask_loss, n_trials=limits[0])
    best_mask = m.best_trial
    mask_cols = subset(d, allowed_sources(units, best_mask.params))

    t = study(TUNE_STUDY)
    choices = ["Все", "Маска Optuna", "MI", "L1", "Шумовые признаки", "Корреляция"]
    for name in choices:
        t.enqueue_trial(dict(CONTROL, design=name), skip_if_exists=True)

    def loss(trial):
        name = trial.suggest_categorical("design", choices)
        params = dict(
            iterations=trial.suggest_int("iterations", 250, 750, step=50),
            depth=trial.suggest_int("depth", 4, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.16, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.5, 24.0, log=True),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
        )
        cols = (
            [mask_cols, mask_cols]
            if name == "Маска Optuna"
            else [s[name] for s in audit["sets"]]
        )
        pred, truth = cv(d, cols, params, device, trial)
        return brier(truth, pred)

    t.optimize(loss, n_trials=limits[1])
    winner = t.best_trial
    params = winner.params.copy()
    design = params.pop("design")
    tuned_cols = (
        [mask_cols] * 2 if design == "Маска Optuna" else [s[design] for s in audit["sets"]]
    )
    tuned, truth = cv(d, tuned_cols, params, device)
    specialist, _ = cv(d, [BASE + list(TYPES) + SCENE] * 2, CONTROL, device)

    calibration = minimize(
        lambda v: brier(truth, calibrated(tuned, v)),
        [0.0, 1.0],
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-13},
    )

    fixed = dict(
        mask=best_mask.params,
        raw=allowed_sources(units, best_mask.params),
        mask_trial=best_mask.number,
        tuned_trial=winner.number,
        params=params,
        design=design,
        brier_search=winner.value,
        calibration=calibration.x.tolist() if calibration.success else [0.0, 1.0],
        weight=mix_weight(truth, tuned, specialist),
    )
    return fixed, {MASK_STUDY: trial_history(m), TUNE_STUDY: trial_history(t)}


def flags(d, tr):
    xyz = d.x[["east_km", "north_km"]].assign(
        speed=pd.to_numeric(d.x.speed_limit.astype("string"), errors="coerce").astype(float)
    )
    complete = xyz.notna().all(axis=1)
    learn = xyz.iloc[tr].dropna()
    q1, q3 = learn.quantile(0.25), learn.quantile(0.75)

    result = pd.DataFrame(np.nan, index=xyz.index, columns=["tukey", "isolation_score"])
    obs = xyz.loc[complete]
    result.loc[complete, "tukey"] = (
        ((obs < q1 - 1.5 * (q3 - q1)) | (obs > q3 + 1.5 * (q3 - q1))).any(axis=1).astype(float)
    )

    forest = IsolationForest(n_estimators=80, max_samples=512, random_state=SEED, n_jobs=4).fit(
        learn
    )
    result.loc[complete, "isolation_score"] = -forest.score_samples(obs)
    return result


def shap_candidates(d, tr, va, device):
    from catboost import Pool

    cut = d.dates.iloc[va].min().normalize() - pd.DateOffset(years=1)
    older = tr[(d.dates.iloc[tr] < cut).to_numpy()]
    student = sampled(tr[(d.dates.iloc[tr] >= cut).to_numpy()], 16000)

    params = dict(CONTROL, iterations=160, depth=4)
    teacher = fit_cb(d.x.iloc[older], d.y[older], params, device)

    def transform(rows):
        frame = d.x.iloc[rows]
        pool = Pool(frame, cat_features=d.cats)
        values = teacher.get_feature_importance(pool, type="ShapValues", thread_count=6)[
            :, :-1
        ].astype("float32")
        return pd.DataFrame(values, index=frame.index, columns=["shap_" + c for c in d.all])

    a, b = transform(student), transform(va)
    train_sets = [d.x.iloc[student], a, d.x.iloc[student].join(a)]
    valid_sets = [d.x.iloc[va], b, d.x.iloc[va].join(b)]

    result = {}
    for name, x, z in zip(SHAPS, train_sets, valid_sets):
        model = fit_cb(x, d.y[student], params, device)
        result[name] = (
            model.predict_proba(z)[:, 1],
            list(x),
            len(student),
        )
    return result


def evaluate(d, fold, fixed, device):
    tr, va = indices(d.dates, fold)
    pred, info = {}, {}

    def record(name, p, cols, ntrain, settings, design):
        pred[name] = np.asarray(p)
        info[name] = {
            "features": cols,
            "n_features": len(cols),
            "train_rows": ntrain,
            "params": settings,
            "design": design,
        }

    record(CONST, np.full(len(va), d.y[tr].mean()), [], len(tr), {}, "Частота в обучении")
    cols = CALENDAR + ROAD
    lr = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=400, tol=1e-6)
    )
    lr.fit(d.x[cols].iloc[tr], d.y[tr])
    record(
        EDA,
        lr.predict_proba(d.x[cols].iloc[va])[:, 1],
        cols,
        len(tr),
        {"C": 1, "max_iter": 400, "tol": 1e-6},
        "Дорога и время из EDA",
    )

    lr = fit_logit(d.x, d.y, tr)
    record(LOGIT, lr.predict_proba(d.x.iloc[va])[:, 1], d.all, min(len(tr), 100_000),
           {"C": 0.3}, "Все допустимые")

    for name, est, cap, params in [
        (
            TREE,
            DecisionTreeClassifier(max_depth=7, min_samples_leaf=90, random_state=SEED),
            65000,
            {"max_depth": 7, "min_samples_leaf": 90},
        ),
        (
            RF,
            RandomForestClassifier(
                n_estimators=80, max_depth=15, min_samples_leaf=35, n_jobs=6, random_state=SEED
            ),
            65000,
            {"n_estimators": 80, "max_depth": 15, "min_samples_leaf": 35},
        ),
    ]:
        rows = sampled(tr, cap)
        pipe = make_pipeline(encoding(d.x), est)
        pipe.fit(d.x.iloc[rows], d.y[rows])
        record(
            name,
            pipe.predict_proba(d.x.iloc[va])[:, 1],
            d.all,
            len(rows),
            params,
            "Все допустимые",
        )

    sets = selectors(d, tr, device)
    mask = subset(d, fixed["raw"])
    tuned = mask if fixed["design"] == "Маска Optuna" else sets[fixed["design"]]
    variants = {
        MAP: (BASE, CONTROL),
        TYPES_MODEL: (BASE + list(TYPES), CONTROL),
        SCENE_MODEL: (BASE + list(TYPES) + SCENE, CONTROL),
        FULL: (d.all, CONTROL),
        **{name: (sets[selector], CONTROL) for selector, name in FEATURE_NAMES.items()},
        MASK: (mask, CONTROL),
        TUNED: (tuned, fixed["params"]),
    }

    cached = {}
    for name, (cols, params) in variants.items():
        key = (tuple(cols), tuple(sorted(params.items())))
        if key not in cached:
            cached[key] = predict_cb(d, tr, va, cols, params, device)
        record(name, cached[key], cols, len(tr), params, name)

    xf = d.x.join(flags(d, tr))
    cb = fit_cb(xf.iloc[tr], d.y[tr], CONTROL, device)
    record(
        ANOM,
        cb.predict_proba(xf.iloc[va])[:, 1],
        list(xf),
        len(tr),
        CONTROL,
        "Все + Тьюки + Isolation Forest",
    )

    record(
        CAL,
        calibrated(pred[TUNED], fixed["calibration"]),
        tuned,
        len(tr),
        dict(fixed["params"], calibration=fixed["calibration"]),
        fixed["design"],
    )
    w = fixed["weight"]
    union = list(dict.fromkeys(tuned + BASE + list(TYPES) + SCENE))
    record(
        MIX,
        w * pred[TUNED] + (1 - w) * pred[SCENE_MODEL],
        union,
        len(tr),
        {"weight": w, "tuned": fixed["params"], "specialist": CONTROL},
        "Настроенная модель и типы с условиями",
    )

    for name, (p, cols, size) in shap_candidates(d, tr, va, device).items():
        record(
            name,
            p,
            cols,
            size,
            dict(CONTROL, iterations=160, depth=4),
            "Одинаковая выборка ученика",
        )

    scores = score_table(pred, d.y[va])
    return pred, scores, info, va


def read_references(path, ids, actual):
    with np.load(path, allow_pickle=False) as z:
        index = pd.MultiIndex.from_arrays([z["collision_index"], z["y"]])
        rows = pd.Series(np.arange(len(index)), index=index)
        pos = rows.loc[pd.MultiIndex.from_arrays([ids, actual])].to_numpy()
        previous_types = "archive_types" if "archive_types" in z else "archive_mac"
        return {
            "archive_types": z[previous_types][pos],
            **{k: z[k][pos] for k in ("archive_scene", "archive_map", "archive_six")},
        }


def original_control(d, pred, scores, info):
    from catboost import CatBoostClassifier

    name = "Повтор исходного CatBoost"
    cols = BASE + list(TYPES)
    params = {
        "iterations": 400,
        "depth": 5,
        "learning_rate": 0.08,
        "one_hot_max_size": 255,
        "max_ctr_complexity": 1,
        "random_seed": SEED,
        "thread_count": 4,
    }
    checks = {}

    for f in (2, 3):
        tr, va = indices(d.dates, f)
        model = CatBoostClassifier(
            **params, verbose=False, allow_writing_files=False, task_type="CPU"
        )
        model.fit(d.x[cols].iloc[tr], d.y[tr], cat_features=categorical(d.x[cols]))
        p = model.predict_proba(d.x[cols].iloc[va])[:, 1]
        checks[str(f)] = score_table({name: p}, d.y[va])[name]
    pred[name] = p
    scores[name] = checks["3"]
    info[name] = dict(n_features=len(cols), params=params, design="35 + 8 типов ТС", train_rows=len(tr))
    return {name: checks["2"]}


def coverage(d):
    movement = [c for c in d.all if c.startswith("vehicle_manoeuvre=")]
    makes = [c for c in d.all if c.startswith("generic_make_model=")]
    known = pd.DataFrame(
        {
            "Тип ТС из восьми групп": d.x[list(TYPES)].max(axis=1).gt(0),
            "Освещение": d.x.light_conditions.astype("string").ne("?"),
            "Манёвр": d.x[movement].notna().any(axis=1),
            "Марка и модель": d.x[makes].notna().any(axis=1),
            "Территория полиции по архиву": d.x.police_area_map.astype("string").ne("?"),
            "Переход найден в архиве": d.x.physical_crossing_map.astype("string").ne("?"),
        },
        index=d.x.index,
    )
    return {
        k: {str(i): float(v) for i, v in group.items()}
        for k, group in known.groupby(d.dates.dt.year).mean().to_dict().items()
    }


def run(folder, out, reference=None, device="CPU", limits=(24, 32)):
    """Подбор до 2023-I, выбор по 2023-II, контроль на 2024 году. 2025 год исключён."""
    beginning = now()
    out, folder = Path(out), Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    d = Dataset(folder, 2023)
    audit = screen(d, device)

    fixed, trials = search(d, audit, device, limits)
    search_predictions, selection, info, va = evaluate(d, 2, fixed, device)
    winner = min(selection, key=lambda k: selection[k]["Brier"])
    frozen = dict(
        settings=fixed,
        selection=selection,
        features=info[winner]["features"],
        winner=winner,
        n=len(va),
        utc=now(),
    )
    del d, search_predictions
    gc.collect()

    d = Dataset(folder, 2024)
    pred, scores, info, va = evaluate(d, 3, frozen["settings"], device)
    idx = d.x.index[va].to_numpy(dtype="U")
    y = d.y[va]
    dates = d.dates.iloc[va].to_numpy(dtype="datetime64[D]")

    refs, prior = {}, {}
    if reference is not None and reference.is_file():
        refs = read_references(reference, idx, y)
        prior = {
            REF: "archive_types",
            REF_SCENE: "archive_scene",
            "Архив, карта": "archive_map",
            "Архив, шесть полей": "archive_six",
        }

    for name, key in prior.items():
        scores.update(score_table({name: refs[key]}, y))

    winner = frozen["winner"]
    controls = {name: pred[name] for name in (EDA, FULL, TYPES_MODEL)}
    controls.update({name: refs[prior[name]] for name in (REF, REF_SCENE) if name in prior})
    ci = {
        name: paired_interval(pd.Series(dates), y, pred[winner], p)
        for name, p in controls.items()
    }
    segments = {
        "Велосипед упомянут": d.x.bicycle.iloc[va].eq(1),
        "Мотоцикл упомянут": d.x.motorbike.iloc[va].eq(1),
        "Световой день": d.q.light_conditions.iloc[va].eq(1),
        "Темнота": d.q.light_conditions.iloc[va].isin([4, 5, 6, 7]),
    }
    types_control = refs.get("archive_types", pred[TYPES_MODEL])
    subgroups = {
        k: {
            "n": int(v.sum()),
            "winner": brier(y[v], pred[winner][v]),
            "types_reference": brier(y[v], types_control[v]),
        }
        for k, v in segments.items()
        if v.any()
    }

    extra23 = original_control(d, pred, scores, info)
    probs = {
        f"p{i:02d}": np.asarray(pred[name], dtype="float32") for i, name in enumerate(pred)
    }
    keys = dict(zip(pred, probs))
    data_folder = out / "data"
    data_folder.mkdir(exist_ok=True)
    temp = data_folder / "validated.tmp.npz"
    np.savez_compressed(temp, collision_index=idx, date=dates, y=y, **probs, **refs)
    temp.replace(data_folder / NPZNAME)

    audit["counts"] = [{k: len(v) for k, v in fold.items()} for fold in audit.pop("sets")]
    summary = dict(
        frozen=frozen,
        validation=scores,
        extra23=extra23,
        coverage=coverage(d),
        info={name: {k: row[k] for k in ("n_features", "train_rows", "design", "params")}
              for name, row in info.items()},
        folds=FOLDS[:2],
        trials=trials,
        audit=audit,
        ci=ci,
        subgroups=subgroups,
        keys=keys,
        reference=prior,
        n=len(y),
        positive=int(y.sum()),
        metrics="Brier",
        lineage={k: sorted(d.roots[k]) for k in EXAMPLES},
        groups=pd.Series(d.group).value_counts().to_dict(),
        units=source_units(d),
        start=beginning,
        finish=now(),
        input_columns=len(d.all),
    )
    write_json(out / RESULTS_FILE, summary)
    return summary


def repeat(folder, model_dir, limits=(24, 32)):
    """Сохранить новый эксперимент отдельно от зафиксированных результатов."""
    prepare_data(folder)
    target = Path(mkdtemp(prefix="reported-fields-", dir=folder))
    previous = model_dir / "data" / NPZNAME
    result = run(folder, target, previous, limits=limits)
    return target, result
