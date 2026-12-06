import argparse
import gc
import json
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from datetime import datetime, timezone

import numpy as np
import optuna
import pandas as pd
from catboost import Pool
from scipy.optimize import minimize
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from brier_search import SEED, brier, calibrated, mix_weight, paired_interval, score_table
from report_features import Dataset, BASE, TYPES, SCENE, ROAD, CALENDAR
from report_selection import (
    CONTROL,
    FOLDS,
    categorical,
    encoding,
    fit_cb,
    indices,
    permutations,
    predict_cb,
    raw_blocks,
    sampled,
    selectors,
    source_units,
)

MASK_STUDY = "reported_fields_source_masks"
TUNE_STUDY = "reported_fields_catboost"
DBNAME = "collision_severity_optuna.db"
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
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False))
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def screen(d, out, device, with_pi=True):
    sets, ablation, method_scores, impacts, details = [], {}, {}, [], []
    for fold in (0, 1):
        completed = out / f"screen-{fold}.json"
        if completed.exists():
            row = read_json(completed)
        else:
            tr, va = indices(d.dates, fold)
            variants, meta = selectors(d, tr, device)
            losses = {}
            for name, cols in variants.items():
                losses[name] = brier(d.y[va], predict_cb(d, tr, va, cols, CONTROL, device))

            removed = {}
            for group in dict.fromkeys(d.group.values()):
                cols = [c for c in d.all if d.group[c] != group]
                removed[group] = brier(d.y[va], predict_cb(d, tr, va, cols, CONTROL, device))

            print("Отбор, фолд", fold, losses, "начало перестановок", flush=True)
            pi = permutations(d, fold, tr, va, device) if with_pi else {}
            row = dict(sets=variants, meta=meta, loss=losses, dropped=removed, pi=pi)
            write_json(completed, row)

        sets.append(row["sets"])
        details.append(row["meta"])
        impacts.append(row["pi"])
        for k, v in row["dropped"].items():
            ablation.setdefault(k, []).append(v)
        for k, v in row["loss"].items():
            method_scores.setdefault(k, []).append(v)
        print("Проверен фолд", fold, flush=True)

    return dict(
        sets=sets, meta=details, ablation=ablation, methods=method_scores, permutation=impacts
    )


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
        t.set_user_attr("features_by_fold", cols)
        t.set_user_attr("n_by_fold", [len(x) for x in cols])
    return np.concatenate(pred), np.concatenate(truth)


def study(path, name):
    return optuna.create_study(
        study_name=name,
        storage="sqlite:///" + str(path.resolve()),
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
        load_if_exists=True,
    )


def optimize(st, fn, count, seconds):
    remain = count - len([t for t in st.trials if t.state.is_finished()])
    if remain > 0:
        st.optimize(fn, n_trials=remain, timeout=max(1, seconds), catch=())
    return st.best_trial


def search(d, audit, out, device, limits, deadline):
    units = source_units(d)
    m = study(out / DBNAME, MASK_STUDY)
    m.set_user_attr("folds", FOLDS[:2])
    if not m.trials:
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
        t.set_user_attr("raw_fields", chosen)
        if not cols:
            return float("nan")
        p, y = cv(d, [cols, cols], CONTROL, device, t)
        return brier(y, p)

    best_mask = optimize(m, mask_loss, limits[0], max(1, (deadline - monotonic()) * 0.42))
    mask_cols = subset(d, allowed_sources(units, best_mask.params))

    t = study(out / DBNAME, TUNE_STUDY)
    t.set_user_attr("folds", FOLDS[:2])
    choices = ["Все", "Маска Optuna", "MI", "L1", "Шумовые признаки", "Корреляция"]
    if not t.trials:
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

    winner = optimize(t, loss, limits[1], deadline - monotonic())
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

    return dict(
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
        start = monotonic()
        model = fit_cb(x, d.y[student], params, device)
        result[name] = (
            model.predict_proba(z)[:, 1],
            list(x),
            len(student),
            monotonic() - start,
        )
    return result


def evaluate(d, fold, fixed, device):
    tr, va = indices(d.dates, fold)
    pred, info = {}, {}

    def record(name, p, cols, ntrain, seconds, settings, design):
        pred[name] = np.asarray(p)
        info[name] = {
            "features": cols,
            "n_features": len(cols),
            "train_rows": ntrain,
            "seconds": round(seconds, 2),
            "params": settings,
            "design": design,
        }

    record(CONST, np.full(len(va), d.y[tr].mean()), [], len(tr), 0, {}, "Частота в обучении")
    cols = CALENDAR + ROAD
    tick = monotonic()
    lr = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=400, tol=1e-6)
    )
    lr.fit(d.x[cols].iloc[tr], d.y[tr])
    record(
        EDA,
        lr.predict_proba(d.x[cols].iloc[va])[:, 1],
        cols,
        len(tr),
        monotonic() - tick,
        {"C": 1, "max_iter": 400, "tol": 1e-6},
        "Дорога и время из EDA",
    )

    for name, est, cap, params in [
        (
            LOGIT,
            LogisticRegression(solver="liblinear", C=0.3, max_iter=150, random_state=SEED),
            100000,
            {"C": 0.3},
        ),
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
        tick = monotonic()
        rows = sampled(tr, cap)
        pipe = make_pipeline(encoding(d.x), est)
        pipe.fit(d.x.iloc[rows], d.y[rows])
        record(
            name,
            pipe.predict_proba(d.x.iloc[va])[:, 1],
            d.all,
            len(rows),
            monotonic() - tick,
            params,
            "Все допустимые",
        )

    sets, meta = selectors(d, tr, device)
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
            tick = monotonic()
            p = predict_cb(d, tr, va, cols, params, device)
            cached[key] = (p, monotonic() - tick)
        p, secs = cached[key]
        record(name, p, cols, len(tr), secs, params, name)

    tick = monotonic()
    xf = d.x.join(flags(d, tr))
    cb = fit_cb(xf.iloc[tr], d.y[tr], CONTROL, device)
    record(
        ANOM,
        cb.predict_proba(xf.iloc[va])[:, 1],
        list(xf),
        len(tr),
        monotonic() - tick,
        CONTROL,
        "Все + Тьюки + Isolation Forest",
    )

    record(
        CAL,
        calibrated(pred[TUNED], fixed["calibration"]),
        tuned,
        len(tr),
        info[TUNED]["seconds"],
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
        info[TUNED]["seconds"] + info[SCENE_MODEL]["seconds"],
        {"weight": w, "tuned": fixed["params"], "specialist": CONTROL},
        "Настроенная модель и типы с условиями",
    )

    tick = monotonic()
    for name, (p, cols, size, secs) in shap_candidates(d, tr, va, device).items():
        record(
            name,
            p,
            cols,
            size,
            secs,
            dict(CONTROL, iterations=160, depth=4),
            "Одинаковая выборка ученика",
        )
    meta["shap_all_seconds"] = round(monotonic() - tick, 2)

    scores = score_table(pred, d.y[va])
    return pred, scores, info, va, meta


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


def confirm_original(folder, aux, out):
    from catboost import CatBoostClassifier

    out = Path(out)
    summary = read_json(out / "results.json")
    name = "Повтор исходного CatBoost"
    if name in summary["validation"]:
        return summary

    d = Dataset(folder, aux, 2024)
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
        start = monotonic()
        model = CatBoostClassifier(
            **params, verbose=False, allow_writing_files=False, task_type="CPU"
        )
        model.fit(d.x[cols].iloc[tr], d.y[tr], cat_features=categorical(d.x[cols]))
        p = model.predict_proba(d.x[cols].iloc[va])[:, 1]
        checks[str(f)] = score_table({name: p}, d.y[va])[name]
        checks[str(f)]["seconds"] = monotonic() - start
        print(name, FOLDS[f][0], checks[str(f)], flush=True)

    file = out / "data" / NPZNAME
    with np.load(file, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["p_repeat"] = (
        pd.Series(p, index=d.x.index[va]).loc[arrays["collision_index"]].to_numpy()
    )
    temp = file.with_name("confirmed.tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(file)

    summary["keys"][name] = "p_repeat"
    summary["validation"][name] = {k: v for k, v in checks["3"].items() if k != "seconds"}
    summary["info"][name] = {
        "features": cols,
        "n_features": len(cols),
        "params": params,
        "design": "35 + 8 типов ТС",
        "train_rows": len(tr),
        "seconds": checks["3"]["seconds"],
    }
    summary["extra23"] = {name: checks["2"]}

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
    summary["coverage"] = {
        k: {str(i): float(v) for i, v in group.items()}
        for k, group in known.groupby(d.dates.dt.year).mean().to_dict().items()
    }

    summary["finish"] = now()
    study(out / DBNAME, TUNE_STUDY).set_user_attr("results", summary)
    write_json(out / "results.json", summary)
    return summary


def run(folder, aux, out, reference, device="CPU", limits=(24, 32), budget=3600, resume=False):
    started = monotonic()
    out, folder, aux = map(Path, (out, folder, aux))
    out.mkdir(parents=True, exist_ok=True)
    if not resume and ((out / "run.json").exists() or (out / DBNAME).exists()):
        out = Path(mkdtemp(prefix="run-", dir=out))
        print("Каталог нового исследования", out, flush=True)
    state = out / "run.json"
    if resume and all(
        path.is_file() for path in (out / "results.json", out / DBNAME, out / "data" / NPZNAME)
    ):
        return confirm_original(folder, aux, out)
    if not state.exists():
        write_json(state, {"start": now()})

    elapsed = (
        datetime.now(timezone.utc) - datetime.fromisoformat(read_json(state)["start"])
    ).total_seconds()
    deadline = started + budget - elapsed - 900
    checkpoint = out / "frozen.json"

    d = Dataset(folder, aux, 2023)
    print("Таблица X", d.x.shape, "отбор начат", now(), flush=True)
    audit = screen(d, out, device)

    if checkpoint.exists():
        frozen = read_json(checkpoint)
    else:
        config = out / "settings.json"
        if config.exists():
            fixed = read_json(config)
        else:
            fixed = search(d, audit, out, device, limits, deadline)
            write_json(config, fixed)

        _, selection, info, va, meta = evaluate(d, 2, fixed, device)
        winner = min(selection, key=lambda k: selection[k]["Brier"])
        frozen = dict(
            settings=fixed,
            selection=selection,
            info=info,
            winner=winner,
            n=len(va),
            meta=meta,
            utc=now(),
        )
        write_json(checkpoint, frozen)
    print("По 2023-II зафиксирована модель", frozen["winner"], now(), flush=True)
    del d
    gc.collect()

    d = Dataset(folder, aux, 2024)
    pred, scores, info, va, meta = evaluate(d, 3, frozen["settings"], device)
    idx = d.x.index[va].to_numpy(dtype="U")
    y = d.y[va]
    dates = d.dates.iloc[va].to_numpy(dtype="datetime64[D]")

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
    ci = {
        name: paired_interval(pd.Series(dates), y, pred[winner], p)
        for name, p in [
            (REF, refs["archive_types"]),
            (REF_SCENE, refs["archive_scene"]),
            (EDA, pred[EDA]),
            (FULL, pred[FULL]),
            (TYPES_MODEL, pred[TYPES_MODEL]),
        ]
    }
    segments = {
        "Велосипед упомянут": d.x.bicycle.iloc[va].eq(1),
        "Мотоцикл упомянут": d.x.motorbike.iloc[va].eq(1),
        "Световой день": d.q.light_conditions.iloc[va].eq(1),
        "Темнота": d.q.light_conditions.iloc[va].isin([4, 5, 6, 7]),
    }
    subgroups = {
        k: {
            "n": int(v.sum()),
            "winner": brier(y[v], pred[winner][v]),
            "types_reference": brier(y[v], refs["archive_types"][v]),
        }
        for k, v in segments.items()
        if v.any()
    }

    probs = {
        f"p{i:02d}": np.asarray(pred[name], dtype="float32") for i, name in enumerate(pred)
    }
    keys = dict(zip(pred, probs))
    data_folder = out / "data"
    data_folder.mkdir(exist_ok=True)
    temp = data_folder / "validated.tmp.npz"
    np.savez_compressed(temp, collision_index=idx, date=dates, y=y, **probs, **refs)
    temp.replace(data_folder / NPZNAME)

    summary = dict(
        frozen=frozen,
        validation=scores,
        info=info,
        meta=meta,
        audit=audit,
        ci=ci,
        subgroups=subgroups,
        keys=keys,
        reference=prior,
        n=len(y),
        positive=int(y.sum()),
        metrics="Brier",
        lineage={k: sorted(v) for k, v in d.roots.items()},
        groups=d.group,
        units=source_units(d),
        start=read_json(state)["start"],
        finish=now(),
        input_columns=len(d.all),
    )
    st = study(out / DBNAME, TUNE_STUDY)
    st.set_user_attr("results", summary)
    write_json(out / "results.json", summary)
    print(
        "2024",
        winner,
        scores[winner],
        "контроль",
        scores[TYPES_MODEL],
        "полный",
        scores[FULL],
        now(),
        flush=True,
    )

    del d
    gc.collect()

    return confirm_original(folder, aux, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Сравнить модели прогноза тяжести ДТП.")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--aux", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    cli.add_argument("--resume", action="store_true")

    args = cli.parse_args()
    run(args.data, args.aux, args.output, args.reference, args.device, resume=args.resume)
