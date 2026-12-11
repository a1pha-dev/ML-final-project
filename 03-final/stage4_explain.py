"""Объяснения прогнозов на валидации. Все фоновые ДТП берутся из обучения."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import r2_score


_LABELS = {
    "bicycle": "Велосипед", "motorbike": "Мотоцикл", "car": "Легковая машина",
    "taxi": "Такси", "bus": "Автобус", "van": "Фургон", "lorry": "Грузовик",
    "personal_mobility": "Средство индивидуальной мобильности",
    "first_point_of_impact": "Место первого удара",
    "vehicle_manoeuvre": "Манёвр ТС", "vehicle_location_restricted_lane": "Полоса движения ТС",
    "vehicle_direction_from": "Направление, откуда ехало ТС",
    "vehicle_direction_to": "Направление, куда ехало ТС",
    "junction_location": "Положение ТС у перекрёстка",
    "skidding_and_overturning": "Занос или опрокидывание",
    "hit_object_in_carriageway": "Удар о предмет на дороге",
    "vehicle_leaving_carriageway": "Выезд за пределы дороги",
    "hit_object_off_carriageway": "Удар о предмет вне дороги",
    "vehicle_left_hand_drive": "Расположение руля", "generic_make_model": "Марка и модель ТС",
    "towing_and_articulation": "Буксировка", "escooter_flag": "Электросамокат",
    "speed_limit": "Ограничение скорости", "urban_or_rural_area": "Тип местности",
    "sun_elevation": "Высота солнца", "road_type": "Тип дороги",
    "weather_conditions": "Погода", "light_conditions": "Освещение",
    "road_surface_conditions": "Состояние покрытия", "prior_district": "Частота тяжёлых ДТП в районе",
    "prior_route": "Частота тяжёлых ДТП на маршруте",
    "prior_grid_5km": "Частота тяжёлых ДТП в ячейке карты",
    "district": "Район ДТП (ONS)", "police_area_map": "Территория полиции по архивной карте",
    "north_km": "Северная координата, км", "east_km": "Восточная координата, км",
    "first_road_class": "Класс первой дороги", "second_road_class": "Класс второй дороги",
    "second_road_number": "Номер второй дороги", "route": "Маршрут",
    "junction_geometry": "Геометрия перекрёстка", "junction_detail": "Тип перекрёстка",
    "junction_control": "Регулирование перекрёстка", "trunk": "Магистральная сеть",
    "local_authority_highway": "Дорожная администрация", "lsoa_of_accident_location": "Район переписи (LSOA)",
    "grid_1km": "Ячейка карты 1 км", "grid_5km": "Ячейка карты 5 км",
    "count_30d": "Число ДТП за 30 дней в архиве", "count_365d": "Число ДТП за год в архиве",
    "days_since_archive_event": "Дни с предыдущего архивного ДТП",
    "knn_dist_16": "Среднее расстояние до 16 соседних ДТП", "knn_dist_64": "Среднее расстояние до 64 соседних ДТП",
    "knn_rate_16": "Доля тяжёлых среди 16 соседних ДТП", "knn_rate_64": "Доля тяжёлых среди 64 соседних ДТП",
    "sin_hour": "Час суток (синус)", "cos_hour": "Час суток (косинус)",
    "sin_month": "Месяц (синус)", "cos_month": "Месяц (косинус)",
    "minute_sin": "Время с учётом минут (синус)", "minute_cos": "Время с учётом минут (косинус)",
    "week_sin": "Время внутри недели (синус)", "week_cos": "Время внутри недели (косинус)",
    "reported_obstacle": "Препятствие на дороге", "physical_crossing_map": "Переход по архивной карте",
    "reported_site_condition": "Особые условия на месте", "reported_crossing_control": "Регулирование перехода",
    "type_horse": "Верховая лошадь", "type_agricultural": "Сельхозтехника",
    "type_other_reported": "Другой тип ТС", "type_tram": "Трамвай",
}

# DfT Road Safety Open Dataset Data Guide 2025, лист 2024_code_list.
# Nearside/offside в этой выгрузке с левосторонним движением — слева/справа.
_CODES = {
    "first_point_of_impact": {0: "удара не было", 1: "в переднюю часть ТС", 2: "в заднюю часть ТС",
                              3: "в правый бок ТС", 4: "в левый бок ТС"},
    "vehicle_manoeuvre": {1: "задний ход", 2: "на стоянке", 3: "ожидание движения прямо",
                          4: "замедление или остановка", 5: "начало движения", 6: "разворот",
                          7: "левый поворот", 8: "ожидание левого поворота", 9: "правый поворот",
                          10: "ожидание правого поворота", 11: "перестроение влево", 12: "перестроение вправо",
                          13: "обгон справа", 14: "объезд стоящего ТС справа", 15: "обгон слева", 19: "прямо"},
    "vehicle_location_restricted_lane": {0: "основная проезжая часть", 1: "трамвайные пути",
                                         2: "автобусная полоса", 4: "велополоса на дороге",
                                         5: "велодорожка или совмещённая дорожка", 6: "карман или обочина", 9: "тротуар"},
    "vehicle_leaving_carriageway": {0: "без съезда", 1: "налево", 2: "налево с отскоком",
                                    3: "прямо на перекрёстке", 4: "на разделительную полосу справа",
                                    5: "на разделительную полосу с отскоком", 6: "через разделительную полосу",
                                    7: "направо", 8: "направо с отскоком"},
    "skidding_and_overturning": {0: "отсутствуют", 1: "занос", 2: "занос и опрокидывание",
                                 3: "складывание автопоезда", 4: "складывание и опрокидывание", 5: "опрокидывание"},
    "junction_location": {0: "дальше 20 м от перекрёстка", 1: "на подходе к перекрёстку",
                          2: "на выходе с перекрёстка", 3: "выезд с кольца", 4: "въезд на кольцо",
                          5: "съезд с главной дороги", 6: "въезд на главную дорогу",
                          7: "въезд с примыкающей полосы", 8: "внутри перекрёстка"},
    "hit_object_off_carriageway": {0: "без удара", 1: "знак или светофор", 2: "фонарный столб",
                                   3: "столб связи или электросети", 4: "дерево", 5: "остановка",
                                   6: "центральное ограждение", 7: "боковое ограждение", 8: "погружение в воду",
                                   9: "канава", 10: "другой стационарный объект", 11: "стена или забор"},
    "hit_object_in_carriageway": {0: "без удара", 1: "место предыдущего ДТП", 2: "дорожные работы",
                                  4: "припаркованное ТС", 5: "пролёт моста", 6: "боковая часть моста",
                                  7: "столбик или островок безопасности", 8: "открытая дверь ТС",
                                  9: "центральный островок кольца", 10: "бордюр", 11: "другой объект", 12: "животное"},
    "towing_and_articulation": {0: "без прицепа", 1: "сочленённое ТС", 2: "несколько прицепов",
                                3: "жилой прицеп", 4: "один прицеп", 5: "прочая буксировка"},
    "vehicle_left_hand_drive": {1: "правый руль", 2: "левый руль"},
    "escooter_flag": {0: "другое ТС", 1: "электросамокат"},
}
_DIRECTIONS = {0: "на стоянке", 1: "север", 2: "северо-восток", 3: "восток", 4: "юго-восток",
               5: "юг", 6: "юго-запад", 7: "запад", 8: "северо-запад"}
_CODES.update(vehicle_direction_from=_DIRECTIONS, vehicle_direction_to=_DIRECTIONS)
_VEHICLES = {"bicycle": "велосипеда", "motorbike": "мотоцикла", "car": "машины", "taxi": "такси", "bus": "автобуса",
             "van": "фургона", "lorry": "грузовика", "personal_mobility": "средства индивидуальной мобильности"}


def _feature_label(name):
    if "=" in name:
        field, value = name.split("=", 1)
        if value == "other":
            value = "вне обучающего словаря"
        elif field in _CODES:
            key = int(value.removesuffix(".0")) if value.removesuffix(".0").isdigit() else value
            value = _CODES[field].get(key, value)
            if field == "first_point_of_impact" and key in (1, 2, 3, 4):
                return f"Первый удар {value}"
        if field in _LABELS:
            return f"{_LABELS[field]} · {value}"
    if name.startswith("speed_if_"):
        vehicle = name.removeprefix("speed_if_")
        return f"Лимит при участии {_VEHICLES.get(vehicle, vehicle)}, миль/ч"
    if "/" in name:
        vehicle, action = name.split("/", 1)
        actions = {"turn": "поворот", "ahead": "прямо", "stationary": "остановка",
                   "passing": "обгон, объезд или перестроение"}
        if vehicle in _LABELS and action in actions:
            return f"{_LABELS[vehicle]} · {actions[action]}"
    return _LABELS.get(name, name)


def _shown(value):
    if pd.isna(value):
        return "нет сведений"
    if isinstance(value, (np.floating, float)):
        return f"{value:.4g}"
    return str(value)


def _condition_label(field, rule):
    if not rule.startswith("= "):
        return rule
    value = rule[2:].removesuffix(".0")
    if value == "?":
        return "нет сведений"
    if "=" in field or "/" in field or field in _VEHICLES or field.startswith("type_"):
        return {"1": "отмечено", "0": "не отмечено"}.get(value, rule)
    if field == "police_area_map":
        return {"1": "= Metropolitan Police", "14": "= Южный Йоркшир"}.get(value, rule)
    return rule


def _decimal(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _example_positions(y, scores):
    """Два полюса прогноза в каждом классе, без выбора рабочего порога."""
    examples = []
    for label, low, high in [
        (1, "Тяжёлое ДТП с низким прогнозом", "Тяжёлое ДТП с высоким прогнозом"),
        (0, "Лёгкое ДТП с низким прогнозом", "Лёгкое ДТП с высоким прогнозом"),
    ]:
        available = np.flatnonzero(y == label)
        if len(available) < 2:
            raise ValueError(f"Для разбора нужно хотя бы два ДТП класса {label}")
        ordered = available[np.argsort(scores[available], kind="stable")]
        examples.extend([(ordered[0], low), (ordered[-1], high)])
    return [examples[i] for i in [0, 3, 1, 2]]


def _calibrated_shap(model, calibration, frame):
    from catboost import Pool

    pool = Pool(frame, cat_features=model.get_cat_feature_indices())
    shap = model.get_feature_importance(pool, type="ShapValues", thread_count=4)
    offset, slope = calibration
    effects = np.asarray(shap[:, :-1]) * slope
    base = offset + slope * shap[:, -1]
    return effects, base


def _linear_contributions(pipeline, background, examples):
    """Разложение logit(p) относительно среднего линейного выхода на фоне."""
    encoder, estimator = pipeline.steps[0][1], pipeline.steps[-1][1]
    encoded = encoder.transform(examples)
    data = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)
    mean = np.asarray(encoder.transform(background).mean(axis=0)).ravel()
    beta = estimator.coef_[0]
    # Имена one-hot столбцов в encoding() этапа 3 имеют вид поле::=значение.
    original = [str(name).split("::=", 1)[0] for name in encoder.get_feature_names_out()]
    absent = set(original) - set(examples.columns)
    if absent:
        raise ValueError(f"Неизвестные исходные столбцы логита: {sorted(absent)}")
    effects = pd.DataFrame((data - mean) * beta, columns=original, index=examples.index)
    effects = effects.T.groupby(level=0, sort=False).sum().T.reindex(columns=examples.columns)
    base = float(estimator.intercept_[0] + mean @ beta)
    np.testing.assert_allclose(
        expit(base + effects.sum(axis=1)), pipeline.predict_proba(examples)[:, 1], atol=1e-7
    )
    return effects, base


def _condition_matrix(background, event):
    """1 = то же значение или тот же квартиль, что и у разбираемого ДТП."""
    indicator = np.empty((len(background), len(background.columns)), dtype=bool)
    conditions = []
    for j, field in enumerate(background.columns):
        source, value = background[field], event[field]
        if pd.isna(value):
            same, rule = source.isna(), "нет сведений"
        elif not pd.api.types.is_numeric_dtype(source) or source.nunique(dropna=True) <= 12:
            same, rule = source.eq(value).fillna(False), f"= {value}"
        else:
            observed = source.to_numpy(dtype=float, na_value=np.nan)
            bounds = np.unique(np.nanquantile(observed, [0.25, 0.5, 0.75]))
            which = np.searchsorted(bounds, value, side="left")
            same = np.isfinite(observed) & (np.searchsorted(bounds, observed, side="left") == which)
            if which == 0:
                rule = f"≤ {bounds[0]:.4g}"
            elif which == len(bounds):
                rule = f"> {bounds[-1]:.4g}"
            else:
                rule = f"({bounds[which - 1]:.4g}, {bounds[which]:.4g}]"
        indicator[:, j] = same
        conditions.append(_condition_label(field, rule))
    return indicator, conditions


def _explain_lime(background, event, reference_scores, target_score, seed, max_terms=12):
    """LIME с эмпирической окрестностью: запросы только для реальных ДТП.

    Локальная линейная модель аппроксимирует калиброванную вероятность.
    Проверочные соседи не участвуют ни в подборе коэффициентов, ни в выборе
    переменных. Для квартилей и расстояний используются только признаки.
    """
    from lime.lime_base import LimeBase

    indicator, rules = _condition_matrix(background, event)
    support = indicator.sum(axis=0)
    active = (support >= 3) & ((len(background) - support) >= 3)
    if not active.any():
        raise ValueError("В фоне недостаточно различающихся наблюдаемых признаков для LIME")
    distance = 1 - indicator[:, active].mean(axis=1)
    rng = np.random.default_rng(seed)
    # Случайный порядок до сортировки не отдаёт предпочтение ранним датам при равенстве.
    order = rng.permutation(len(distance))
    neighbors = order[np.argsort(distance[order], kind="stable")[:1200]]
    neighbors = rng.permutation(neighbors)
    heldout, train = np.split(neighbors, [max(2, len(neighbors) // 5)])
    # Исключаем эффекты, которые не удаётся оценить по обучающим соседям.
    support = indicator[train].sum(axis=0)
    used = np.flatnonzero(active & (support >= 2) & ((len(train) - support) >= 2))
    if not len(used):
        raise ValueError("В локальной окрестности нет признаков с достаточной поддержкой")
    width = max(float(np.median(distance[train])), 0.05)

    def kernel(d):
        return np.exp(-0.5 * (d / width) ** 2)

    design = np.vstack((np.ones(len(used)), indicator[np.ix_(train, used)]))
    scores = np.r_[target_score, reference_scores[train]]
    model = LimeBase(kernel, random_state=seed)
    intercept, terms, r_train, at_case = model.explain_instance_with_data(
        design, np.column_stack((1 - scores, scores)), np.r_[0., distance[train]],
        label=1, num_features=min(max_terms, len(used)), feature_selection="highest_weights",
    )
    term_index = np.array([used[i] for i, _ in terms], dtype=int)
    weights = np.array([weight for _, weight in terms])
    predicted = intercept + indicator[np.ix_(heldout, term_index)] @ weights
    diagnostics = {
        "lime_at_case": float(np.asarray(at_case).item()),
        "p_catboost": float(target_score),
        "abs_error": float(abs(np.asarray(at_case).item() - target_score)),
        "r2_train": float(r_train),
        "r2_holdout": float(r2_score(reference_scores[heldout], predicted,
                                     sample_weight=kernel(distance[heldout]))),
        "n_train": len(train) + 1,
        "n_holdout": len(heldout),
    }
    terms = {background.columns[i]: (rules[i], w) for i, w in zip(term_index, weights)}
    return terms, diagnostics


def explain_validation(bundle, *, seed=42, shap_rows=1000, lime_rows=12000):
    """Глобальный TreeSHAP и четыре исхода на ДТП 2024 года (ValidationBundle)."""
    X = bundle.X_val
    scores = bundle.predictions
    if not X.index.equals(scores.index):
        raise ValueError("Порядок ДТП в признаках и прогнозах различается")
    if len(bundle.X_train) < 20 or lime_rows < 20 or shap_rows < 1:
        raise ValueError("Требуется не менее 20 фоновых ДТП и одного объекта для SHAP")
    y = np.asarray(bundle.y_val)
    np.testing.assert_array_equal(y, scores["y"].to_numpy())
    ranked = _example_positions(y, scores["p_catboost"].to_numpy())
    rows, labels = zip(*ranked)
    examples = X.iloc[list(rows)]
    background = bundle.X_train.sample(n=min(lime_rows, len(bundle.X_train)), random_state=seed)
    sample_pos = np.sort(np.random.default_rng(seed).choice(len(X), min(len(X), shap_rows), replace=False))
    combined = np.union1d(sample_pos, rows)
    shap, base = _calibrated_shap(bundle.catboost, bundle.calibration, X.iloc[combined])
    np.testing.assert_allclose(
        expit(base + shap.sum(axis=1)), scores["p_catboost"].iloc[combined], atol=1e-6
    )
    average = np.abs(shap[np.searchsorted(combined, sample_pos)]).mean(axis=0)
    global_shap = pd.DataFrame({
        "feature": X.columns, "label": [_feature_label(k) for k in X.columns],
        "group": [bundle.groups.get(k, "") for k in X.columns],
        "mean_abs_shap": average,
        "n": len(sample_pos),
    }).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    cb_local, cb_base = (a[np.searchsorted(combined, rows)] for a in (shap, base))
    linear, linear_base = _linear_contributions(bundle.logistic, background, examples)
    np.testing.assert_allclose(
        expit(linear_base + linear.sum(axis=1)), scores["p_logit"].iloc[list(rows)], atol=1e-6
    )
    offset, slope = bundle.calibration
    reference_scores = expit(offset + slope * bundle.catboost.predict(background, prediction_type="RawFormulaVal"))
    cases, local, fidelity = [], [], []
    for i, (row, label) in enumerate(ranked):
        event, pred = examples.iloc[i], scores.iloc[row]
        metadata = {"case_id": str(examples.index[i]), "example": label}
        terms, diagnostics = _explain_lime(background, event, reference_scores, pred.p_catboost, seed + i)
        cases.append({
            **metadata, "y": int(y[row]), "p_catboost": pred.p_catboost, "p_logit": pred.p_logit,
            "shap_base": cb_base[i], "logit_base": linear_base,
        })
        fidelity.append({**metadata, **diagnostics})
        for j, field in enumerate(X.columns):
            condition, weight = terms.get(field, (None, np.nan))
            local.append({
                **metadata, "feature": field, "label": _feature_label(field), "value": event[field],
                "shap_logodds": cb_local[i, j], "logit_contribution": linear.iloc[i, j],
                "lime_condition": condition, "lime_weight": weight,
            })
    return {
        "global_shap": global_shap, "cases": pd.DataFrame(cases),
        "local": pd.DataFrame(local), "fidelity": pd.DataFrame(fidelity),
    }


def save_explanations(results, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("global_shap", "cases", "local", "fidelity"):
        results[name].to_csv(directory / f"{name}.csv", index=False)


def plot_global(results, n=12):
    import matplotlib.pyplot as plt

    data = results["global_shap"].head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(data) + 1.6), layout="constrained")
    ax.barh(data.feature.map(_feature_label), data.mean_abs_shap, color="#08675e")
    ax.set(title=f"Что влияет на прогноз · {int(data.n.iloc[0])} ДТП за 2024 год",
           xlabel="Средний абсолютный SHAP-вклад в логарифм шансов тяжёлого исхода")
    return fig


def plot_cases(results, n=5):
    """SHAP и точные эффекты логита в лог-шансах, LIME отдельно в вероятности."""
    import matplotlib.pyplot as plt

    cases, local = results["cases"], results["local"]
    fig, axes = plt.subplots(len(cases), 2, figsize=(15, len(cases) * 3.4),
                             layout="constrained", squeeze=False)
    for i, case in enumerate(cases.itertuples()):
        detail = local[local.case_id == case.case_id]
        effects = ["shap_logodds", "logit_contribution"]
        important = detail.loc[detail[effects].abs().max(axis=1).nlargest(n).index].iloc[::-1]
        ax, lime_ax = axes[i]
        positions = np.arange(len(important))
        ax.barh(positions + .18, important.shap_logodds, height=.33, color="#08675e", label="CatBoost SHAP")
        ax.barh(positions - .18, important.logit_contribution, height=.33, color="#bd714a", label="Логит L2")
        ax.set_yticks(positions, important.feature.map(_feature_label))
        ax.set(title=f"{case.example}\nCatBoost {case.p_catboost:.1%} · логит {case.p_logit:.1%}",
               xlabel="Вклад в логарифм шансов")
        if i == 0:
            ax.legend(fontsize=8)
        terms = detail.dropna(subset=["lime_weight"])
        top = terms.loc[terms.lime_weight.abs().nlargest(n).index].iloc[::-1]
        labels = [_feature_label(r.feature) + " " + _condition_label(r.feature, r.lime_condition)
                  for r in top.itertuples()]
        lime_ax.barh(labels, 100 * top.lime_weight,
                     color=np.where(top.lime_weight > 0, "#08675e", "#bd714a"))
        explained = results["fidelity"].set_index("case_id").loc[case.case_id]
        lime_ax.set(title=f"LIME · выход линейного приближения {_decimal(explained.lime_at_case, 4)}\n"
                    f"Локальный проверочный R² = {explained.r2_holdout:.2f}", xlabel="Вес условия, п. п.")
        for a in (ax, lime_ax):
            a.axvline(0, color="0.35", lw=.7)
    return fig


def summarize(results):
    ranking = results["global_shap"]
    top = ", ".join(ranking.feature.head(3).map(_feature_label))
    lines = [f"На случайной выборке из {int(ranking.n.iloc[0])} ДТП 2024 года наибольшие "
             f"средние абсолютные вклады в прогноз CatBoost дали {top}."]
    fidelity = results["fidelity"]
    worst = fidelity.loc[fidelity.abs_error.idxmax()]
    large = fidelity.abs_error > 0.10
    lines.append(
        f"В {large.sum()} из {len(fidelity)} разобранных ДТП выход линейного приближения LIME отличается "
        f"от вероятности CatBoost больше чем на 10 п. п. Наибольшее расхождение — "
        f"{_decimal(100 * worst.abs_error)} п. п. для случая «{worst.example}» "
        f"({worst.case_id}). CatBoost дал {_decimal(100 * worst.p_catboost)}%, "
        f"LIME — {_decimal(100 * worst.lime_at_case)}%. "
        + ("Для таких отдельных прогнозов количественные вклады лучше читать по точному разложению SHAP."
           if large.any() else "На выбранных случаях приближение уловило уровень риска с указанной точностью.")
    )
    for case in results["cases"].itertuples():
        effects = results["local"].query("case_id == @case.case_id").set_index("feature")
        diagnostics = results["fidelity"].set_index("case_id").loc[case.case_id]
        shap_name = effects.shap_logodds.abs().idxmax()
        logit_name = effects.logit_contribution.abs().idxmax()
        lime_name = effects.lime_weight.abs().idxmax()
        tree_top = effects.at[shap_name, "shap_logodds"]
        linear_same = effects.at[shap_name, "logit_contribution"]
        if np.isclose(linear_same, 0, atol=1e-6):
            comparison = "Вклад этого признака в прогноз логита близок к нулю."
        elif np.sign(tree_top) == np.sign(linear_same):
            comparison = f"У логита этот признак действует в ту же сторону ({linear_same:+.2f})."
        else:
            comparison = f"У логита этот признак действует в противоположную сторону ({linear_same:+.2f})."
        lines.append(
            f"{case.example} ({case.case_id}). CatBoost дал {case.p_catboost:.1%}, логит "
            f"{case.p_logit:.1%}. Самый большой по модулю вклад в логарифм шансов у CatBoost — "
            f"«{_feature_label(shap_name)}» при значении {_shown(effects.at[shap_name, 'value'])} "
            f"({effects.at[shap_name, 'shap_logodds']:+.2f}), у логита — "
            f"«{_feature_label(logit_name)}» при значении {_shown(effects.at[logit_name, 'value'])} "
            f"({effects.at[logit_name, 'logit_contribution']:+.2f}). {comparison} В локальной "
            f"модели LIME наибольший вес у условия «{_feature_label(lime_name)} "
            f"{_condition_label(lime_name, effects.at[lime_name, 'lime_condition'])}» "
            f"({100 * effects.at[lime_name, 'lime_weight']:+.1f} п. п.). Ошибка приближения "
            f"в точке {_decimal(100 * diagnostics.abs_error)} п. п., проверочный R² {_decimal(diagnostics.r2_holdout)}."
        )
        if not 0 <= diagnostics.lime_at_case <= 1:
            lines[-1] += (f" Линейное приближение дало {_decimal(diagnostics.lime_at_case, 4)}. "
                          "При расчёте ошибки сохраняем исходное значение, включая выход за интервал [0, 1].")
        if diagnostics.r2_holdout <= 0:
            lines[-1] += (" Для этих соседей постоянный прогноз по их среднему воспроизводит "
                          "ответы CatBoost как минимум так же хорошо. Веса LIME здесь ненадёжны.")
    return "\n\n".join(lines)
