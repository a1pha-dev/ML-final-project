"""Независимое воспроизведение логита из EDA на проверке 2024 года."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from stage4_data import DEFAULT_DATA, checkpoint_features


ROADS = ["speed_limit", "urban_or_rural_area", "first_road_class", "road_type"]
CALENDAR = ["месяц", "день", "час"]
UNKNOWN = {"speed_limit": [-1, 99], "urban_or_rural_area": [-1, 3],
           "first_road_class": [-1], "road_type": [-1, 9]}
NAMES = {"speed_limit": "лимит, миль/ч", "urban_or_rural_area": "местность",
         "first_road_class": "класс дороги", "road_type": "тип дороги",
         "день": "день недели (0 = пн)", "месяц": "месяц", "час": "час"}
REPORTED_BRIER = 0.182873
MODEL = "Логит EDA"
DIMENSIONS = {"lighting": "Освещение", "known": "Сведения о ТС"}


def _features(events):
    # Семь категориальных столбцов в порядке ячейки «Бейзлайн» из 01_eda_road_collisions.
    data = events[ROADS].replace(UNKNOWN, np.nan).copy()
    data["месяц"] = events.date.dt.month
    data["день"] = events.date.dt.day_of_week
    data["час"] = pd.to_datetime(events.time, format="%H:%M").dt.hour
    return data[CALENDAR + ROADS].astype("Int64").astype("string").fillna("нет сведений")


def _examples(model, train, valid, outcomes):
    # Для one-hot-кодирования логит аддитивен. Центрируем коэффициент каждого
    # поля по распределению его категорий в обучении, не используя исход ДТП.
    encoder, fitted = model.steps[0][1], model.steps[1][1]
    coefficients, means = {}, {}
    start = 0
    for name, levels in zip(train.columns, encoder.categories_):
        coeff = pd.Series(fitted.coef_[0, start:start + len(levels)], index=levels)
        start += len(levels)
        coefficients[name] = coeff
        frequency = train[name].value_counts(normalize=True).reindex(levels, fill_value=0)
        means[name] = float(frequency @ coeff)
    base = float(fitted.intercept_[0] + sum(means.values()))
    examples = []
    for y, label in [(1, "Недооценка"), (0, "Переоценка")]:
        group = outcomes.loc[outcomes.y.eq(y)].sort_index()
        key = group.p.idxmin() if y else group.p.idxmax()
        obs, features = group.loc[key], valid.loc[key]
        effects = {col: float(coefficients[col].get(value, 0.) - means[col])
                   for col, value in features.items()}
        if not np.isclose(expit(base + sum(effects.values())), obs.p):
            raise ValueError(f"Вклады не восстанавливают прогноз для {key}")
        top = sorted(effects, key=lambda col: abs(effects[col]), reverse=True)
        examples.append(dict(
            collision_index=key, date=obs.date.strftime("%Y-%m-%d"), model=MODEL,
            case=label, severity_code=int(obs.collision_severity), y=y,
            p_eda=obs.p, brier_loss=(obs.p - y) ** 2, lighting=obs.lighting,
            known=obs.known, mean_train_logit=base,
            road_and_time=", ".join(f"{NAMES[c]}={features[c]}" for c in features.index),
            top_contributions="; ".join(
                f"{NAMES[c]}={features[c]} ({effects[c]:+.3f})" for c in top[:3]
            ),
        ))
    return pd.DataFrame(examples)


def _scene_groups(events, folder, years, schema):
    labels = pd.DataFrame(index=events.index)
    labels["lighting"] = np.select(
        [events.light_conditions.eq(1), events.light_conditions.isin([4, 5, 6, 7])],
        ["Световой день", "Темнота"], default="Неизвестно",
    )

    man, impact = schema.MAN, "first_point_of_impact"
    v = schema.read_period(folder, "vehicle", [schema.KEY, "collision_year", man, man + "_historic", impact], max(years))
    v = v.loc[v.collision_year.isin(years)]
    marks = pd.DataFrame({
        "man": schema.norm(v[man], man).notna() | schema.norm(v[man + "_historic"], man + "_historic").notna(),
        "impact": schema.norm(v[impact], impact).notna(),
    }).groupby(v[schema.KEY]).any()
    if not marks.index.isin(events.index).all() or not events.index.isin(marks.index).all():
        raise ValueError("Наборы ДТП и транспортных средств различаются")
    present = marks.loc[events.index]
    labels["known"] = np.select(
        [present.man & present.impact, present.man, present.impact],
        ["Оба поля", "Только манёвр", "Только место удара"], default="Оба неизвестны",
    )
    return labels


def run_observed(data_dir=None):
    """Вернуть таблицу Brier/AP/калибровки и две ошибки EDA только за 2024 год."""
    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA
    schema = checkpoint_features()
    cols = [schema.KEY, "collision_year", "date", "time", "collision_severity", "light_conditions", *ROADS]
    # read_period сначала читает только год и отбрасывает строки 2025-го до чтения меток.
    events = schema.read_period(folder, "collision", cols, 2024).set_index(schema.KEY)
    if not events.index.is_unique or not events.collision_severity.isin([1, 2, 3]).all():
        raise ValueError("Повторный ID ДТП или неизвестная метка тяжести")
    events["date"] = pd.to_datetime(events.date, format="%d/%m/%Y")
    valid = events.collision_year.eq(2024)
    if set(events.collision_year.unique()) != {2021, 2022, 2023, 2024}:
        raise ValueError("Для воспроизведения нужны данные 2021–2024 годов")
    x = _features(events)
    y = events.collision_severity.isin([1, 2]).astype(int)
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=400, tol=1e-6))
    model.fit(x.loc[~valid], y.loc[~valid])
    outcomes = events.loc[valid, ["date", "light_conditions", "collision_severity"]].copy()
    outcomes["y"] = y.loc[valid]
    outcomes["p"] = model.predict_proba(x.loc[valid])[:, 1]
    outcomes = outcomes.join(_scene_groups(outcomes, folder, [2024], schema))
    slices = [("Все", "Все ДТП", outcomes)]
    for col, dimension in DIMENSIONS.items():
        slices.extend((dimension, name, part) for name, part in outcomes.groupby(col))
    rows = []
    for dim, name, part in slices:
        rows.append(dict(
            year=2024, model=MODEL, dimension=dim, group=name, n=len(part),
            positives=int(part.y.sum()), prevalence=part.y.mean(), mean_probability=part.p.mean(),
            brier=((part.y - part.p) ** 2).mean(), ap=average_precision_score(part.y, part.p),
        ))
    return pd.DataFrame(rows), _examples(model, x.loc[~valid], x.loc[valid], outcomes)


def observed_feature_shift(data_dir=None):
    """Посчитать доли групп 2024/2025 по признакам. Столбцы исходов не загружаются."""
    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA
    schema = checkpoint_features()
    years = (2024, 2025)
    columns = [schema.KEY, "collision_year", "light_conditions"]
    events = schema.read_period(folder, "collision", columns, max(years)).set_index(schema.KEY)
    events = events.loc[events.collision_year.isin(years)]
    if not events.index.is_unique or set(events.collision_year.unique()) != set(years):
        raise ValueError("Для сравнения нужны уникальные карточки за 2024 и 2025 годы")
    groups = _scene_groups(events, folder, years, schema)
    totals = events.collision_year.value_counts().loc[list(years)]
    rows = []
    for col, dimension in DIMENSIONS.items():
        counts = pd.crosstab(groups[col], events.collision_year).reindex(columns=years)
        for group, row in counts.iterrows():
            before, after = row / totals
            rows.append(dict(
                dimension=dimension, group=group, year_from=years[0], year_to=years[1],
                n_from=int(row.iloc[0]), n_to=int(row.iloc[1]),
                total_from=int(totals.iloc[0]), total_to=int(totals.iloc[1]),
                share_from=before, share_to=after, delta_pp=100 * (after - before),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    groups, mistakes = run_observed()
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    groups.to_csv(out / "validation_observed.csv", index=False)
    mistakes.to_csv(out / "validation_observed_errors.csv", index=False)
    shift = observed_feature_shift()
    shift.to_csv(out / "observed_feature_shift.csv", index=False)
    print(shift.to_string(index=False))
    print(groups.to_string(index=False))
    print(f"Разность с опубликованным Brier {REPORTED_BRIER:.6f}: {groups.iloc[0].brier - REPORTED_BRIER:+.8f}")
    print(mistakes.to_string(index=False))
