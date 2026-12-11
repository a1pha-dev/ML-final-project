"""Качество вероятностного прогноза по периодам и группам ДТП."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


MODELS = {"CatBoost": "p_catboost", "Логит L2": "p_logit"}
DIMENSIONS = ["Освещение", "Тип ТС", "Сведения о ТС"]
GROUPS = {
    "Освещение": ["Световой день", "Темнота", "Неизвестно"],
    "Тип ТС": ["Велосипед", "Мотоцикл", "Оба типа", "Ни один не упомянут"],
    "Сведения о ТС": ["Оба поля", "Только манёвр", "Только место удара", "Оба неизвестны"],
}


def _prepare(predictions):
    frame = predictions.copy()
    if "collision_index" not in frame.columns and frame.index.name == "collision_index":
        frame = frame.reset_index()
    required = {
        "collision_index", "date", "y", "light_conditions", "bicycle", "motorbike",
        "manoeuvre_known", "impact_known", *MODELS.values(),
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"В таблице прогнозов отсутствуют колонки {sorted(missing)}")
    if frame.empty or frame.collision_index.isna().any() or frame.collision_index.duplicated().any():
        raise ValueError("Нужна непустая таблица с уникальным идентификатором каждого ДТП")
    frame["date"] = pd.to_datetime(frame.date, errors="raise")
    if frame.date.isna().any() or not frame.y.isin([0, 1]).all():
        raise ValueError("Для каждого ДТП должны быть известны дата и бинарный исход")
    for col in MODELS.values():
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
        if not frame[col].between(0, 1).all():
            raise ValueError(f"В {col} ожидаются вероятности от 0 до 1")
    flags = ["bicycle", "motorbike", "manoeuvre_known", "impact_known"]
    if not frame[flags].isin([0, 1]).all().all():
        raise ValueError("Флаги транспорта и известности полей должны быть заданы для каждого ДТП")
    bike, moto, manoeuvre, impact = (frame[col].astype(bool) for col in flags)
    light = pd.to_numeric(frame.light_conditions, errors="coerce")
    frame["Освещение"] = np.select(
        [light.eq(1).fillna(False).to_numpy(bool), light.isin([4, 5, 6, 7]).to_numpy(bool)],
        GROUPS["Освещение"][:2], default="Неизвестно",
    )
    frame["Тип ТС"] = np.select(
        [bike & ~moto, moto & ~bike, bike & moto], GROUPS["Тип ТС"][:3], default="Ни один не упомянут",
    )
    frame["Сведения о ТС"] = np.select(
        [manoeuvre & impact, manoeuvre & ~impact, ~manoeuvre & impact],
        GROUPS["Сведения о ТС"][:3], default="Оба неизвестны",
    )
    frame["year"] = frame.date.dt.year
    frame["month"] = frame.date.dt.month
    frame["y"] = frame.y.astype(int)
    return frame


def _scores(part):
    y = part.y.to_numpy()
    rate = float(y.mean())
    for name, col in MODELS.items():
        p = part[col].to_numpy()
        yield {
            "model": name, "n": len(y), "positives": int(y.sum()), "prevalence": rate,
            "mean_probability": float(p.mean()), "brier": float(np.mean((p - y) ** 2)),
            # На одноклассовом срезе качество ранжирования сравнить нельзя.
            "ap": float(average_precision_score(y, p)) if 0 < rate < 1 else np.nan,
            "calibration_gap": float(p.mean() - rate),
            "large_underestimates": int(((y == 1) & (p <= 0.2)).sum()),
            "large_overestimates": int(((y == 0) & (p >= 0.8)).sum()),
        }


def _shift(slices, annual):
    """Изменения долей групп в потоке ДТП в процентных пунктах."""
    columns = ["dimension", "group", "year_from", "year_to", "share_from", "share_to", "delta_pp"]
    n_year = annual.loc[annual.model.eq("CatBoost")].set_index("year").n
    counts = slices.loc[slices.model.eq("CatBoost")].set_index(["year", "dimension", "group"]).n
    years = sorted(n_year.index)
    rows = []
    for before, after in zip(years, years[1:]):
        for dim, groups in GROUPS.items():
            for group in groups:
                old = counts.get((before, dim, group), 0) / n_year[before]
                new = counts.get((after, dim, group), 0) / n_year[after]
                rows.append([dim, group, before, after, old, new, 100 * (new - old)])
    return pd.DataFrame(rows, columns=columns)


def _paired_brier(part):
    """Парный бутстрэп по календарным дням, с числом ДТП дня в качестве веса."""
    loss_difference = (part.p_catboost - part.y) ** 2 - (part.p_logit - part.y) ** 2
    days = loss_difference.groupby(part.date.dt.normalize()).agg(["sum", "count"])
    ix = np.random.default_rng(42).integers(len(days), size=(2000, len(days)))
    draws = days["sum"].to_numpy()[ix].sum(axis=1) / days["count"].to_numpy()[ix].sum(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {"days": len(days), "n": len(part), "brier_difference": loss_difference.mean(),
            "ci_low": lower, "ci_high": upper}


def evaluate(predictions):
    """Одна строка на ДТП. Метрики и доли — в диапазоне 0–1, delta_pp — в п. п.

    Категории внутри измерения взаимоисключающие. Поле известно для ДТП, если
    таковым оно помечено хотя бы у одного ТС. Границы интервалов калибровки и
    крупных ошибок заданы заранее и одинаковы для всех периодов.
    """
    frame = _prepare(predictions)
    annual, slices, monthly, calibration, errors, paired = [], [], [], [], [], []
    for year, part in frame.groupby("year", sort=True):
        annual.extend(dict(year=year, **score) for score in _scores(part))
        paired.append(dict(year=year, **_paired_brier(part)))
        for month, month_frame in part.groupby("month", sort=True):
            monthly.extend(dict(year=year, month=month, **score) for score in _scores(month_frame))
        for dim in DIMENSIONS:
            for group, group_frame in part.groupby(dim, sort=True):
                slices.extend(
                    dict(year=year, dimension=dim, group=group, **score)
                    for score in _scores(group_frame)
                )
        for model, col in MODELS.items():
            # [0, .1), [.1, .2), ... [.9, 1]; один и тот же интервал во все годы.
            bins = np.minimum(np.floor(part[col] * 10).astype(int), 9)
            for bucket, band in part.groupby(bins, sort=True):
                calibration.append(dict(
                    year=year, model=model, bin=int(bucket), lower=bucket / 10,
                    upper=(bucket + 1) / 10, n=len(band),
                    mean_probability=band[col].mean(), prevalence=band.y.mean(),
                ))
        for outcome, label in [(1, "Недооценка"), (0, "Переоценка")]:
            candidates = part.loc[part.y.eq(outcome)].sort_values(
                ["p_catboost", "collision_index"], ascending=[bool(outcome), True]
            ).head(3).copy()
            candidates["error_type"] = label
            candidates["brier_loss"] = (candidates["p_catboost"] - outcome) ** 2
            errors.append(candidates[[
                "year", "error_type", "collision_index", "date", "y", "p_catboost",
                "p_logit", "brier_loss", *DIMENSIONS,
            ]])
    annual, slices = pd.DataFrame(annual), pd.DataFrame(slices)
    return {
        "annual": annual, "slices": slices, "monthly": pd.DataFrame(monthly),
        "calibration": pd.DataFrame(calibration), "shift": _shift(slices, annual),
        "errors": pd.concat(errors, ignore_index=True), "paired_brier": pd.DataFrame(paired),
    }


def plot_evaluation(tables):
    """Калибровка, Brier по месяцам и освещению, структура потока по годам."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_cal, ax_time, ax_light, ax_share = axes.flat
    ax_cal.plot([0, 1], [0, 1], ls="--", color="0.7", lw=1, label="Идеальная калибровка")
    colors = ["#08675e", "#a5482e", "#455994"]
    annual = tables["annual"]
    years = sorted(annual.year.unique())
    for ix, year in enumerate(years):
        color = colors[ix % len(colors)]
        for model, style in [("CatBoost", "-"), ("Логит L2", ":")]:
            cal = tables["calibration"]
            cal = cal.loc[cal.year.eq(year) & cal.model.eq(model)]
            ax_cal.plot(cal.mean_probability, cal.prevalence, linestyle=style, color=color,
                        marker=".", label=f"{model}, {year}")
        monthly = tables["monthly"]
        monthly = monthly.loc[monthly.year.eq(year) & monthly.model.eq("CatBoost")]
        ax_time.plot(monthly.month, monthly.brier, "o-", color=color, ms=4, label=str(year))
        slices = tables["slices"]
        year_slices = slices.loc[slices.year.eq(year) & slices.model.eq("CatBoost")]
        for ax, dim, metric in [(ax_light, "Освещение", "brier"), (ax_share, "Сведения о ТС", "n")]:
            values = year_slices.loc[year_slices.dimension.eq(dim)].set_index("group")[metric]
            values = values.reindex(GROUPS[dim])
            if metric == "n":
                values = values.fillna(0) / values.sum()
            positions = np.arange(len(values))
            offset = (ix - (len(years) - 1) / 2) * 0.1
            ax.plot(positions + offset, values, "o", color=color, ms=6, label=str(year))
            ax.set_xticks(positions, labels=values.index, rotation=10)
    ax_cal.set(xlabel="Средний прогноз в интервале", ylabel="Доля тяжёлых ДТП",
               title="Калибровка вероятностей", xlim=(0, 1), ylim=(0, 1))
    ax_time.set(xlabel="Месяц", ylabel="Brier", title="Ошибка CatBoost по месяцам",
                xticks=np.arange(1, 13))
    ax_light.set(ylabel="Brier", title="Ошибка CatBoost по освещению")
    ax_share.set(ylabel="Доля всех ДТП года", title="Известность манёвра и места удара")
    for ax in axes.flat:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.15)
    return fig


def summarize(tables):
    """Короткие выводы на основе фактически переданных прогнозов."""
    notes = []
    annual = tables["annual"]
    cat = annual.loc[annual.model.eq("CatBoost")].set_index("year").sort_index()
    logit = annual.loc[annual.model.eq("Логит L2")].set_index("year")
    for year, row in cat.iterrows():
        notes.append(
            f"{year}: {int(row.n):,} ДТП. Brier CatBoost {row.brier:.6f}, логита L2 "
            f"{logit.loc[year, 'brier']:.6f}. Доля тяжёлых исходов {row.prevalence:.2%}, "
            f"средний риск CatBoost {row.mean_probability:.2%}."
        )
        if pd.notna(row.ap):
            notes.append(
                f"В {year} AP CatBoost составляет {row.ap:.4f}, логита L2 "
                f"{logit.loc[year, 'ap']:.4f}. Ориентир для случайного ранжирования — "
                f"доля тяжёлых ДТП {row.prevalence:.4f}."
            )
        notes.append(
            f"В {year} году CatBoost оценил риск в 20% или ниже для "
            f"{int(row.large_underestimates)} из {int(row.positives)} тяжёлых ДТП. "
            f"Оценку 80% или выше получили {int(row.large_overestimates)} "
            f"из {int(row.n - row.positives)} лёгких ДТП."
        )
        slices = tables["slices"]
        light = slices.loc[
            (slices.year == year) & (slices.model == "CatBoost") & (slices.dimension == "Освещение")
        ].set_index("group")
        if {"Световой день", "Темнота"}.issubset(light.index):
            day, night = light.loc["Световой день"], light.loc["Темнота"]
            notes.append(
                f"В {year} Brier днём {day.brier:.4f}, в темноте {night.brier:.4f}. "
                f"Доля тяжёлых исходов в этих группах {day.prevalence:.1%} и {night.prevalence:.1%}."
            )
    shift = tables["shift"]
    for (before, after), group in shift.groupby(["year_from", "year_to"]):
        top = group.loc[group.delta_pp.abs().idxmax()]
        notes.append(
            f"{before} → {after}: наибольшее изменение доли среди проверенных групп — "
            f"«{top['group']}» ({top['dimension']}), "
            f"{top.share_from:.1%} → {top.share_to:.1%}, {top.delta_pp:+.2f} п. п. "
            "Состав ДТП, частота исходов и обучающий период моделей могут меняться одновременно."
        )
    return notes
