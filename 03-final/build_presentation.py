"""Rebuild the PDF defense deck from the archived study and the final notebook's CSVs."""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sqlite3
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
NAVY, TEAL, MUTED, RED, PALE = "#153135", "#08675e", "#4c6564", "#9d432e", "#c5d7d4"
TEAM = "В. А. Алексеев, Д. О. Шишин, К. Е. Черняев, Е. О. Иванов"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": NAVY})


def number(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", ",")


def percent(value):
    return number(100 * float(value), 1) + " %"


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def archived_results():
    db = PROJECT / "02-modeling-submission/collision_severity_optuna.db"
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
        raw = conn.execute("SELECT value_json FROM study_user_attributes WHERE key='results'").fetchone()
    return json.loads(raw[0])


def report_chart(stage, snippet):
    notebook = next((PROJECT / stage).glob("*.ipynb"))
    for cell in json.loads(notebook.read_bytes())["cells"]:
        if snippet in "".join(cell["source"]):
            for output in cell.get("outputs", []):
                content = output.get("data", {}).get("image/png")
                if content:
                    return plt.imread(io.BytesIO(base64.b64decode(content)), format="png")
    raise ValueError(f"В ноутбуке {notebook.name} отсутствует рисунок {snippet}")


def put(fig, x, y, value, size=21, *, color=NAVY, weight="normal", align="left"):
    return fig.text(x, y, str(value), fontsize=size, color=color, ha=align, va="top",
                    fontweight=weight, linespacing=1.28)


def rule(fig, x1, x2, y):
    fig.add_artist(Line2D([x1, x2], [y, y], transform=fig.transFigure, color=PALE, linewidth=1))


def body(text, width):
    return textwrap.fill(text, width=width, break_long_words=False, break_on_hyphens=False)


def page(number_, title, sub, source):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    put(fig, .055, .92, title, 34, weight="bold")
    put(fig, .057, .816, sub, 19, color=MUTED)
    put(fig, .057, .06, source, 11, color=MUTED)
    put(fig, .948, .06, number_, 12, color=MUTED, align="right")
    return fig


def exhibit(fig, rect, picture):
    ax = fig.add_axes(rect)
    ax.imshow(picture)
    ax.axis("off")


def caption(fig, x, y, heading, content, width=38):
    put(fig, x, y, heading, 24, weight="bold", color=TEAL)
    put(fig, x, y-.075, body(content, width), 19)


def table(fig, headers, rows, xs, start=.68, gap=.079, numeric=None, bold_row=None):
    """First column left aligned. Numeric columns share their right edge."""
    if numeric is None:
        numeric = set(range(1, len(xs)))
    for i, (x, label) in enumerate(zip(xs, headers)):
        put(fig, x, start, label, 16, weight="bold", color=MUTED,
            align="right" if i in numeric else "left")
    rule(fig, xs[0], .943, start-.055)
    for j, values in enumerate(rows):
        for i, (x, label) in enumerate(zip(xs, values)):
            put(fig, x, start-(j+1)*gap, label, 19,
                weight="bold" if j == bold_row else "normal",
                color=TEAL if j == bold_row else NAVY, align="right" if i in numeric else "left")


def cover():
    fig = plt.figure(figsize=(16, 9), facecolor=NAVY)
    put(fig, .063, .89, "Центральный университет", 20, color="#a6d7ce")
    put(fig, .061, .663, "Тяжесть ДТП\nпри первом сообщении", 53, weight="bold", color="white")
    put(fig, .064, .39, "Прогноз вероятности тяжёлой травмы или гибели человека\nпо данным полиции Великобритании", 24, color="white")
    put(fig, .065, .135, TEAM, 18, color="white")
    put(fig, .065, .077, "Декабрь 2026", 14, color="#a6d7ce")
    return fig


def eda():
    fig = page(2, "Что известно о тяжести ДТП", "STATS19 охватывает 513 801 зарегистрированное ДТП с пострадавшими за 2021–2025 годы",
               "DfT, STATS19. Отчёт по EDA, разделы «Задача и выборка» и «Тяжесть ДТП».")
    exhibit(fig, [.043, .225, .595, .49], report_chart("01-eda", '"speed-and-hour"'))
    caption(fig, .668, .676, "31,38 %", "Тяжёлые или смертельные исходы за городом в темноте. В городе днём их доля составила 19,62 %.", 32)
    caption(fig, .668, .384, "Что прогнозируем", "Для уже случившегося ДТП оцениваем риск тяжёлого исхода хотя бы для одного человека.", 32)
    put(fig, .058, .166, "Наблюдения за 2021–2023 годы. Пунктир показывает среднюю долю.", 16, color=MUTED)
    return fig


def design():
    fig = page(3, "Как проверяли прогноз", "Brier равен средней квадратичной ошибке вероятности. Меньшее значение лучше",
               "Отчёт по EDA, таблица экспериментов с аномалиями. Отчёт по выбору модели, схема временных разбиений.")
    rows = [("2022-II и 2023-I", "Подбор признаков и параметров на двух временных фолдах"),
            ("2023-II", "Выбор модели по Brier на 53 188 ДТП"),
            ("2024", "Проверка выбранной модели на следующем году, 100 927 ДТП"),
            ("2025", "Отложенный тест на 101 525 ДТП")]
    for j, (year, desc) in enumerate(rows):
        y = .68-j*.095
        put(fig, .058, y, year, 22, color=TEAL, weight="bold")
        put(fig, .306, y, desc, 21)
    rule(fig, .058, .943, .315)
    put(fig, .058, .26, "Аномалии сохранили", 22, weight="bold")
    put(fig, .306, .26, "После удаления наблюдений по Тьюки Brier логита вырос с 0,18287\nдо 0,18415. Под фильтр попадали дороги с лимитом 60 и 70 миль/ч.", 19)
    return fig


def comparison(archive):
    frozen = archive["frozen"]
    models = [("Константа", "Постоянная вероятность"), ("Логит EDA", "Логит по времени и дороге"),
              ("Логит L2, все", "Логит L2, все признаки"), ("Случайный лес, все", "Случайный лес"),
              ("CatBoost, все поля", "CatBoost до настройки"), (frozen["winner"], "CatBoost с калибровкой")]
    fig = page(4, "CatBoost дал наименьший Brier", "Результаты этапа выбора модели. Внутри каждого периода набор ДТП одинаков",
               "Отчёт по выбору модели, таблица «Сравнение моделей на одинаковых ДТП». AP выше при лучшем ранжировании.")
    values = []
    for key, label in models:
        current = archive["validation"][key]
        values.append([label, number(frozen["selection"][key]["Brier"]), number(current["Brier"]), number(current["AP"])])
    table(fig, ["Модель", "Brier 2023-II", "Brier 2024", "AP 2024"], values,
          [.058, .601, .777, .942], start=.692, gap=.072, bold_row=len(models)-1)
    put(fig, .058, .155, "222 признака, 350 деревьев глубины 7. Параметры выбрали по ранним фолдам.", 18, color=MUTED)
    return fig


def feature_name(row):
    # DfT STATS20 (2024), section 2.16: first point of impact, code 2 = back.
    labels = {
        "first_point_of_impact=2.0": "Первый удар в заднюю часть ТС",
        "district": "Административный район",
        "police_area_map": "Территория полиции по карте",
        "speed_if_motorbike": "Лимит скорости при участии мотоцикла",
        "motorbike/ahead": "Мотоцикл двигался прямо",
    }
    return labels.get(row["feature"], (row.get("label") or row["feature"]).replace(" · ", ", "))


def fields(archive, global_shap):
    if global_shap:
        top = sorted(global_shap, key=lambda x: float(x["mean_abs_shap"]), reverse=True)[:5]
        pairs = [(feature_name(r), float(r["mean_abs_shap"])) for r in top]
        title = "Какие признаки влияют на прогноз CatBoost"
        size = f"{int(top[0]['n']):,}".replace(",", " ") if "n" in top[0] else None
        sample = f"случайной выборке из {size} ДТП" if size else "выборке ДТП"
        sub = f"Пять наибольших средних абсолютных SHAP-вкладов на {sample} 2024 года"
        unit, source = "Средний |SHAP|, логарифм шансов", "Финальный ноутбук, глобальные SHAP-вклады CatBoost. Код места удара расшифрован по DfT STATS20, раздел 2.16."
        comment = "Величина показывает, насколько в среднем меняется оценка в логарифмах шансов. Знак вклада зависит от конкретного ДТП."
    else:
        labels = {"vehicle.vehicle_type": "Тип транспорта", "vehicle.first_point_of_impact": "Место первого удара",
                  "collision.coordinates": "Координаты", "collision.speed_limit": "Ограничение скорости"}
        results = archive["audit"]["permutation"]
        pairs = [(name, np.mean([np.mean(fold[key]) for fold in results])) for key, name in labels.items()]
        title, sub = "Модель особенно чувствительна к типу транспорта", "Поля перемешивали на двух проверочных полугодиях, пересчитывая зависимые признаки"
        unit, source = "Средний рост Brier", "Отчёт по выбору модели, таблица «Наибольший рост Brier при перестановке значений исходных полей»."
        comment = "Если перемешать тип транспорта между ДТП, ошибка растёт сильнее всего. Следом идут место первого удара и координаты."
    fig = page(5, title, sub, source)
    for i, (name, value) in enumerate(pairs):
        y = .675-i*.095
        label = name.replace("_", " ")
        put(fig, .058, y, body(label, 36), 17 if len(label)>32 else 19)
        width = .183*value/max(v for _, v in pairs)
        fig.add_artist(Line2D([.432, .432+width], [y-.018]*2, transform=fig.transFigure, color=TEAL, linewidth=11, solid_capstyle="butt"))
        put(fig, .693, y, number(value, 4), 18, align="right", color=TEAL)
    put(fig, .058, .155, unit, 16, color=MUTED)
    caption(fig, .735, .678, "Как читать", comment, 24)
    return fig


def examples(cases, local, fidelity, observed):
    if not cases:
        fig = page(6, "Две ошибки базового логита", "Среди ДТП 2024 года взяли наименьший прогноз при тяжёлом исходе и наибольший при лёгком",
                   "STATS19, 2024. Вклады логистической регрессии по календарю, времени и дороге отсчитаны от среднего логита обучающей выборки.")
        ordered = sorted(observed, key=lambda r: int(r["y"]), reverse=True)
        if [int(r["y"]) for r in ordered] != [1, 0]:
            raise ValueError("Для слайда нужны оба примера из validation_observed_errors.csv")
        for x, row in zip((.06, .53), ordered):
            risk = number(100 * float(row["p_eda"]), 2) + " %"
            title = "Тяжёлый исход" if int(row["y"]) else "Лёгкий исход"
            put(fig, x, .69, title, 23, weight="bold")
            put(fig, x, .605, risk, 47, color=TEAL, weight="bold")
            put(fig, x, .473, "Прогноз тяжёлого исхода", 17, color=MUTED)
            put(fig, x, .395, "ДТП " + row["collision_index"] + "   /   " + row["date"], 17)
            rule(fig, x, x+.403, .332)
            for i, term in enumerate(row["top_contributions"].split("; ")[:2]):
                name, value = term.rsplit(" (", 1)
                if name == "тип дороги=нет сведений":
                    name = "Тип дороги неизвестен"
                elif name.startswith("лимит, миль/ч="):
                    name = "Лимит " + name.split("=")[1] + " миль/ч"
                elif name.startswith("час="):
                    name = f"Время {int(name.split('=')[1]):02}:00"
                effect = float(value.rstrip(")"))
                signed = ("+" if effect >= 0 else "−") + number(abs(effect), 3)
                put(fig, x, .284-.07*i, name, 18)
                put(fig, x+.403, .284-.07*i, signed, 18, color=TEAL, align="right")
        put(fig, .06, .13, "Знак вклада показывает направление изменения логарифма шансов тяжёлого исхода.", 16, color=MUTED)
        return fig
    fig = page(6, "Как модели ошиблись на двух ДТП 2024 года", "Сопоставляем прогнозы и сильнейшие по модулю вклады для двух крайних ошибок CatBoost",
               "Финальный ноутбук. Вклады SHAP и логита даны в логарифмах шансов, веса LIME в процентных пунктах. R² измерен на контрольных соседях.")
    selected = [next(x for x in cases if "Тяжёлое ДТП с низким" in x["example"]),
                next(x for x in cases if "Лёгкое ДТП с высоким" in x["example"])]
    for x, case in zip((.058, .52), selected):
        selected_rows = [r for r in local if r["case_id"] == case["case_id"]]
        fit = next(r for r in fidelity if r["case_id"] == case["case_id"])
        put(fig, x, .7, "Тяжёлый исход" if case == selected[0] else "Лёгкий исход", 24, weight="bold", color=TEAL)
        put(fig, x, .625, "CatBoost " + number(100*float(case["p_catboost"]), 2) + " %     Логит L2 " +
            number(100*float(case["p_logit"]), 2) + " %", 20)
        put(fig, x, .555, "ДТП " + str(case["case_id"]), 16, color=MUTED)
        rows = [("SHAP", "shap_logodds", "feature"), ("Логит", "logit_contribution", "feature"),
                ("LIME", "lime_weight", "lime_condition")]
        for j, (label, key, key_name) in enumerate(rows):
            ranked = [r for r in selected_rows if r[key] and np.isfinite(float(r[key]))]
            if ranked:
                most = max(ranked, key=lambda r: abs(float(r[key])))
                value = float(most[key])
                direction = "+" if value >= 0 else "−"
                feature = feature_name(most).replace("_", " ")
                if key == "lime_weight":
                    term = most[key_name]
                    if most["feature"].startswith("generic_make_model=") and term in ("= 0", "= 0.0"):
                        feature = "Марка " + most["feature"].split("=", 1)[1] + " отсутствует"
                    else:
                        feature += " " + term
                    weight = number(100 * abs(value), 1) + " п. п."
                else:
                    if most["feature"] == "speed_if_motorbike" and most.get("value"):
                        feature = "Мотоцикл, лимит " + number(most["value"], 0) + " миль/ч"
                    weight = number(abs(value), 2)
                put(fig, x, .469-.085*j, body(f"{label}  {direction}{weight}   {feature}", 46), 16)
        rule(fig, x, x+.405, .231)
        if "lime_at_case" in fit:
            put(fig, x, .208, "LIME в точке " + percent(fit["lime_at_case"]) +
                ", ошибка " + number(100*float(fit["abs_error"]), 1) + " п. п.", 16, weight="bold")
        put(fig, x, .138, f"Проверочный R² для LIME  {number(fit['r2_holdout'], 2)}", 15, color=MUTED)
    return fig


def groups(archive, slices, observed, feature_shift):
    have_test = any(int(r["year"]) == 2025 and r["model"] == "CatBoost" for r in slices)
    source = "Финальный ноутбук, метрики CatBoost по освещению за 2024 и 2025 годы." if have_test else "STATS19, 2024. Отчёт по выбору модели и воспроизведённые срезы базового логита."
    fig = page(7, "Где ошибка вероятности выше", "ДТП сравниваются внутри одного года. На Brier влияет и частота тяжёлых исходов в группе",
               source)
    both = [r for r in slices if r["model"] == "CatBoost" and r["dimension"] == "Освещение"]
    if any(int(r["year"]) == 2025 for r in both):
        values = []
        for name in ("Световой день", "Темнота"):
            by_year = {int(r["year"]): r for r in both if r["group"] == name}
            test = by_year[2025]
            values.append([name, number(by_year[2024]["brier"]), number(test["brier"]),
                           percent(test["prevalence"]), f"{int(test['n']):,}".replace(",", " ")])
        table(fig, ["Освещение", "Brier 2024", "Brier 2025", "Тяжёлые, 2025", "ДТП, 2025"],
              values, [.06,.43,.58,.77,.94], gap=.105)
        put(fig, .06, .36, "Как изменился состав ДТП с 2024 по 2025 год", 20, weight="bold")
        show_shift(fig, feature_shift)
    else:
        metrics = archive["subgroups"]
        by_name = {r["group"]: r for r in observed if r["dimension"] == "Освещение"}
        names = ["Световой день", "Темнота"]
        values = []
        for name in names:
            baseline = by_name[name]
            if int(baseline["n"]) != metrics[name]["n"]:
                raise ValueError(f"Разное число ДТП в сравниваемых группах: {name}")
            values.append([name, f"{int(baseline['n']):,}".replace(",", " "), percent(baseline["prevalence"]),
                           number(baseline["brier"]), number(metrics[name]["winner"])])
        table(fig, ["Освещение", "ДТП", "Тяжёлые исходы", "Brier логита EDA", "Brier CatBoost"],
              values, [.06,.34,.55,.762,.94], gap=.105)
        night = by_name["Темнота"]
        put(fig, .06, .353, "Средний прогноз логита в темноте", 23, weight="bold", color=TEAL)
        put(fig, .06, .263, f"{percent(night['mean_probability'])} при фактической доле тяжёлых исходов {percent(night['prevalence'])}.", 22)
        put(fig, .06, .158, "Ещё в шести карточках освещение неизвестно. В сравнение двух групп они не входят.", 16, color=MUTED)
    return fig


def show_shift(fig, feature_shift):
    shift = {r["group"]: r for r in feature_shift if r["year_from"] == "2024" and r["year_to"] == "2025"}
    for i, (key, label) in enumerate([("Темнота", "ДТП в темноте"), ("Оба поля", "Известны манёвр и место удара")]):
        row = shift[key]
        x = .06 + i*.477
        put(fig, x, .29, label, 17, color=MUTED)
        before, after = [number(100*float(row[col]), 2) for col in ("share_from", "share_to")]
        put(fig, x, .237, f"с {before} % до {after} %", 20)


def final_quality(archive, annual, feature_shift):
    winner = archive["frozen"]["winner"]
    rows = [r for r in annual if r["model"] == "CatBoost" and int(r["year"]) in (2024, 2025)]
    if not rows:
        stage3 = archive["validation"][winner]
        rows = [dict(year=2024, n=archive["n"], brier=stage3["Brier"], ap=stage3["AP"],
                     prevalence=archive["positive"]/archive["n"], mean_probability=stage3["mean_probability"])]
    have_test = any(int(r["year"]) == 2025 for r in rows)
    source = ("Повторное обучение с фиксированными настройками. Для проверки 2024 года использовали ДТП 2021–2023 годов, для теста 2025 года — ДТП 2021–2024 годов."
              if have_test else "STATS19 и отчёт по выбору модели. Доли входных признаков рассчитаны среди всех зарегистрированных ДТП соответствующего года.")
    fig = page(8, "Итоговая проверка на следующем году" if have_test else "Качество в 2024 году и сдвиг данных в 2025-м",
               "Brier оценивает точность вероятности, AP — порядок ДТП в рейтинге риска", source)
    data = [[r["year"], f"{int(r['n']):,}".replace(",", " "), number(r["brier"], 5), number(r["ap"]),
             percent(r["prevalence"]), percent(r["mean_probability"])] for r in sorted(rows, key=lambda a: int(a["year"]))]
    if not have_test:
        data.append(["2025", "101 525", "—", "—", "—", "—"])
    table(fig, ["Период", "ДТП", "Brier", "AP", "Тяжёлые исходы", "Средний прогноз"],
          data, [.06,.292,.433,.543,.742,.944], gap=.105, bold_row=int(have_test))
    if have_test:
        test = next(r for r in rows if int(r["year"]) == 2025)
        gap = 100 * (float(test["mean_probability"])-float(test["prevalence"]))
        direction = "выше" if gap>=0 else "ниже"
        text = f"В 2025 году средняя оценка {direction} фактической частоты на {number(abs(gap), 2)} п. п."
        put(fig, .06, .335, body(text, 77), 20, color=TEAL, weight="bold")
        if "large_underestimates" in test:
            missed, total = int(test["large_underestimates"]), int(test["positives"])
            counts = f"{missed:,} из {total:,}".replace(",", " ")
            put(fig, .06, .218, f"В {counts} тяжёлых ДТП модель оценила риск в 20 % или ниже.", 19)
    else:
        put(fig, .06, .36, "Изменение состава ДТП с 2024 по 2025 год", 20, weight="bold")
        show_shift(fig, feature_shift)
        put(fig, .06, .135, "Brier и AP на отложенном тесте 2025 года пока не рассчитаны.", 19, color=TEAL, weight="bold")
    return fig


def conclusion(annual):
    fig = page(9, "Выводы и границы применения", "Качество прогноза зависит от того, что действительно известно при первом сообщении",
               "Отчёты по EDA и выбору модели. Ограничения относятся к происхождению полей STATS19 и покрытию полицейской статистики.")
    test = {r["model"]: r for r in annual if int(r["year"]) == 2025}
    result = "В 2024 году относительное снижение Brier к логиту по времени и дороге составило 9,90 %."
    if {"CatBoost", "Логит L2"}.issubset(test):
        cb, l2 = test["CatBoost"], test["Логит L2"]
        result = (f"На тесте 2025 года Brier у CatBoost составил {number(cb['brier'], 4)}, "
                  f"у логита на тех же полях {number(l2['brier'], 4)}.")
    notes = [
        ("Результат", result),
        ("Доступность признаков", "Полиция заполняет итоговую карточку после события. Состав первого сообщения приходится восстанавливать приближённо."),
        ("Область применения", "Данные описывают зарегистрированные ДТП с пострадавшими. Для оценки риска самого ДТП нужен транспортный поток."),
        ("Дальнейшая проверка", "Сопоставить время поступления сведений с карточками вызовов и проверить качество на фактически доступных полях.")
    ]
    for j, (head, text) in enumerate(notes):
        y = .68-.13*j
        put(fig, .06, y, head, 20, color=TEAL, weight="bold")
        put(fig, .36, y, body(text, 62), 19)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE / "presentation.pdf")
    parser.add_argument("--preview-dir", type=Path, help="Дополнительно сохранить слайды в PNG.")
    args = parser.parse_args()
    archive = archived_results()
    expl = args.results / "explanations"
    annual = read_rows(args.results / "annual.csv")
    shift = read_rows(HERE / "results/observed_feature_shift.csv")
    figures = [
        cover(), eda(), design(), comparison(archive), fields(archive, read_rows(expl / "global_shap.csv")),
        examples(read_rows(expl / "cases.csv"), read_rows(expl / "local.csv"), read_rows(expl / "fidelity.csv"),
                 read_rows(HERE / "results/validation_observed_errors.csv")),
        groups(archive, read_rows(args.results / "slices.csv"), read_rows(HERE / "results/validation_observed.csv"), shift),
        final_quality(archive, annual, shift), conclusion(annual)
    ]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.preview_dir:
        args.preview_dir.mkdir(exist_ok=True, parents=True)
    with PdfPages(args.output, metadata={"Title":"Тяжесть ДТП при первом сообщении", "Author":TEAM}) as out:
        for i, figure in enumerate(figures, 1):
            out.savefig(figure)
            if args.preview_dir:
                figure.savefig(args.preview_dir / f"slide-{i:02}.png", dpi=90)
            plt.close(figure)


if __name__ == "__main__":
    main()
