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
    fig = page(4, "CatBoost дал наименьший Brier", "Модели сравнивали на одних и тех же ДТП внутри каждого периода",
               "Отчёт по выбору модели, таблица «Сравнение моделей на одинаковых ДТП». AP выше при лучшем ранжировании.")
    values = []
    for key, label in models:
        current = archive["validation"][key]
        values.append([label, number(frozen["selection"][key]["Brier"]), number(current["Brier"]), number(current["AP"])])
    table(fig, ["Модель", "Brier 2023-II", "Brier 2024", "AP 2024"], values,
          [.058, .601, .777, .942], start=.692, gap=.072, bold_row=len(models)-1)
    put(fig, .058, .155, "222 признака, 350 деревьев глубины 7. Параметры выбрали по ранним фолдам.", 18, color=MUTED)
    return fig


def fields(archive, global_shap):
    if global_shap:
        top = sorted(global_shap, key=lambda x: float(x["mean_abs_shap"]), reverse=True)[:5]
        pairs = [(r["feature"], float(r["mean_abs_shap"])) for r in top]
        title, sub = "Какие признаки двигают прогноз CatBoost", "Пять крупнейших средних абсолютных SHAP-вкладов на выборке ДТП 2024 года"
        unit, source = "Средний |SHAP|, логарифм шансов", "Финальный ноутбук, глобальные SHAP-вклады откалиброванной модели."
        comment = "Большая величина означает заметный вклад в прогноз в среднем по ДТП. Знак и размер вклада у конкретного ДТП могут отличаться."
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
        put(fig, .058, y, body(label, 36), 17 if len(label)>33 else 19)
        width = .183*value/max(v for _, v in pairs)
        fig.add_artist(Line2D([.432, .432+width], [y-.018]*2, transform=fig.transFigure, color=TEAL, linewidth=11, solid_capstyle="butt"))
        put(fig, .693, y, number(value, 4), 18, align="right", color=TEAL)
    put(fig, .058, .155, unit, 16, color=MUTED)
    caption(fig, .735, .678, "Как читать", comment, 24)
    return fig


def examples(cases, local, fidelity):
    if not cases:
        fig = page(6, "Качество зависит от полноты сообщения",
                   "Поля считаются известными, если значение указано хотя бы для одного транспортного средства",
                   "Отчёт по выбору модели, таблица «Качество контроля и выбранной модели по группам полноты сведений», 2024 год.")
        rows = [("Манёвр и место удара", "90 023", "26,63 %", "0,17480"),
                ("Только манёвр", "817", "15,67 %", "0,12609"),
                ("Только место удара", "6 095", "9,63 %", "0,07742"),
                ("Оба неизвестны", "3 992", "9,44 %", "0,08005")]
        table(fig, ["Что известно", "ДТП", "Тяжёлые исходы", "Brier CatBoost"],
              rows, [.06,.52,.76,.94], gap=.084)
        put(fig, .06, .23, "При двух пропусках доля тяжёлых исходов ниже. Для сравнения групп нужно учитывать,\nнасколько часто тяжёлый исход вообще встречается в каждой из них.", 19, color=MUTED)
        return fig
    fig = page(6, "Две ошибки на ДТП 2024 года", "Сопоставляем прогнозы и наиболее сильные локальные вклады на тех же записях",
               "Финальный ноутбук. SHAP и вклады логита даны в логарифмах шансов. LIME приближает вероятность в окрестности записи.")
    selected = [next(x for x in cases if "Тяжёлое ДТП с низким" in x["example"]),
                next(x for x in cases if "Лёгкое ДТП с высоким" in x["example"])]
    for x, case in zip((.058, .52), selected):
        selected_rows = [r for r in local if r["case_id"] == case["case_id"]]
        fit = next(r for r in fidelity if r["case_id"] == case["case_id"])
        put(fig, x, .677, "Тяжёлый исход" if case == selected[0] else "Лёгкий исход", 24, weight="bold", color=TEAL)
        put(fig, x, .59, "CatBoost " + percent(case["p_catboost"]) + "     Логит " + percent(case["p_logit"]), 20)
        put(fig, x, .514, "ДТП " + str(case["case_id"]), 16, color=MUTED)
        rows = [("SHAP", "shap_logodds", "feature"), ("Логит", "logit_contribution", "feature"),
                ("LIME", "lime_weight", "lime_condition")]
        for j, (label, key, key_name) in enumerate(rows):
            ranked = [r for r in selected_rows if r[key] and np.isfinite(float(r[key]))]
            if ranked:
                most = max(ranked, key=lambda r: abs(float(r[key])))
                value = float(most[key])
                direction = "+" if value >= 0 else "−"
                feature = most["feature"].replace("_", " ")
                if key == "lime_weight":
                    feature += " " + most[key_name]
                    weight = number(100 * abs(value), 1) + " п. п."
                else:
                    weight = number(abs(value), 2)
                put(fig, x, .431-.09*j, body(f"{label}  {direction}{weight}   {feature}", 46), 15)
        put(fig, x, .135, f"R² LIME на новых соседях  {number(fit['r2_holdout'], 2)}", 15, color=MUTED)
    return fig


def groups(archive, slices):
    have_test = any(int(r["year"]) == 2025 and r["model"] == "CatBoost" for r in slices)
    source = "Финальный ноутбук, метрики CatBoost по освещению за 2024 и 2025 годы." if have_test else "Отчёт по выбору модели, подгруппы 2024 года."
    fig = page(7, "Где ошибка вероятности выше", "ДТП сравниваются внутри одного года. На Brier влияет и частота тяжёлых исходов в группе",
               source)
    both = [r for r in slices if r["model"] == "CatBoost" and r["dimension"] == "Освещение"]
    if any(int(r["year"]) == 2025 for r in both):
        names = {r["group"] for r in both if int(r["year"]) == 2025}
        selected = sorted(names, key=lambda name: -sum(int(r["n"]) for r in both if r["group"] == name))[:3]
        values = []
        for name in selected:
            by_year = {int(r["year"]): r for r in both if r["group"] == name}
            test = by_year[2025]
            values.append([name, number(by_year[2024]["brier"]) if 2024 in by_year else "—", number(test["brier"]),
                           percent(test["prevalence"]), f"{int(test['n']):,}".replace(",", " ")])
        table(fig, ["Освещение", "Brier 2024", "Brier 2025", "Тяжёлые, 2025", "ДТП, 2025"],
              values, [.06,.43,.58,.77,.94], gap=.105)
    else:
        metrics = archive["subgroups"]
        names = ["Световой день", "Темнота", "Велосипед упомянут", "Мотоцикл упомянут"]
        values = [[name, f"{metrics[name]['n']:,}".replace(",", " "), number(metrics[name]["winner"]), number(metrics[name]["types_reference"])] for name in names]
        table(fig, ["Группа, 2024", "ДТП", "Brier CatBoost", "Brier модели по типам ТС"],
              values, [.06,.474,.68,.941], gap=.092)
    if not have_test:
        put(fig, .06, .165, "Одно ДТП может входить и в группу по освещению, и в группу по типу участника.", 17, color=MUTED)
    return fig


def final_quality(archive, annual):
    winner = archive["frozen"]["winner"]
    rows = [r for r in annual if r["model"] == "CatBoost" and int(r["year"]) in (2024, 2025)]
    if not rows:
        stage3 = archive["validation"][winner]
        rows = [dict(year=2024, n=archive["n"], brier=stage3["Brier"], ap=stage3["AP"],
                     prevalence=archive["positive"]/archive["n"], mean_probability=stage3["mean_probability"])]
    have_test = any(int(r["year"]) == 2025 for r in rows)
    fig = page(8, "Итоговая проверка на следующем году" if have_test else "Качество на проверке 2024 года",
               "Brier оценивает точность вероятности, AP — порядок ДТП в рейтинге риска",
               "Финальный ноутбук и результаты этапа выбора модели. Средний прогноз сопоставляется с долей положительного класса.")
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
    else:
        text = "2025 год зарезервирован для финального теста. Его метрики пока не рассчитаны."
    put(fig, .06, .321, body(text, 77), 22, color=TEAL, weight="bold")
    return fig


def conclusion():
    fig = page(9, "Выводы и границы применения", "Качество прогноза зависит от того, что действительно известно при первом сообщении",
               "Отчёты по EDA и выбору модели. Ограничения относятся к происхождению полей STATS19 и покрытию полицейской статистики.")
    notes = [
        ("Результат", "В 2024 году относительное снижение Brier к логиту по времени и дороге составило 9,90 %."),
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
    figures = [
        cover(), eda(), design(), comparison(archive), fields(archive, read_rows(expl / "global_shap.csv")),
        examples(read_rows(expl / "cases.csv"), read_rows(expl / "local.csv"), read_rows(expl / "fidelity.csv")),
        groups(archive, read_rows(args.results / "slices.csv")), final_quality(archive, read_rows(args.results / "annual.csv")),
        conclusion()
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
