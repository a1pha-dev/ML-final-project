"""STATS19 data and the feature definitions used in the submitted stage-three notebook."""
from __future__ import annotations

import json
import shutil
import ssl
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "02-modeling-submission" / "02_model_selection.ipynb"
DEFAULT_DATA = ROOT / "data"
BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data/"
RECENT = {key: f"dft-road-casualty-statistics-{key}-last-5-years.csv" for key in ("collision", "vehicle")}
LONG_FILE = "dft-road-casualty-statistics-collision-1979-latest-published-year.csv"
HISTORY_FILE = "road-history-2018-2023.csv.gz"
FIRST_YEAR = 2021


@lru_cache(maxsize=1)
def checkpoint_features():
    # Keep one implementation of the 222 features. These three definition-only
    # cells do not import Optuna, download data, fit models or render any plots.
    headings = [
        "# Поля, группы признаков и справочники кодов",
        "# Архив ДТП и чтение таблиц выгрузки",
        "# Сборка модельных признаков из полей ДТП и ТС",
    ]
    namespace = {"np": np, "pd": pd, "cKDTree": cKDTree, "Path": Path}
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = {"".join(cell["source"]).splitlines()[0]: "".join(cell["source"])
            for cell in cells if cell["cell_type"] == "code" and cell["source"]}
    for heading in headings:
        exec(compile(code[heading], f"{NOTEBOOK.name}: {heading}", "exec"), namespace)
    return SimpleNamespace(**{key: value for key, value in namespace.items() if not key.startswith("__")})


def _open_official(filename):
    context = ssl.create_default_context()
    if Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    return urlopen(BASE_URL + filename, context=context, timeout=360)


def _download(filename, target):
    print(f"Загружается {filename}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / filename
        with _open_official(filename) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        partial.replace(target)


def _history_columns(schema):
    # The checkpoint's Archive uses these columns from past events.
    return [
        schema.KEY, "collision_year", "date", *schema.XY, schema.TARGET,
        "local_authority_ons_district", "first_road_class", "first_road_number",
        "trunk_road_flag", *schema.MAP_CODES,
    ]


def _reduce_history(source, schema):
    parts = []
    cols = _history_columns(schema)
    for chunk in pd.read_csv(source, usecols=cols, dtype={schema.KEY: "string"},
                             chunksize=180_000, low_memory=False):
        selected = chunk.loc[chunk.collision_year.between(2018, 2023)]
        if len(selected):
            parts.append(selected)
    if not parts:
        raise ValueError("Исходный архив не содержит ДТП за 2018–2023 годы")
    return pd.concat(parts, ignore_index=True)


def _write_history(frame, target, schema):
    years = set(frame.collision_year.unique())
    if years != set(range(2018, 2024)) or frame[schema.KEY].duplicated().any():
        raise ValueError(f"Неполный архив или повторяющиеся идентификаторы ДТП: {sorted(years)}")
    frame = frame.sort_values(schema.KEY)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / HISTORY_FILE
        frame.to_csv(partial, index=False, compression={"method": "gzip", "mtime": 0})
        partial.replace(target)


def ensure_data(data_dir=None):
    """Fetch missing official CSVs, reducing the historical stream to 2018–2023."""
    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA
    folder.mkdir(exist_ok=True, parents=True)
    schema = checkpoint_features()
    for filename in RECENT.values():
        if not (folder / filename).is_file():
            _download(filename, folder / filename)
    target = folder / HISTORY_FILE
    if not target.is_file():
        archive_dir = next((p for p in (folder, NOTEBOOK.parent / "data")
                            if (p / schema.ARCHIVE_FILE).is_file() and (p / schema.FACILITIES).is_file()), None)
        if archive_dir is not None:
            old = schema.read_history(archive_dir).reset_index()
            old["date"] = old.date.dt.strftime("%d/%m/%Y")
            cols = _history_columns(schema)
            new = schema.read_period(folder, "collision", cols, 2023)
            history = pd.concat([old[cols], new.loc[new.collision_year.eq(2023), cols]], ignore_index=True)
        elif (folder / LONG_FILE).is_file():
            history = _reduce_history(folder / LONG_FILE, schema)
        else:
            print("Загружается исторический архив DfT; сохраняются только 2018–2023 годы.", flush=True)
            with _open_official(LONG_FILE) as response:
                history = _reduce_history(response, schema)
        _write_history(history, target, schema)
    return folder


def build_matrices(folder, year):
    """Return all train and evaluation rows in original CSV order with frozen feature vocabulary."""
    schema = checkpoint_features()
    key = schema.KEY
    cols = [c for c in schema.COLLISION if c not in schema.MAP_CODES]
    events = schema.read_period(folder, "collision", [key, *cols, schema.TARGET], year).set_index(key)
    events["date"] = pd.to_datetime(events.date, format="%d/%m/%Y")
    event_years = events.date.dt.year
    if set(event_years.unique()) != set(range(FIRST_YEAR, year + 1)):
        raise ValueError(f"Для оценки {year} нужны годы {FIRST_YEAR}–{year}, в файле {sorted(event_years.unique())}")
    label = events.pop(schema.TARGET)
    if events.index.has_duplicates or events.index.hasnans or not label.isin([1, 2, 3]).all():
        raise ValueError("Проверьте уникальность collision_index и код тяжести (1/2/3).")
    vehicles = schema.read_period(folder, "vehicle", [key, "collision_year", *schema.VEHICLE], year)
    if not events.index.isin(vehicles[key]).all() or not vehicles[key].isin(events.index).all():
        raise ValueError("Таблицы ДТП и транспортных средств относятся к разным выгрузкам.")

    history = pd.read_csv(folder / HISTORY_FILE, dtype={key: "string"}).set_index(key).sort_index()
    if set(history.collision_year.unique()) != set(range(2018, 2024)) or not history.index.is_unique:
        raise ValueError(f"Архив {HISTORY_FILE} должен содержать уникальные ДТП за 2018–2023 годы.")
    history["date"] = pd.to_datetime(history.date, format="%d/%m/%Y")
    history[schema.MAP_CODES] = history[schema.MAP_CODES].fillna(-1)
    builder = schema.Features(history, vehicles.loc[vehicles.collision_year.eq(FIRST_YEAR)])
    if year == 2025:
        builder.archive[year] = schema.Archive(history[history.collision_year.between(year - 3, year - 2)])
    x, _ = builder.transform(events, vehicles)
    y = label.isin([1, 2]).to_numpy(dtype=np.int8)
    metadata = pd.DataFrame({
        "date": events.date, "y": y, "light_conditions": events.light_conditions,
        "bicycle": x.bicycle.eq(1), "motorbike": x.motorbike.eq(1),
        "manoeuvre_known": x.filter(regex=r"^vehicle_manoeuvre=").notna().any(axis=1),
        "impact_known": x.filter(regex=r"^first_point_of_impact=").notna().any(axis=1),
    }, index=events.index)
    return x, metadata, builder.group
