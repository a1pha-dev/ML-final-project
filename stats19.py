"""Общие признаки STATS19 для подбора модели и итоговой проверки."""

import shutil
import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

URL = "https://data.dft.gov.uk/road-accidents-safety-data/"
RECENT = {
    table: f"dft-road-casualty-statistics-{table}-last-5-years.csv"
    for table in ("collision", "vehicle", "casualty")
}
ARCHIVE = "dft-road-casualty-statistics-collision-1979-latest-published-year.csv"

# Поля, группы признаков и справочники кодов

XY = ["location_easting_osgr", "location_northing_osgr"]
ROAD = ["speed_limit", "urban_or_rural_area", "first_road_class", "road_type"]
JUNCTION = ["junction_detail", "second_road_class"]
CALENDAR = ["месяц", "день", "час"]
CYCLES = ["sin_hour", "cos_hour", "sin_month", "cos_month"]
CLOCK = ["minute_sin", "minute_cos", "week_sin", "week_cos", "sun_elevation"]
MAP_FIELDS = ["east_km", "north_km", "grid_1km", "district", "route", "trunk"]

RATES = ["prior_grid_5km", "prior_route", "prior_district"]
NEAR = ["knn_rate_16", "knn_dist_16", "knn_rate_64", "knn_dist_64"]
WINDOW = ["count_30d", "count_365d", "days_since_archive_event"]
BASE = CALENDAR + ROAD + CYCLES + ["grid_5km"] + JUNCTION + MAP_FIELDS + CLOCK + RATES + NEAR + WINDOW

TYPES = {
    "bicycle": [1],
    "motorbike": [2, 3, 4, 5, 23, 97],
    "car": [9],
    "taxi": [8],
    "bus": [10, 11],
    "van": [19],
    "lorry": [20, 21, 98],
    "personal_mobility": [22, 33],
}
HISTORY = "road-history-2018-2023.csv.gz"

KEY = "collision_index"
TARGET = "collision_severity"
PHYSICAL = "pedestrian_crossing_physical_facilities_historic"
MAP_CODES = ["police_force", "pedestrian_crossing", PHYSICAL]

SCENE = ["light_conditions", "weather_conditions", "road_surface_conditions"]
C_MAP = [
    "local_authority_ons_district",
    "local_authority_highway",
    "lsoa_of_accident_location",
    *ROAD,
    *JUNCTION,
    "first_road_number",
    "second_road_number",
    "trunk_road_flag",
    "junction_detail_historic",
    "junction_control",
]
C_SCENE = [
    *SCENE,
    "special_conditions_at_site",
    "carriageway_hazards",
    "carriageway_hazards_historic",
    "pedestrian_crossing_human_control_historic",
]
COLLISION = [
    "date",
    "time",
    *XY,
    "latitude",
    "longitude",
    "day_of_week",
    *C_MAP,
    *MAP_CODES,
    *C_SCENE,
]

MAN = "vehicle_manoeuvre"
LANE = "vehicle_location_restricted_lane"
VEHICLE = [
    "vehicle_type",
    "escooter_flag",
    "towing_and_articulation",
    MAN,
    MAN + "_historic",
    "vehicle_direction_from",
    "vehicle_direction_to",
    LANE,
    LANE + "_historic",
    "junction_location",
    "skidding_and_overturning",
    "hit_object_in_carriageway",
    "vehicle_leaving_carriageway",
    "hit_object_off_carriageway",
    "first_point_of_impact",
    "vehicle_left_hand_drive",
    "generic_make_model",
]

G_TIME, G_MAP, G_ARCH, G_NET, G_SCENE, G_TYPE, G_MOVE, G_CAR, G_INTER = (
    "Время",
    "Карта",
    "История ДТП",
    "Перекрёстки и переходы",
    "Условия на месте",
    "Тип и буксировка ТС",
    "Движение и удар",
    "Марка и руль",
    "Взаимодействия",
)
NO_DATA = "?"

SOURCE = {c: [c] for c in ROAD + JUNCTION}
SOURCE.update(
    {
        "date": CALENDAR[:2]
        + ["sin_month", "cos_month", "week_sin", "week_cos", "sun_elevation"]
        + RATES
        + NEAR
        + WINDOW,
        "time": ["час", "sin_hour", "cos_hour"] + CLOCK,
        XY[0]: ["east_km", "grid_5km", "grid_1km", "prior_grid_5km"] + NEAR + WINDOW,
        XY[1]: ["north_km", "grid_5km", "grid_1km", "prior_grid_5km"] + NEAR + WINDOW,
        "longitude": ["sun_elevation"],
        "latitude": ["sun_elevation"],
        "first_road_number": ["route", "prior_route"],
        "local_authority_ons_district": ["district", "prior_district"],
        "trunk_road_flag": ["trunk"],
    }
)
SOURCE["first_road_class"] += ["route", "prior_route"]

unknown = {
    "speed_limit": [-1, 99],
    "urban_or_rural_area": [-1, 3],
    "first_road_class": [-1],
    "road_type": [-1, 9],
    "junction_detail": [-1, 99],
    "second_road_class": [-1, 9],
}


def categories(series):
    return series.astype("Int64").astype("string").fillna("нет сведений")


def make_features(frame):
    result = frame[ROAD + JUNCTION].replace(unknown, np.nan).apply(categories)
    hour = pd.to_datetime(frame.time, format="%H:%M", errors="coerce").dt.hour
    month = frame.date.dt.month

    for name, value in zip(CALENDAR, (month, frame.date.dt.day_of_week, hour)):
        result[name] = categories(value)

    for name, phase in [("hour", hour / 24), ("month", (month - 1) / 12)]:
        result[f"sin_{name}"] = np.sin(2 * np.pi * phase).fillna(0.0)
        result[f"cos_{name}"] = np.cos(2 * np.pi * phase).fillna(0.0)
    return result


def clock_features(frame, latitude, longitude):
    local = pd.to_datetime(
        frame.date.dt.strftime("%Y-%m-%d") + " " + frame.time,
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )
    utc = local.dt.tz_localize(
        "Europe/London", ambiguous="NaT", nonexistent="NaT"
    ).dt.tz_convert("UTC")
    hour = local.dt.hour + local.dt.minute / 60
    week = (local.dt.day_of_week + hour / 24) / 7

    out = pd.DataFrame(index=frame.index)
    out["minute_sin"], out["minute_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(
        2 * np.pi * hour / 24
    )
    out["week_sin"], out["week_cos"] = np.sin(2 * np.pi * week), np.cos(2 * np.pi * week)

    utc_hour = utc.dt.hour + utc.dt.minute / 60
    gamma = (
        2
        * np.pi
        / (365 + utc.dt.is_leap_year.astype(int))
        * (utc.dt.day_of_year - 1 + (utc_hour - 12) / 24)
    )
    equation = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )

    angle = np.deg2rad(utc_hour * 15 + longitude + equation / 4 - 180)
    lat = np.deg2rad(latitude)
    sine = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(angle)
    out["sun_elevation"] = np.rad2deg(np.arcsin(sine.clip(-1, 1)))
    return out


def map_fields(q):
    def codes(s):
        return s.astype("Int64").astype("string")

    e, n = (q[c] for c in XY)
    out = pd.DataFrame(index=q.index)
    out["east_km"], out["north_km"] = e / 1000, n / 1000

    for side in (1000, 5000):
        out[f"grid_{side // 1000}km"] = (codes(e // side) + "/" + codes(n // side)).fillna(
            "нет координат"
        )

    out["district"] = (
        q.local_authority_ons_district.astype("string")
        .replace("-1", pd.NA)
        .fillna("неизвестно")
    )
    out["route"] = (
        codes(q.first_road_class)
        + "/"
        + codes(q.first_road_number.where(q.first_road_number.gt(0)))
    ).fillna("без номера")
    if "trunk_road_flag" in q:
        out["trunk"] = codes(q.trunk_road_flag.replace(-1, np.nan)).fillna("нет сведений")
    return out

# Архив ДТП и чтение таблиц выгрузки

class Archive:
    def __init__(self, past):
        past = past.join(map_fields(past))
        target = past.collision_severity.map({1: 1, 2: 1, 3: 0})
        self.prior = target.mean()
        self.rates = {}

        for c, unknown in [
            ("route", "без номера"),
            ("grid_5km", "нет координат"),
            ("district", "неизвестно"),
        ]:
            stats = target.groupby(past[c].mask(past[c].eq(unknown))).agg(["sum", "count"])
            self.rates[c] = (stats["sum"] + 30 * self.prior) / (stats["count"] + 30)

        ordered = past.dropna(subset=XY).sort_index()

        self.tree = cKDTree(ordered[XY].to_numpy())
        self.y = target.loc[ordered.index].to_numpy()
        self.road = ordered[MAP_CODES].copy()

        self.cells = pd.Index(
            sorted(past.loc[past.grid_5km.ne("нет координат"), "grid_5km"].unique())
        )

        cell_ids = self.cells.get_indexer(past.grid_5km)
        days = past.date.to_numpy(dtype="datetime64[D]").astype("int64")
        self.axis = np.sort((cell_ids * 1_000_000 + days)[cell_ids >= 0])

    def features(self, q, place, wanted):
        out = {}
        for c, rates in self.rates.items():
            dest = "prior_" + c
            if dest in wanted:
                out[dest] = place[c].map(rates).fillna(self.prior)

        if set(NEAR) & wanted:
            ok = q[XY].notna().all(axis=1).to_numpy()
            if ok.any():
                dist, ix = self.tree.query(q.loc[ok, XY].to_numpy(), k=64, workers=4)

            for k in (16, 64):
                for name in (f"knn_rate_{k}", f"knn_dist_{k}"):
                    arr = np.full(len(q), np.nan)
                    if ok.any():
                        arr[ok] = (
                            self.y[ix[:, :k]].mean(axis=1)
                            if "rate" in name
                            else dist[:, :k].mean(axis=1)
                        )
                    out[name] = arr

        if set(WINDOW) & wanted:
            cell = self.cells.get_indexer(place.grid_5km)
            day = (
                (q.date - pd.DateOffset(years=2))
                .to_numpy(dtype="datetime64[D]")
                .astype("int64")
            )
            end = cell * 1_000_000 + day
            right = self.axis.searchsorted(end)

            available = (cell >= 0) & (right > self.axis.searchsorted(cell * 1_000_000))
            prev = self.axis[np.maximum(0, right - 1)]
            out["days_since_archive_event"] = np.where(available, end - prev, np.nan)

            for width in (30, 365):
                out[f"count_{width}d"] = np.where(
                    place.grid_5km.eq("нет координат"),
                    np.nan,
                    right - self.axis.searchsorted(end - width),
                )

        return pd.DataFrame(out, index=q.index)


def read_period(folder, table, columns, through):
    path = folder / RECENT[table]
    years = pd.read_csv(path, usecols=["collision_year"])["collision_year"]
    if not set(range(2021, through + 1)).issubset(years.unique()):
        raise ValueError(f"{path.name} не содержит всех лет с 2021 по {through}")
    # При валидации пропускаем строки тестового года до чтения целевого поля.
    skip = np.flatnonzero(~years.between(2021, through)) + 1
    return pd.read_csv(
        path, usecols=columns, skiprows=skip, dtype={KEY: "string"}, low_memory=False
    )


def cat(series):
    if pd.api.types.is_numeric_dtype(series):
        series = series.astype("Int64")
    return series.astype("string").fillna(NO_DATA).astype("category")


MISSING_CODES = {
    **{f: (99,) for f in (
        "vehicle_type", MAN, MAN + "_historic", LANE, LANE + "_historic",
        "junction_detail", "junction_detail_historic", "speed_limit",
        "pedestrian_crossing", "carriageway_hazards",
        "hit_object_in_carriageway", "hit_object_off_carriageway",
    )},
    **{f: (9,) for f in (
        "junction_control", "road_type", "second_road_class", "road_surface_conditions",
        "special_conditions_at_site", "carriageway_hazards_historic",
        "towing_and_articulation", "vehicle_direction_from", "vehicle_direction_to",
        "junction_location", "vehicle_leaving_carriageway", "skidding_and_overturning",
        "first_point_of_impact", "vehicle_left_hand_drive",
        "pedestrian_crossing_human_control_historic", PHYSICAL,
    )},
    "weather_conditions": (9,),
    "urban_or_rural_area": (3,),
}
MAKE_MISSING = ("Unknown", "UNKNOWN", "Not known", "NOT KNOWN", "")


def norm(series, field):
    if field in ("time", "date"):
        return series
    missing = [-1, "-1", *MISSING_CODES.get(field, ())]
    if field == "generic_make_model":
        missing += MAKE_MISSING
    return series.mask(series.isin(missing))

# Сборка модельных признаков из полей ДТП и ТС

class Features:
    def __init__(self, history, vehicles_2021, through):
        # В году Y доступны только опубликованные карточки за Y−3 и Y−2.
        self.archive = {
            year: Archive(history[history.collision_year.between(year - 3, year - 2)])
            for year in range(2021, through + 1)
        }
        self.roots, self.group = {}, {}
        self.vocab = {}

        for field in VEHICLE:
            if field in ("vehicle_type", MAN + "_historic", LANE + "_historic"):
                continue
            values = norm(vehicles_2021[field], field).dropna()
            if field == "generic_make_model":
                values = values.value_counts().head(24).index
            self.vocab[field] = sorted(set(values))

    def event(self, q, override=None):
        wanted = set(BASE)
        old = make_features(q)
        place = map_fields(q)

        patches = []
        for year, sub in q.groupby(q.date.dt.year, sort=False):
            archive = self.archive[year]
            patch = archive.features(sub, place.loc[sub.index], wanted)
            good = sub[XY].notna().all(axis=1)
            for field in MAP_CODES:
                patch[field] = np.nan
            if good.any():
                dist, ix = archive.tree.query(sub.loc[good, XY].to_numpy(), k=1)
                nearest = archive.road.iloc[ix]
                for field in MAP_CODES:
                    radius = 1500 if field == "police_force" else 35
                    patch.loc[sub.index[good], field] = np.where(
                        dist <= radius, nearest[field], np.nan
                    )
            patches.append(patch)

        past = pd.concat(patches).reindex(q.index)
        mapped = past[MAP_CODES].copy()
        if override is not None:
            for field, values in override.items():
                mapped[field] = values

        frame = pd.concat(
            [
                old,
                place,
                clock_features(q, q.latitude, q.longitude),
                past.drop(columns=MAP_CODES),
            ],
            axis=1,
        )[BASE].copy()
        for c in BASE:
            self.roots[c] = {
                "collision." + k for k, children in SOURCE.items() if c in children
            }
            self.group[c] = (
                G_ARCH
                if c in RATES + NEAR + WINDOW
                else G_TIME if c in CALENDAR + CYCLES + CLOCK else G_MAP
            )
            if not pd.api.types.is_numeric_dtype(frame[c]):
                frame[c] = cat(frame[c])

        def add(name, values, fields, group):
            frame[name] = cat(values)
            self.roots[name] = {"collision." + c for c in fields}
            self.group[name] = group

        for c in [
            "local_authority_highway",
            "lsoa_of_accident_location",
            "second_road_number",
            "junction_control",
            *SCENE,
        ]:
            group = (
                G_SCENE
                if c in SCENE
                else G_NET if c in ("junction_control", "second_road_number") else G_MAP
            )
            add(c, norm(q[c], c), [c], group)
        add(
            "police_area_map",
            norm(mapped.police_force, "police_force"),
            ["police_force", "date", *XY],
            G_MAP,
        )

        shape = norm(q.junction_detail, "junction_detail")
        historic = q.junction_detail_historic.map(
            {0: 0, 1: 11, 2: 12, 3: 13, 5: 14, 6: 16, 7: 17, 8: 18, 9: 19}
        )
        add(
            "junction_geometry",
            historic.where(historic.isin([11, 12, 14]))
            .combine_first(shape)
            .combine_first(historic),
            ["junction_detail", "junction_detail_historic"],
            G_NET,
        )

        foot = mapped[PHYSICAL].map({1: 13, 4: 14, 5: 15, 7: 16, 8: 17})
        add(
            "physical_crossing_map",
            mapped.pedestrian_crossing.where(
                mapped.pedestrian_crossing.isin([13, 14, 15, 16, 17])
            ).combine_first(foot),
            ["pedestrian_crossing", PHYSICAL, "date", *XY],
            G_NET,
        )
        human = norm(
            q.pedestrian_crossing_human_control_historic,
            "pedestrian_crossing_human_control_historic",
        )
        add(
            "reported_crossing_control",
            human.where(human.isin([1, 2])),
            ["pedestrian_crossing_human_control_historic"],
            G_NET,
        )

        special = norm(q.special_conditions_at_site, "special_conditions_at_site")
        add(
            "reported_site_condition",
            special.where(special.between(1, 7)),
            ["special_conditions_at_site"],
            G_SCENE,
        )
        hazards = q.carriageway_hazards.where(
            q.carriageway_hazards.isin([11, 12, 13, 14, 15, 16, 17, 18, 20, 21])
        )
        old_hazards = q.carriageway_hazards_historic.map(
            {1: 16, 2: 17, 3: 18, 4: 20, 5: 20, 7: 20}
        )
        add(
            "reported_obstacle",
            hazards.combine_first(old_hazards),
            ["carriageway_hazards", "carriageway_hazards_historic"],
            G_SCENE,
        )

        return frame, mapped

    def transport(self, q, v):
        n = len(q)
        pos = pd.Series(np.arange(n), index=q.index).loc[v[KEY]].to_numpy()
        result = {}
        groups = {}
        origin = {}

        def add(name, values, fields, group):
            result[name] = values
            origin[name] = set(fields)
            groups[name] = group

        def any_match(mask):
            arr = np.zeros(n, dtype="int8")
            arr[pos[np.asarray(mask.fillna(False), dtype=bool)]] = 1
            return arr

        type_values = norm(v.vehicle_type, "vehicle_type")
        names = type_values.map({code: name for name, codes in TYPES.items() for code in codes})
        speed = pd.to_numeric(norm(q.speed_limit, "speed_limit"), errors="coerce").to_numpy(
            dtype="float32"
        )
        for name, codes in TYPES.items():
            add(name, any_match(type_values.isin(codes)), ["vehicle.vehicle_type"], G_TYPE)
            add(
                "speed_if_" + name,
                np.where(result[name] > 0, speed, np.nan),
                ["vehicle.vehicle_type", "collision.speed_limit"],
                G_INTER,
            )
        for label, code in [
            ("horse", 16),
            ("agricultural", 17),
            ("tram", 18),
            ("other_reported", 90),
        ]:
            add(
                "type_" + label,
                any_match(type_values.eq(code)),
                ["vehicle.vehicle_type"],
                G_TYPE,
            )

        for field, vocabulary in self.vocab.items():
            s = norm(v[field], field)
            parents = ["vehicle." + field]
            if field in (MAN, LANE):
                old = norm(v[field + "_historic"], field + "_historic")
                mapping = (
                    {16: 19, 17: 19, 18: 19} if field == MAN else {3: 2, 7: 6, 8: 6, 10: 9}
                )
                s = s.combine_first(old.replace(mapping))
                parents.append("vehicle." + field + "_historic")

            group = (
                G_TYPE
                if field in ("escooter_flag", "towing_and_articulation")
                else (
                    G_CAR
                    if field in ("generic_make_model", "vehicle_left_hand_drive")
                    else G_MOVE
                )
            )
            known = any_match(s.notna()).astype(bool)
            for val in vocabulary:
                flag = any_match(s.eq(val)).astype("float32")
                flag[~known] = np.nan
                add(f"{field}={val}", flag, parents, group)
            other = any_match(s.notna() & ~s.isin(vocabulary)).astype("float32")
            other[~known] = np.nan
            add(field + "=other", other, parents, group)

            if field == MAN:
                type_and_manoeuvre_known = any_match(names.notna() & s.notna()).astype(bool)
                actions = {
                    "turn": [6, 7, 8, 9, 10],
                    "ahead": [19],
                    "stationary": [2, 3, 20],
                    "passing": [11, 12, 13, 14, 15],
                }
                for typ in ("bicycle", "motorbike", "car"):
                    for action, codes in actions.items():
                        flag = any_match(names.eq(typ) & s.isin(codes)).astype("float32")
                        flag[~type_and_manoeuvre_known] = np.nan
                        add(
                            f"{typ}/{action}", flag, parents + ["vehicle.vehicle_type"], G_INTER
                        )

        self.roots.update(origin)
        self.group.update(groups)
        return pd.DataFrame(result, index=q.index)

    def transform(self, q, v, override=None):
        e, mapped = self.event(q, override)
        return e.join(self.transport(q, v)), mapped


def download(name):
    context = ssl.create_default_context()
    if Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations("/etc/ssl/cert.pem")
    return urlopen(URL + name, context=context, timeout=600)


def reduce_history(source):
    columns = [
        KEY, "collision_year", "date", *XY, TARGET, "local_authority_ons_district",
        "first_road_class", "first_road_number", "trunk_road_flag", *MAP_CODES,
    ]
    chunks = pd.read_csv(
        source, usecols=columns, dtype={KEY: "string"}, chunksize=180_000, low_memory=False
    )
    parts = []
    for chunk in chunks:
        rows = chunk.loc[chunk.collision_year.between(2018, 2023)]
        if len(rows):
            parts.append(rows)
    if not parts:
        raise ValueError("В архиве нет ДТП за 2018–2023 годы")
    return pd.concat(parts, ignore_index=True).sort_values(KEY)


def prepare_data(folder, casualties=False):
    """Скачать недостающие CSV. Таблица пострадавших нужна только для EDA."""
    folder.mkdir(exist_ok=True, parents=True)
    tables = ["collision", "vehicle"]
    if casualties:
        tables.append("casualty")
    with TemporaryDirectory(dir=folder) as temp:
        for table in tables:
            name = RECENT[table]
            if not (folder / name).is_file():
                print("Загрузка", name)
                part = Path(temp) / name
                with download(name) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                part.replace(folder / name)

        if (folder / HISTORY).is_file():
            return
        if (folder / ARCHIVE).is_file():
            history = reduce_history(folder / ARCHIVE)
        else:
            print("Загрузка истории ДТП за 2018–2023 годы")
            with download(ARCHIVE) as response:
                history = reduce_history(response)
        if set(history.collision_year) != set(range(2018, 2024)) or history[KEY].duplicated().any():
            raise ValueError("В архиве пропущен год или повторяются идентификаторы ДТП")
        part = Path(temp) / HISTORY
        history.to_csv(part, index=False, compression={"method": "gzip", "mtime": 0})
        part.replace(folder / HISTORY)


def load_data(folder, through):
    """Вернуть карточки без исхода, таблицу ТС, бинарную цель и преобразования."""
    columns = [c for c in COLLISION if c not in MAP_CODES]
    events = read_period(folder, "collision", [KEY, "collision_year", *columns, TARGET], through)
    events = events.set_index(KEY, verify_integrity=True)
    events["date"] = pd.to_datetime(events.date, format="%d/%m/%Y")
    years = events.pop("collision_year")
    if events.index.hasnans or not years.eq(events.date.dt.year).all():
        raise ValueError("Проверьте ключ и год ДТП")
    severity = events.pop(TARGET)
    if not severity.isin([1, 2, 3]).all():
        raise ValueError("Ожидались коды тяжести 1, 2 и 3")
    y = severity.isin([1, 2]).to_numpy(dtype=np.int8)

    vehicle_key = [KEY, "vehicle_reference"]
    vehicles = read_period(folder, "vehicle", [*vehicle_key, "collision_year", *VEHICLE], through)
    if vehicles[vehicle_key].isna().any().any() or vehicles.duplicated(vehicle_key).any():
        raise ValueError("Пропуск или повтор в ключе транспортного средства")
    if not events.index.isin(vehicles[KEY]).all() or not vehicles[KEY].map(years).eq(vehicles.collision_year).all():
        raise ValueError("Таблицы ДТП и транспортных средств относятся к разным выгрузкам")

    history = pd.read_csv(folder / HISTORY, dtype={KEY: "string"}).set_index(KEY, verify_integrity=True)
    history = history.loc[history.collision_year.between(2018, through - 2)].sort_index()
    history["date"] = pd.to_datetime(history.date, format="%d/%m/%Y")
    if (history.index.hasnans or set(history.collision_year) != set(range(2018, through - 1))
            or not history.date.dt.year.eq(history.collision_year).all()
            or not history[TARGET].isin([1, 2, 3]).all()):
        raise ValueError("Проверьте ключи, даты и коды тяжести в архиве")
    history[MAP_CODES] = history[MAP_CODES].fillna(-1)
    builder = Features(history, vehicles.loc[vehicles.collision_year.eq(2021)], through)
    return events, vehicles, y, builder


if __name__ == "__main__":
    prepare_data(Path(__file__).resolve().parent / "data", casualties=True)
