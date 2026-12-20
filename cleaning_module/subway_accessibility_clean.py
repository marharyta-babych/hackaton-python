"""Очищення subway_accessibility.csv (Roditieliev).

Тести й опис рішень: source/01_cleaning_parks_Roditieliev.ipynb і README.

Колонка ada — це КАТЕГОРІЯ, а не шкала: 0 — недоступна, 1 — повністю доступна,
2 — частково (ліфт лише в одному напрямку). Код 2 означає «гірше», ніж 1, тому
не рахуйте ada.mean() і не сортуйте за ada: використовуйте ada_status або булеві колонки.

Використання:
    access_clean = clean_subway_accessibility(subway_accessibility)        # один рядок на платформу (gtfs_stop_id)
    by_station = station_accessibility(access_clean, subway_raw)           # один рядок на станцію (station_id)
    stations = clean_subway(subway_raw).merge(by_station, on="station_id", how="left")

    # Лише доступні станції у форматі сирого subway_stations.csv (далі можна чистити як звичайно):
    accessible_raw = filter_stations_by_accessibility(subway_raw, access_clean)             # за замовчуванням — 'full'
    accessible = clean_subway(accessible_raw)
"""
import numpy as np
import pandas as pd


PARAMS = {
    # Ключ платформи — як у subway_stations.csv
    "id_col": "gtfs_stop_id",
    "text_columns": ["gtfs_stop_id", "stop_name", "ada_notes"],
    "ada_col": "ada",
    "direction_cols": ["ada_northbound", "ada_southbound"],
    # Значення кодів ada
    "ada_codes": {0: "none", 1: "full", 2: "partial"},
    # Ключ станції в subway_stations.csv (кілька платформ однієї станції мають один station_id)
    "station_key": "station_id",
    # Які статуси станції вважати доступними за замовчуванням (м'якший сценарій — ["full", "partial"])
    "accessible_statuses": ["full"],
}


def clean_text_columns(df):
    """Ідентифікатор — рядок (у файлі є суто цифрові id на кшталт 101), пробіли на краях прибрано."""
    result = df.copy()

    for col in PARAMS["text_columns"]:
        result[col] = result[col].astype("string").str.strip()

    return result


def convert_ada_types(df):
    """Коди доступності → цілі числа (Int64: пропуск лишається пропуском, а не стає 0)."""
    result = df.copy()

    for col in [PARAMS["ada_col"]] + PARAMS["direction_cols"]:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64")

    return result


def validate_ada_codes(df):
    """Невідомий код — помилка, а не тихий NaN: ada ∈ {0, 1, 2}, напрямки ∈ {0, 1}."""
    bad_ada = ~df[PARAMS["ada_col"]].isin(list(PARAMS["ada_codes"]))
    bad_dir = ~df[PARAMS["direction_cols"]].isin([0, 1]).all(axis=1)

    bad = df.loc[bad_ada | bad_dir, PARAMS["id_col"]].tolist()
    if bad:
        raise ValueError(f"Невідомі коди доступності для {PARAMS['id_col']}: {bad}")

    return df


def ada_from_directions(df):
    """Код ada, виведений з напрямків: обидва 1 → 1 (full), один → 2 (partial), жодного → 0 (none)."""
    n_accessible = df[PARAMS["direction_cols"]].sum(axis=1)
    return pd.Series(np.select([n_accessible == 2, n_accessible == 1], [1, 2], default=0),
                     index=df.index).astype("Int64")


def fix_inconsistent_ada(df):
    """Якщо ada суперечить напрямкам, віримо напрямкам (вони детальніші). Позначка — ada_fixed."""
    result = df.copy()

    expected = ada_from_directions(result)
    result["ada_fixed"] = (result[PARAMS["ada_col"]] != expected).astype(bool)
    result[PARAMS["ada_col"]] = expected

    return result


def drop_duplicate_stops(df):
    """Одна платформа (gtfs_stop_id) — один рядок."""
    return df.drop_duplicates(subset=PARAMS["id_col"], keep="first").reset_index(drop=True)


def add_ada_labels(df):
    """Зрозумілі колонки замість кодів: ada_status, is_fully_accessible, has_accessible_direction."""
    result = df.copy()

    result["ada_status"] = result[PARAMS["ada_col"]].map(PARAMS["ada_codes"]).astype("string")
    result["is_fully_accessible"] = (result["ada_status"] == "full").astype(bool)
    result["has_accessible_direction"] = (result["ada_status"] != "none").astype(bool)

    return result


def clean_subway_accessibility(df):
    """ГОЛОВНА ФУНКЦІЯ ДЛЯ ІМПОРТУ: сирий DataFrame доступності → очищений, один рядок на gtfs_stop_id."""
    result = df.copy()

    result = clean_text_columns(result)
    result = convert_ada_types(result)
    result = validate_ada_codes(result)
    result = drop_duplicate_stops(result)
    result = fix_inconsistent_ada(result)
    result = add_ada_labels(result)

    return result.reset_index(drop=True)


def station_accessibility(access_clean, stations_raw):
    """Доступність на рівні станції (station_id), щоб приєднати до очищених станцій метро.

    stations_raw — СИРИЙ subway_stations.csv: лише в ньому є всі gtfs_stop_id кожної станції
    (очищення метро зливає платформи в один рядок). Станція 'full', якщо доступні всі її платформи,
    'none' — якщо жодна, інакше 'partial'. На пересадочний комплекс (complex_id) доступність
    НЕ поширюється: різні лінії одного комплексу можуть мати різну доступність.
    """
    id_col, key = PARAMS["id_col"], PARAMS["station_key"]

    links = stations_raw[[id_col, key]].copy()
    links[id_col] = links[id_col].astype("string").str.strip()

    merged = links.merge(access_clean[[id_col, "is_fully_accessible", "has_accessible_direction"]],
                         on=id_col, how="inner")

    out = merged.groupby(key).agg(
        platforms=(id_col, "size"),
        is_fully_accessible=("is_fully_accessible", "all"),
        has_accessible_direction=("has_accessible_direction", "any"),
    ).reset_index()

    out["ada_status"] = pd.Series(
        np.select([out["is_fully_accessible"], out["has_accessible_direction"]], ["full", "partial"], default="none"),
        index=out.index,
    ).astype("string")

    return out


def filter_stations_by_accessibility(stations_raw, access_clean, statuses=None):
    """Сирий subway_stations.csv, у якому лишилися тільки станції з потрібним статусом доступності.

    Колонки й значення сирої таблиці не змінюються — лише відкидаються рядки, тож результат можна
    передати в clean_subway() так само, як повний файл. Фільтр — за статусом СТАНЦІЇ (station_id),
    а не окремої платформи: усі платформи доступної станції лишаються разом.
    statuses — список з 'full' / 'partial' / 'none'; за замовчуванням PARAMS["accessible_statuses"].
    """
    statuses = PARAMS["accessible_statuses"] if statuses is None else list(statuses)
    unknown = set(statuses) - set(PARAMS["ada_codes"].values())
    if unknown:
        raise ValueError(f"Невідомі статуси доступності: {sorted(unknown)}")

    by_station = station_accessibility(access_clean, stations_raw)
    keep = by_station.loc[by_station["ada_status"].isin(statuses), PARAMS["station_key"]]

    return stations_raw[stations_raw[PARAMS["station_key"]].isin(keep)].reset_index(drop=True)
