"""Очищення parks.csv (Roditieliev).

Джерело: source/01_cleaning_parks_Roditieliev.ipynb (там же тести й опис рішень; див. також README).

Використання:
    parks_clean = clean_parks(parks)              # усі об'єкти після очищення
    parks_geo = parks_with_coords(parks_clean)    # лише об'єкти з координатами (для мап і відстаней)
"""
import numpy as np
import pandas as pd
import requests


PARAMS = {
    # Найбільший парк NYC (Pelham Bay Park) ≈ 2772 акри. Усе, що більше порогу, записано в м², а не в акрах.
    "parks_acres_max_real": 3000,
    "sqm_per_acre": 4046.86,
    # Літера на початку park_id = район (B, M, Q, R, X); з неї відновлюємо пропущений borough.
    "valid_boroughs": ["B", "M", "Q", "R", "X"],
    # Назви-заглушки замість справжньої назви об'єкта.
    "parks_placeholder_names": ["Park", "Garden", "Lot", "Triangle", "Sitting Area"],
    # Уніфікація підкатегорій: абревіатури та назви конкретних садів → загальна назва.
    # REDEC, Type 1, Type 2 лишаємо як є: їхнє значення в документації не пояснено.
    "parks_subcategory_map": {
        "STRIP": "Strip",
        "PKWY": "Parkway",
        "EXWY": "Expressway",
        "JOP": "Jointly Operated Playground",
        "Neighborhood Plgd": "Neighborhood Playground",
        "Greenthumb": "Community Garden",
        "Garden": "Community Garden",
        "Maple Street Community Garden": "Community Garden",
        "Bradhurst Gardens Association": "Community Garden",
        "To Be Determined": "Unknown",
    },
    "parks_subcategory_fill": "Unknown",
    "parks_waterfront_fill": False,
    # Координати для парків, у яких lat/lon пропущені, але є адреса.
    # Отримано один раз геокодером US Census (функція get_coordinates, benchmark Public_AR_Current) і перевірено вручну:
    # зіставлена адреса збігається з адресою в даних, район і індекс правильні.
    # Не включено: Q221 (195-02 69 AVENUE, геокодер не знайшов адресу) і
    # M369 Pier 42 (адреса "42 SOUTH STREET" геокодується біля Seaport, ~2 км від справжнього пірсу).
    "parks_geocoded_coords": {
        "B507": (40.678399, -73.928185),   # 762 HERKIMER ST, BROOKLYN, 11233
        "B531": (40.678218, -73.928304),   # 21 HUNTERFLY PL, BROOKLYN, 11233
        "B222": (40.701357, -73.994962),   # 68 COLUMBIA HTS, BROOKLYN, 11201
        "B367": (40.664798, -73.902652),   # 393 POWELL ST, BROOKLYN, 11212
        "B300": (40.694082, -73.971969),   # 121 ADELPHI ST, BROOKLYN, 11205
        "B255L": (40.652355, -73.977262),  # 36 E 5TH ST, BROOKLYN, 11218
        "Q320": (40.730334, -73.818684),   # 70-35 150TH ST, FLUSHING, 11367
        "Q393C": (40.762824, -73.889455),  # 79-01 25TH AVE, EAST ELMHURST, 11370
        "Q220A": (40.703237, -73.815920),  # 88-28 138TH ST, JAMAICA, 11435
        "Q425": (40.725718, -73.847976),   # 68-01 YELLOWSTONE BLVD, FOREST HILLS, 11375
        "Q038": (40.706743, -73.898921),   # 60-45 MADISON ST, RIDGEWOOD, 11385
        "Q162H": (40.594015, -73.764227),  # 102 BEACH 32ND ST, FAR ROCKAWAY, 11691
        "X286": (40.831586, -73.906645),   # 1216 WASHINGTON AVE, BRONX, 10456
        "X146": (40.820596, -73.912664),   # 3080 3RD AVE, BRONX, 10451
    },
    "geocoder_url": "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
    "geocoder_benchmark": "Public_AR_Current",
}


def drop_duplicate_parks(df):
    """Видаляє повторні записи одного об'єкта (park_id), залишаючи перший."""
    return df.drop_duplicates(subset="park_id", keep="first").reset_index(drop=True)


def fill_borough_from_id(df, valid_boroughs):
    """Заповнює пропущений borough першою літерою park_id (B/M/Q/R/X). Наявні значення не змінює."""
    df = df.copy()
    prefix = df["park_id"].str[0]
    prefix = prefix.where(prefix.isin(valid_boroughs))
    df["borough"] = df["borough"].fillna(prefix)
    return df


def fix_acres_units(df, max_real_acres, sqm_per_acre):
    """Переводить у акри площі, записані в квадратних метрах (значення > max_real_acres)."""
    df = df.copy()
    in_sqm = df["acres"] > max_real_acres
    df["acres_fixed_from_sqm"] = in_sqm
    df["acres"] = np.where(in_sqm, df["acres"] / sqm_per_acre, df["acres"])
    return df


def fix_parks_types(df, waterfront_fill):
    """waterfront → bool (пропуск = waterfront_fill), zipcode → 5-символьний рядок."""
    df = df.copy()
    df["waterfront"] = df["waterfront"].astype("boolean").fillna(waterfront_fill).astype(bool)
    df["zipcode"] = df["zipcode"].astype(str).str.zfill(5)
    return df


def clean_park_names(df, placeholder_names):
    """Назви-заглушки → 'Unnamed <type> (<park_id>)'; назви ВЕЛИКИМИ літерами → Title Case."""
    df = df.copy()
    is_placeholder = df["name"].isin(placeholder_names)
    is_upper = df["name"].str.isupper()
    df["name_is_placeholder"] = is_placeholder
    df["name"] = df["name"].where(~is_upper, df["name"].str.title())
    df["name"] = df["name"].where(~is_placeholder, "Unnamed " + df["type"] + " (" + df["park_id"] + ")")
    return df


def normalize_park_subcategory(df, mapping, fill_value):
    """Уніфікує підкатегорії за словником і заповнює пропуски."""
    df = df.copy()
    df["subcategory"] = df["subcategory"].replace(mapping).fillna(fill_value)
    return df


def normalize_park_address(df):
    """Приводить адреси до одного регістру (ВЕЛИКІ літери). Пропуски лишаються NaN."""
    df = df.copy()
    df["address"] = df["address"].str.upper().str.strip()
    return df


def get_coordinates(address, zipcode, url, benchmark, timeout=15):
    """Довідкова функція: геокодує одну адресу через US Census Geocoder, повертає (lat, lon) або (nan, nan).

    Під час запуску ноутбука НЕ викликається: нею один раз отримано словник PARAMS["parks_geocoded_coords"].
    Відтворити:
        missing = parks[parks["lat"].isna() & parks["address"].notna()]
        [(pid, get_coordinates(a, z, PARAMS["geocoder_url"], PARAMS["geocoder_benchmark"]))
         for pid, a, z in zip(missing["park_id"], missing["address"], missing["zipcode"])]
    """
    params = {"address": f"{address}, New York, NY {zipcode}, USA", "benchmark": benchmark, "format": "json"}
    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        matches = response.json()["result"]["addressMatches"]
        if matches:
            return matches[0]["coordinates"]["y"], matches[0]["coordinates"]["x"]
    except (requests.RequestException, KeyError, ValueError):
        pass
    return np.nan, np.nan


def fill_coords_from_geocoding(df, coords_map):
    """Заповнює ЛИШЕ пропущені lat/lon координатами зі словника park_id → (lat, lon). Наявні не змінює."""
    df = df.copy()
    lat_map = {pid: latlon[0] for pid, latlon in coords_map.items()}
    lon_map = {pid: latlon[1] for pid, latlon in coords_map.items()}
    missing = df["lat"].isna() | df["lon"].isna()
    df["coords_geocoded"] = missing & df["park_id"].isin(list(coords_map))
    df["lat"] = df["lat"].fillna(df["park_id"].map(lat_map).where(missing))
    df["lon"] = df["lon"].fillna(df["park_id"].map(lon_map).where(missing))
    return df


def clean_parks(df, params=PARAMS):
    """Повний конвеєр очищення parks.csv. ГОЛОВНА ФУНКЦІЯ ДЛЯ ІМПОРТУ: сирий DataFrame → очищений."""
    return (
        df.pipe(drop_duplicate_parks)
          .pipe(fill_borough_from_id, params["valid_boroughs"])
          .pipe(fix_acres_units, params["parks_acres_max_real"], params["sqm_per_acre"])
          .pipe(fill_coords_from_geocoding, params["parks_geocoded_coords"])
          .pipe(fix_parks_types, params["parks_waterfront_fill"])
          .pipe(clean_park_names, params["parks_placeholder_names"])
          .pipe(normalize_park_subcategory, params["parks_subcategory_map"], params["parks_subcategory_fill"])
          .pipe(normalize_park_address)
    )


def parks_with_coords(df):
    """Лише об'єкти з координатами: для мапи та розрахунку відстаней."""
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
