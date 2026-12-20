import pandas as pd


PARAMS = {
    # Унікальний ключ фізичної станції
    "station_key": "station_id",

    # Межі координат NYC (з запасом)
    "latitude_min": 40.45,
    "latitude_max": 40.95,
    "longitude_min": -74.30,
    "longitude_max": -73.65,

    # Скорочення боро -> повні назви
    "borough_map": {
        "M": "Manhattan",
        "Bk": "Brooklyn",
        "Q": "Queens",
        "Bx": "Bronx",
        "SI": "Staten Island"
    },

    # Колонки для очищення тексту
    "text_columns": [
        "gtfs_stop_id",
        "stop_name",
        "line",
        "division",
        "borough",
        "daytime_routes",
        "structure"
    ]
}


def clean_text_columns(df):
    result = df.copy()

    for col in PARAMS["text_columns"]:
        result[col] = result[col].astype("string").str.strip()

    return result


def convert_data_types(df):
    result = df.copy()

    result["lat"] = pd.to_numeric(result["lat"], errors="coerce")
    result["lon"] = pd.to_numeric(result["lon"], errors="coerce")

    return result


def remove_missing_coordinates(df):
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def _in_nyc(lat, lon):
    return (
        lat.between(PARAMS["latitude_min"], PARAMS["latitude_max"])
        & lon.between(PARAMS["longitude_min"], PARAMS["longitude_max"])
    )


def fix_swapped_coordinates(df):
    """Рядки, де lat і lon поміняні місцями (поза NYC, але всередині після обміну), виправляємо."""
    result = df.copy()

    swapped = ~_in_nyc(result["lat"], result["lon"]) & _in_nyc(result["lon"], result["lat"])

    result.loc[swapped, ["lat", "lon"]] = (
        result.loc[swapped, ["lon", "lat"]].to_numpy()
    )

    return result


def remove_invalid_coordinates(df):
    result = df.copy()

    return result.loc[
        _in_nyc(result["lat"], result["lon"])
    ].reset_index(drop=True)


def normalize_borough(df):
    result = df.copy()

    mapped = result["borough"].map(PARAMS["borough_map"])
    unknown = result.loc[mapped.isna(), "borough"].unique()

    if len(unknown):
        raise ValueError(f"Невідомі значення borough: {list(unknown)}")

    result["borough"] = mapped

    return result


def merge_platforms(df):
    """Одна фізична станція (station_id) = один рядок.
    Маршрути об'єднуємо, решта колонок береться з першого рядка."""
    key = PARAMS["station_key"]

    result = df.sort_values([key, "gtfs_stop_id"]).reset_index(drop=True)

    routes = (
        result[[key, "daytime_routes"]]
        .assign(route=result["daytime_routes"].str.split())
        .explode("route")[[key, "route"]]
        .drop_duplicates()
        .sort_values([key, "route"])
        .groupby(key)["route"]
        .agg(" ".join)
        .rename("daytime_routes")
    )

    first = (
        result.drop_duplicates(key, keep="first")
        .drop(columns="daytime_routes")
        .set_index(key)
    )

    return first.join(routes).reset_index()[list(result.columns)]


def clean_subway(df):
    result = df.copy()

    result = clean_text_columns(result)
    result = convert_data_types(result)
    result = remove_missing_coordinates(result)
    result = fix_swapped_coordinates(result)
    result = remove_invalid_coordinates(result)
    result = normalize_borough(result)
    result = merge_platforms(result)

    return result.reset_index(drop=True)
