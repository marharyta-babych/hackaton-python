import pandas as pd
import requests


PARAMS = {
    # Дублікати
    "duplicate_subset": ["camis"],

    # Статуси ресторанів
    "closed_status": "closed",
    "active_status": "active",

    # Геокодування
    "city": "New York",
    "state": "NY",
    "geocoder_timeout": 15,

    # Межі координат NYC
    "latitude_min": 40.4,
    "latitude_max": 41.0,
    "longitude_min": -74.3,
    "longitude_max": -73.6,

    # Колонки для очищення тексту
    "text_columns": [
        "name",
        "borough",
        "building",
        "street",
        "cuisine",
        "status"
    ],

    # Колонки адреси
    "address_columns": [
        "building",
        "street",
        "zipcode"
    ]
}

def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)

def remove_empty_zipcodes(df):
    return df.dropna(subset=["zipcode"]).reset_index(drop=True)

def clean_text_columns(df):
    result = df.copy()

    for col in PARAMS["text_columns"]:
        result[col] = result[col].astype("string").str.strip()

    result["status"] = result["status"].str.lower()

    return result

def convert_data_types(df):
    result = df.copy()

    result["camis"] = result["camis"].astype("string")

    result["zipcode"] = pd.to_numeric(
        result["zipcode"], errors="coerce"
    ).astype("Int64")

    result["lat"] = pd.to_numeric(result["lat"], errors="coerce")
    result["lon"] = pd.to_numeric(result["lon"], errors="coerce")

    result["last_inspection"] = pd.to_datetime(
        result["last_inspection"], errors="coerce"
    )

    return result

def remove_closed_restaurants(df):
    return df[
        df["status"] != PARAMS["closed_status"]
    ].copy().reset_index(drop=True)

def geocode_address(building, street, zipcode):
    address = (
        f"{building} {street}, "
        f"{PARAMS['city']}, {PARAMS['state']} {zipcode}"
    )

    url = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"

    params = {
        "address": address,
        "benchmark": "Public_AR_Current",
        "format": "json"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=PARAMS["geocoder_timeout"]
        )
        response.raise_for_status()

        matches = response.json()["result"]["addressMatches"]

        if matches:
            coordinates = matches[0]["coordinates"]
            return coordinates["y"], coordinates["x"]

    except (requests.RequestException, KeyError, ValueError):
        pass

    return None, None

def fill_missing_coordinates(df):
    result = df.copy()

    address_columns = PARAMS["address_columns"]

    mask = (
        (result["lat"].isna() | result["lon"].isna())
        & result[address_columns].notna().all(axis=1)
    )

    addresses = result.loc[
        mask, address_columns
    ].drop_duplicates()

    for row in addresses.itertuples(index=False):
        lat, lon = geocode_address(*row)

        address_mask = (
            (result[address_columns] == pd.Series(
                row, index=address_columns
            )).all(axis=1)
        )

        if lat is not None and lon is not None:
            result.loc[address_mask & result["lat"].isna(), "lat"] = lat
            result.loc[address_mask & result["lon"].isna(), "lon"] = lon

    return result

def remove_invalid_coordinates(df):
    result = df.copy()

    mask = (
        result["lat"].between(
            PARAMS["latitude_min"],
            PARAMS["latitude_max"]
        )
        & result["lon"].between(
            PARAMS["longitude_min"],
            PARAMS["longitude_max"]
        )
    )

    return result.loc[mask].reset_index(drop=True)

def clean_restaurants(df):
    result = df.copy()

    result = remove_duplicates(result)
    result = remove_empty_zipcodes(result)
    result = convert_data_types(result)
    result = clean_text_columns(result)
    result = remove_closed_restaurants(result)
    result = fill_missing_coordinates(result)
    result = remove_invalid_coordinates(result)

    return result.reset_index(drop=True)