import pandas as pd
import requests


PARAMS = {
    "pop_zip_col": "zipcode",    # назва колонки з індексом у CSV
    "pop_col": "population",     # назва колонки з населенням у CSV
    "pop_bad_zips": {"99999"},   # індекси, які треба викинути, не валідні
    "pop_min_value": 1,          # мінімальне населення і то це майже неможливо, але нехай
    "pop_dedup_keep": "first",   # який дубль індексу лишати
    "pop_zip_len": 5,            # довжина ZIP, доповнюємо нулями зліва
}

def clean_population(df: pd.DataFrame, params: dict = PARAMS) -> pd.DataFrame:
    zip_col = params["pop_zip_col"]
    pop_col = params["pop_col"]

    d = df.copy()                                    # не чіпаємо оригінал
    d.columns = d.columns.str.strip().str.lower()    # назви колонок: без пробілів, малі літери

    # ZIP -> текст із 5 цифр (7001 -> 07001)
    d[zip_col] = d[zip_col].astype("string").str.strip().str.zfill(params["pop_zip_len"])

    # населення -> число: "23,072" -> 23072 (кома тут розділяє тисячі), "unknown" -> NaN
    d[pop_col] = pd.to_numeric(
        d[pop_col].astype("string").str.replace(r"[\s,]", "", regex=True),
        errors="coerce",
    )

    d = d.dropna(subset=[zip_col, pop_col])                     # прибираємо порожні значення
    d = d[~d[zip_col].isin(params["pop_bad_zips"])]             # прибираємо биті ZIP
    d = d[d[pop_col] >= params["pop_min_value"]]                # прибираємо населення нижче порогу
    d = d.drop_duplicates(subset=[zip_col], keep=params["pop_dedup_keep"])   # прибираємо дублі ZIP

    return d.reset_index(drop=True)
