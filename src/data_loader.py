# src/data_loader.py
import re
from typing import Tuple
import pandas as pd

RAW_COLUMNS = {
    'Company Names':'company',
    'Cars Names':'car_name',
    'Engines':'engine',
    'CC/Battery Capacity':'cc_battery',
    'HorsePower':'horsepower',
    'Total Speed':'top_speed',
    'Performance(0 - 100 )KM/H':'0_to_100',
    'Cars Prices':'price',
    'Fuel Types':'fuel_type',
    'Seats':'seats',
    'Torque':'torque',
}

NUMERIC_COLUMNS = ['cc_battery','horsepower','top_speed','0_to_100','seats','price','torque']

def load_raw(filename: str) -> pd.DataFrame:
    """Load raw CSV and rename columns to stable internal names."""
    df = pd.read_csv(filename)
    # rename columns if they match known raw names, else keep original trimmed
    df = df.rename(columns=lambda c: RAW_COLUMNS.get(c.strip(), c.strip()))
    return df

def _extract_numeric(series: pd.Series) -> pd.Series:
    """
    Turn strings like '1,00,000 $' or '3990 cc' into floats.
    Keeps decimal point. Returns float dtype with NaN for non convertable values (missing values)
    """
    # replace commas and non-numeric except dot and minus
    cleaned = series.astype(str).str.replace(',','')
    # use regex to extract possible numeric substrings including decimals
    numeric = cleaned.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(numeric, errors='coerce')

def standardize_engine(engine_series: pd.Series) -> pd.Series:
    """Normalize engine strings like 'V8', 'v8', 'V-8' -> 'V8'; also extract cylinder counts."""
    # Normalize whitespance and uppercase
    s = engine_series.astype(str).str.strip().str.upper().str.replace('-', '', regex=False)
    s = s.replace({'NONE': None, "NAN": None})
    return s

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """ Run full cleaning pipeline on the loaded DataFrame."""
    df = df.copy()
    # Trim whitespace in string columns
    str_cols = df.select_dtypes(include='object').columns
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()
        # convert empty-like strings to NaN
        df.loc[df[c].isin(['', 'NA', 'N/A', 'None', 'nan', 'NaN']), c] = pd.NA

    # standardize engine column
    if 'engine' in df.columns:
        df['cylinder_count'] = df['engine'].str.extract(r"V(\d+)", expand=False)
        df['cylinder_count'] = pd.to_numeric(df['cylinder_count'], errors='coerce')

    # Price: if extremely skewed, keep it numeric, but we will consider log-transform later in the modelling
    # drop completely empty rows (no useful numeric info)
    any_numeric = df[NUMERIC_COLUMNS + ['cylinder_count']].notna().any(axis=1)
    df = df[any_numeric].reset_index(drop=True)

    # cast seats to integer if present
    if 'seats' in df.columns:
        df['seats'] = pd.to_numeric(df['seats'], errors='coerce').astype('Int64')

    # convert categorical columns to strings (will encode later)
    for c in ['company', 'car_name', 'fuel_type', 'engine']:
        if c in df.columns:
            df[c] = df[c].astype('string')
    return df

def get_clean_data(filename: str) -> pd.DataFrame:
    df = load_raw(filename)
    return clean_dataframe(df)

if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else '../data/cars.csv'
    df = get_clean_data(path)
    print(df.head())
    print(df.dtypes())
    print('Rows:', len(df))