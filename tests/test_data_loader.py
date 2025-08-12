# tests/test_data_loader.py
import pandas as pd
from src.data_loader import _extract_numeric, clean_dataframe, load_raw
import pytest

def test_extract_numeric_simple():
    s = pd.Series(["1,000", "2.5 sec", "$3,000", "NaN", "abc"])
    out = _extract_numeric(s)
    assert out.iloc[0] == 1000.0
    assert out.iloc[1] == 2.5
    assert out.iloc[2] == 3000.0
    assert pd.isna(out.iloc[3])
    assert pd.isna(out.iloc[4])

def test_clean_dataframe_roundtrip(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text("Company Names,Cars Names,Engines,CC/Battery Capacity,HorsePower,Total Speed,Performance(0 - 100 )KM/H,Cars Prices,Fuel Types,Seats,Torque\nFERRARI,SF90 STRADALE,V8,3990 cc,963 hp,340 km/h,2.5 sec,$1,100,000 ,plug in hyrbrid,2,800 Nm")
    df = clean_dataframe(pd.read_csv(csv))
    # price is numeric
    assert "price" in df.columns
    assert df["price"].dtype in (float, 'float64')
