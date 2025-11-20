import fastf1 as f1
import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


cache_path = os.path.join(os.getcwd(), "cache")
os.makedirs(cache_path, exist_ok=True)
f1.Cache.enable_cache(cache_path)

YEAR = 2025
GP = "Sao Paulo"
SESSION = "R"
DRIVER = "VER"

session = f1.get_session(YEAR, GP, SESSION)
session.load()

laps = session.laps.pick_drivers(DRIVER)

# --- Extract lap features ---
df = laps[[
    "LapNumber",
    "LapTime",
    "TyreLife",
    "Stint",
    "SpeedI1",
    "SpeedI2",
    "SpeedFL",
    "LapStartTime"
]].copy()

df["LapTime"] = df["LapTime"].dt.total_seconds()
df.dropna(inplace=True)



