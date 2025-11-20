import fastf1 as f1
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error



cache_path = os.path.join(os.getcwd(), "cache")
os.makedirs(cache_path, exist_ok=True)
f1.Cache.enable_cache(cache_path)


year = 2025
gp = "Sao Paulo"
session_type = "Race"
driver = "VER"

session = f1.get_session(year, gp, session_type)
session.load()



laps = session.laps.pick_driver(driver)

df = laps[['LapNumber', 'LapTime', 'Stint', 'Compound',
           'TyreLife', 'SpeedI1', 'SpeedI2', 'SpeedFL']].copy()

df['LapTime'] = df['LapTime'].dt.total_seconds()  # Convert to float seconds



weather = session.weather_data[['Time', 'AirTemp', 'Humidity', 'TrackTemp']]

weather_list = []
for idx, lap in laps.iterrows():
    closest_idx = (weather['Time'] - lap['LapStartTime']).abs().argmin()
    w = weather.iloc[closest_idx]
    weather_list.append([w['AirTemp'], w['Humidity'], w['TrackTemp']])

weather_df = pd.DataFrame(weather_list, columns=['AirTemp', 'Humidity', 'TrackTemp'])

df = pd.concat([df, weather_df], axis=1)
df.dropna(inplace=True)



encoder = LabelEncoder()
df['Compound'] = encoder.fit_transform(df['Compound'])


# -----------------------------
# TRAIN/TEST SPLIT
# -----------------------------
X = df.drop(columns=['LapTime'])
y = df['LapTime']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"\n RandomForest MAE: {mae:.3f} seconds\n")


#preidcting the lap
lapNumber = 15
stint = 2
compound = "MEDIUM"
airtemp = 28.0
humidity = 55.0
tracktemp = 37.0
tyrelife = 8
speedI1 = 310.0
speedI2 = 280.0
speedFL = 335.0

compound_encoded = encoder.transform([compound])[0]

new_data = pd.DataFrame({
    "LapNumber": [lapNumber],
    "Stint": [stint],
    "Compound": [compound_encoded],
    "TyreLife": [tyrelife],
    "SpeedI1": [speedI1],
    "SpeedI2": [speedI2],
    "SpeedFL": [speedFL],
    "AirTemp": [airtemp],
    "Humidity": [humidity],
    "TrackTemp": [tracktemp]
})

new_data = new_data[X_train.columns]

pred_lap = model.predict(new_data)[0]

print(f"Predicted Lap Time: {pred_lap:.3f} seconds")
