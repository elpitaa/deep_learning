import time

import pandas as pd
import requests

from .config import ROOT

LAT, LON = -7.12, 112.72          # sekitar Unijoyo (Telang, Kamal, Bangkalan); ubah bila perlu
START = "2022-08-01"              # arsip model global Open-Meteo mulai sekitar Agustus 2022
END = (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
OUT = ROOT / "data" / "raw" / "unijoyo_hourly.csv"

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://archive-api.open-meteo.com/v1/archive"

AQ_VARS = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "NO2",
           "sulphur_dioxide": "SO2", "carbon_monoxide": "CO", "ozone": "O3"}
WX_VARS = {"temperature_2m": "TEMP", "surface_pressure": "PRES",
           "dew_point_2m": "DEWP", "precipitation": "RAIN",
           "wind_speed_10m": "WSPM", "wind_direction_10m": "wd_deg"}

DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def get_json(url, params, tries=4):
    for k in range(tries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (k + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Gagal setelah beberapa percobaan")


def fetch(url, variables, extra=None, step_days=90):
    frames = []
    end = pd.Timestamp(END)
    for s in pd.date_range(START, END, freq=f"{step_days}D"):
        e = min(s + pd.Timedelta(days=step_days - 1), end)
        params = {"latitude": LAT, "longitude": LON,
                  "hourly": ",".join(variables),
                  "start_date": s.strftime("%Y-%m-%d"),
                  "end_date": e.strftime("%Y-%m-%d"),
                  "timezone": "Asia/Jakarta", **(extra or {})}
        frames.append(pd.DataFrame(get_json(url, params)["hourly"]))
        print(f"  {s.date()} .. {e.date()} ok")
        time.sleep(0.5)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.drop_duplicates("time")


def compass(deg):
    return DIRS[int((deg % 360) / 22.5 + 0.5) % 16] if pd.notna(deg) else None


def main():
    print("Mengambil kualitas udara...")
    aq = fetch(AQ_URL, list(AQ_VARS)).rename(columns=AQ_VARS)
    print("Mengambil cuaca...")
    wx = fetch(WX_URL, list(WX_VARS), {"wind_speed_unit": "ms"}).rename(columns=WX_VARS)

    df = aq.merge(wx, on="time", how="inner").sort_values("time").reset_index(drop=True)
    df["wd"] = df["wd_deg"].apply(compass)
    df.insert(0, "station", "Unijoyo")
    df["year"], df["month"] = df["time"].dt.year, df["time"].dt.month
    df["day"], df["hour"] = df["time"].dt.day, df["time"].dt.hour
    df = df.rename(columns={"time": "datetime"})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print("\nTersimpan:", OUT)

    # ---- Pemeriksaan cepat sebelum training ----
    print("\nBentuk:", df.shape)
    print("Rentang:", df["datetime"].min(), "s/d", df["datetime"].max())
    first = df.loc[df["PM2.5"].notna(), "datetime"].min()
    print("PM2.5 pertama kali terisi:", first)
    print("\nNA per kolom:\n", df.isna().sum())

    pm = df["PM2.5"].dropna()
    p90 = pm.quantile(0.90)
    print("\nStatistik PM2.5 (ug/m3):\n", pm.describe().round(2))
    print(f"P90 = {p90:.1f} | jumlah jam di atas P90 = {(pm > p90).sum()}")
    print(f"Jam dengan PM2.5 > 35  : {(pm > 35).sum()}  ({(pm > 35).mean():.1%})")
    print(f"Jam dengan PM2.5 > 55  : {(pm > 55).sum()}  ({(pm > 55).mean():.1%})")

    r1 = pm.autocorr(1)
    d = pm.diff().dropna()
    naive_r2 = 1 - (d ** 2).sum() / ((pm.iloc[1:] - pm.mean()) ** 2).sum()
    print(f"\nAutokorelasi lag-1 = {r1:.4f} | R2 baseline naif = {naive_r2:.4f}")
    print("(Beijing: R2 naif semua data = 0.945)")


if __name__ == "__main__":
    main()   
    