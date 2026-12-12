import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_widget

ROOT = Path(__file__).resolve().parent

DATASETS = {
    "Unijoyo (Bangkalan, Open-Meteo/CAMS)": {
        "dir": ROOT / "results" / "unijoyo", "tag": "w2",
        "note": "Data analisis model CAMS (±45 km) via Open-Meteo, bukan sensor lapangan. "
                "1 titik, per jam, Agu 2022 s/d Des 2026."},
    "Beijing (UCI, 12 stasiun)": {
        "dir": ROOT / "results", "tag": "w8",
        "note": "Data sensor 12 stasiun Beijing, Mar 2013 s/d Feb 2017."},
}
AVAILABLE = {k: v for k, v in DATASETS.items()
             if (v["dir"] / f"predictions_{v['tag']}.csv").exists()}
if not AVAILABLE:
    raise SystemExit("Belum ada predictions_*.csv. Jalankan: python -m src.export_preds <tag>")

# nama, warna, gaya garis (plotly)
STYLE = {"naif": ("Naif", "gray", "dot"),
         "lstm": ("LSTM", "#1f77b4", "solid"),
         "gru": ("GRU", "#ff7f0e", "dash")}

_cache = {}


def load(name):
    if name not in _cache:
        c = AVAILABLE[name]
        df = pd.read_csv(c["dir"] / f"predictions_{c['tag']}.csv", parse_dates=["datetime"])
        thr = json.load(open(c["dir"] / f"predictions_{c['tag']}.json"))["threshold"]
        _cache[name] = (df, thr)
    return _cache[name]


def read_csv_safe(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame({"Info": [f"Belum ada: {path.name}"]})


def metrics_row(d, col, label):
    z = d[["aktual", col]].dropna()
    e = z[col] - z["aktual"]
    ss = ((z["aktual"] - z["aktual"].mean()) ** 2).sum()
    r2 = 1 - (e ** 2).sum() / ss if len(z) > 1 and ss > 0 else np.nan
    return {"Model": label, "n jam": len(z),
            "MAE": round(e.abs().mean(), 2),
            "RMSE": round(float(np.sqrt((e ** 2).mean())), 2),
            "Bias": round(e.mean(), 2), "R²": round(r2, 3)}


SPEC = """
**Rancangan eksperimen**

| Komponen | Nilai |
|---|---|
| Model | LSTM dan GRU, 1 lapisan, 64 unit, dropout 0,2, Dense(1) |
| Input | 24 jam terakhir (lookback = 24), prediksi 1 jam ke depan |
| Fitur | PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM + arah angin (one-hot). Beijing +12 one-hot stasiun (39 fitur); Unijoyo 27 fitur |
| Optimasi | Adam (lr 1e-3), batch 128, maks 50 epoch, early stopping (sabar 5) |
| Loss | MSE dengan **bobot W** untuk sampel di atas ambang polusi tinggi |
| Split | 70/15/15 berdasarkan waktu (per stasiun), scaler hanya dari data latih |
| Ambang polusi tinggi | Persentil 90 PM2.5 data latih (Unijoyo 69,4; Beijing 184 µg/m³) |
| Evaluasi | MAE, RMSE, R², bias; rata-rata 5 seed; baseline naif (nilai jam terakhir) |

**W** adalah *bobot loss* (bukan ukuran jendela). Unijoyo memakai W=2 (dipilih dari validasi, 5 seed);
Beijing memakai W=8.

**Keterbatasan.** Sampel polusi tinggi terbatas (Unijoyo ±500 jam di data uji). Data Unijoyo
berasal dari model, bukan pengukuran. Ambang "tinggi" bersifat relatif terhadap tiap dataset.
Hasil LSTM vs GRU saat polusi tinggi tidak konsisten antar dataset dan antar nilai W.
"""

app_ui = ui.page_navbar(
    ui.nav_panel(
        "Prediksi vs aktual",
        ui.card(ui.card_header("Prediksi PM2.5 satu jam ke depan vs aktual"),
                output_widget("plot")),
        ui.card(ui.card_header("Metrik pada rentang terpilih"),
                ui.output_data_frame("tbl"),
                ui.output_text("peak_note")),
    ),
    ui.nav_panel(
        "Ringkasan hasil",
        ui.card(ui.card_header("Rata-rata ± std antar seed (data uji)"),
                ui.output_data_frame("summary_tbl")),
        ui.card(ui.card_header("RMSE per rentang PM2.5 aktual"),
                ui.output_data_frame("range_tbl")),
        ui.card(ui.output_image("range_img", height="auto")),
    ),
    ui.nav_panel("Spesifikasi & catatan", ui.markdown(SPEC)),
    sidebar=ui.sidebar(
        ui.input_select("dataset", "Dataset", list(AVAILABLE)),
        ui.input_select("station", "Stasiun", []),
        ui.input_date_range("rng", "Rentang tanggal"),
        ui.input_checkbox_group("models", "Tampilkan model",
                                {k: v[0] for k, v in STYLE.items()},
                                selected=["lstm", "gru"]),
        ui.input_checkbox("only_high", "Sorot jam polusi tinggi & hitung metrik hanya di jam itu", False),
        ui.output_text("info"),
        width=310,
    ),
    title="PM2.5: LSTM vs GRU",
)


def server(input, output, session):
    @reactive.effect
    def _sync():
        df, _ = load(input.dataset())
        sts = sorted(df["station"].unique())
        dmin, dmax = df["datetime"].min().date(), df["datetime"].max().date()
        start = max(dmin, (pd.Timestamp(dmax) - pd.Timedelta(days=14)).date())
        ui.update_select("station", choices=sts, selected=sts[0])
        ui.update_date_range("rng", start=start, end=dmax, min=dmin, max=dmax)

    @reactive.calc
    def thr():
        return load(input.dataset())[1]

    @reactive.calc
    def sub():
        df, _ = load(input.dataset())
        s, e = input.rng()
        d = df[(df["station"] == input.station())
               & (df["datetime"].dt.date >= s) & (df["datetime"].dt.date <= e)]
        if d.empty:
            return d
        return d.sort_values("datetime").set_index("datetime").asfreq("h").reset_index()

    @render.text
    def info():
        c = AVAILABLE[input.dataset()]
        return (f"{c['note']}\nAmbang polusi tinggi (P90 data latih): {thr():.1f} µg/m³.\n"
                f"Bobot loss W={c['tag'][1:]} (sampel di atas ambang dihitung {c['tag'][1:]}× "
                f"lebih berat saat pelatihan). Lookback 24 jam. Prediksi = rata-rata 5 seed.")

    @render_widget
    def plot():
        d = sub()
        fig = go.Figure()
        if d.empty:
            fig.add_annotation(text="Tidak ada data pada rentang ini", showarrow=False)
            return fig
        fig.add_trace(go.Scatter(x=d["datetime"], y=d["aktual"], name="Aktual", mode="lines",
                                 line=dict(color="black", width=3)))
        for m in input.models():
            lab, col, dash = STYLE[m]
            fig.add_trace(go.Scatter(x=d["datetime"], y=d[m], name=lab, mode="lines",
                                     line=dict(color=col, width=1.8, dash=dash), opacity=0.9))
        if input.only_high():
            h = d[d["aktual"] > thr()]
            fig.add_trace(go.Scatter(x=h["datetime"], y=h["aktual"], mode="markers",
                                     name="Aktual > ambang",
                                     marker=dict(color="crimson", size=7)))
        fig.add_hline(y=thr(), line_dash="dot", line_color="orange",
                      annotation_text=f"Ambang P90 = {thr():.1f}", annotation_position="top right",
                      annotation_bgcolor="rgba(255,255,255,0.85)")
        fig.update_layout(template="plotly_white", height=430, hovermode="x unified",
                          margin=dict(l=55, r=20, t=40, b=40),
                          yaxis_title="PM2.5 (µg/m³)",
                          legend=dict(orientation="h", y=1.12, x=0))
        return fig

    @render.data_frame
    def tbl():
        d = sub()
        if d.empty:
            return render.DataGrid(pd.DataFrame({"Info": ["Tidak ada data"]}))
        if input.only_high():
            d = d[d["aktual"] > thr()]
        rows = [metrics_row(d, m, lab) for m, (lab, _, _) in STYLE.items()]
        return render.DataGrid(pd.DataFrame(rows))

    @render.text
    def peak_note():
        d = sub()
        if d.empty:
            return ""
        h = d[d["aktual"] > thr()].dropna(subset=["aktual", "lstm", "gru"])
        if h.empty:
            return "Tidak ada jam di atas ambang pada rentang ini."
        bl, bg = (h["lstm"] - h["aktual"]).mean(), (h["gru"] - h["aktual"]).mean()
        return (f"Pada {len(h)} jam di atas ambang dalam rentang ini, rata-rata prediksi LSTM "
                f"{bl:+.2f} dan GRU {bg:+.2f} µg/m³ terhadap aktual (negatif = meremehkan puncak). "
                f"Ini rentang pendek, bukan hasil data uji penuh. R? di subset memakai variansi "
                f"subset itu sehingga tidak sebanding dengan R? data uji penuh.")

    @render.data_frame
    def summary_tbl():
        c = AVAILABLE[input.dataset()]
        return render.DataGrid(read_csv_safe(c["dir"] / "metrics" / f"ringkasan_{c['tag']}.csv"))

    @render.data_frame
    def range_tbl():
        c = AVAILABLE[input.dataset()]
        return render.DataGrid(read_csv_safe(c["dir"] / "metrics" / f"rmse_per_rentang_{c['tag']}.csv"))

    @render.image
    def range_img():
        c = AVAILABLE[input.dataset()]
        p = c["dir"] / "figures" / f"rmse_per_rentang_{c['tag']}.png"
        return {"src": str(p), "width": "100%"} if p.exists() else None


app = App(app_ui, server)
