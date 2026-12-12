import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

ROOT = Path(__file__).resolve().parent

DATASETS = {
    "Unijoyo (Bangkalan, Open-Meteo/CAMS)": {
        "dir": ROOT / "results" / "unijoyo", "tag": "w2",
        "note": "Data analisis model CAMS (±45 km) via Open-Meteo, bukan sensor lapangan. "
                "1 titik, jam per jam, Agu 2022 s/d Des 2026."},
    "Beijing (UCI, 12 stasiun)": {
        "dir": ROOT / "results", "tag": "w8",
        "note": "Data sensor 12 stasiun Beijing, Mar 2013 s/d Feb 2017."},
}
AVAILABLE = {k: v for k, v in DATASETS.items()
             if (v["dir"] / f"predictions_{v['tag']}.csv").exists()}
if not AVAILABLE:
    raise SystemExit("Belum ada file predictions_*.csv. Jalankan: python -m src.export_preds <tag>")

STYLE = {"naif": ("Naif", "gray", "--"),
         "lstm": ("LSTM", "tab:blue", "-"),
         "gru": ("GRU", "tab:red", "-")}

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


app_ui = ui.page_navbar(
    ui.nav_panel(
        "Prediksi vs aktual",
        ui.card(ui.card_header("Prediksi PM2.5 satu jam ke depan vs aktual"),
                ui.output_plot("plot", height="380px")),
        ui.card(ui.card_header("Metrik pada rentang terpilih"),
                ui.output_data_frame("tbl")),
    ),
    ui.nav_panel(
        "Ringkasan hasil",
        ui.card(ui.card_header("Rata-rata ± std antar seed (data uji)"),
                ui.output_data_frame("summary_tbl")),
        ui.card(ui.card_header("RMSE per rentang PM2.5 aktual"),
                ui.output_data_frame("range_tbl")),
        ui.card(ui.output_image("range_img", height="auto")),
    ),
    ui.nav_panel(
        "Catatan",
        ui.markdown(
            "**Rancangan.** LSTM dan GRU dengan arsitektur sama (64 unit, lookback 24 jam, "
            "horizon 1 jam). Split 70/15/15 berdasar waktu, scaler dari data latih saja, "
            "ambang polusi tinggi = persentil 90 data latih. Prediksi di dashboard adalah "
            "rata-rata 5 seed.\n\n"
            "**Pembobotan loss (W).** Sampel di atas ambang diberi bobot W. Unijoyo memakai W=2 "
            "(dipilih dari validasi); Beijing memakai W=8.\n\n"
            "**Keterbatasan.** Sampel polusi tinggi terbatas (Unijoyo ±500 jam di data uji). "
            "Data Unijoyo adalah keluaran model, bukan pengukuran. Ambang 'tinggi' bersifat "
            "relatif terhadap tiap dataset."),
    ),
    sidebar=ui.sidebar(
        ui.input_select("dataset", "Dataset", list(AVAILABLE)),
        ui.input_select("station", "Stasiun", []),
        ui.input_date_range("rng", "Rentang tanggal"),
        ui.input_checkbox_group("models", "Tampilkan model",
                                {k: v[0] for k, v in STYLE.items()},
                                selected=["lstm", "gru"]),
        ui.input_checkbox("only_high", "Metrik hanya saat polusi tinggi", False),
        ui.output_text("info"),
        width=300,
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
        return f"{c['note']}\nAmbang polusi tinggi (P90 latih): {thr():.1f} µg/m³. W={c['tag'][1:]}, rata-rata 5 seed."

    @render.plot
    def plot():
        d = sub()
        fig, ax = plt.subplots(figsize=(11, 4))
        if d.empty:
            ax.text(0.5, 0.5, "Tidak ada data pada rentang ini", ha="center")
            return fig
        ax.plot(d["datetime"], d["aktual"], "k", lw=2, label="Aktual")
        for m in input.models():
            lab, col, ls = STYLE[m]
            ax.plot(d["datetime"], d[m], color=col, ls=ls, lw=1.3, label=lab)
        ax.axhline(thr(), color="orange", ls=":", label=f"Ambang P90 = {thr():.0f}")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend(ncol=5, fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        return fig

    @render.data_frame
    def tbl():
        d = sub()
        if d.empty:
            return render.DataGrid(pd.DataFrame({"Info": ["Tidak ada data"]}))
        if input.only_high():
            d = d[d["aktual"] > thr()]
        rows = []
        for m, (lab, _, _) in STYLE.items():
            e = (d[m] - d["aktual"]).dropna()
            rows.append({"Model": lab, "n jam": len(e),
                         "MAE": round(e.abs().mean(), 2),
                         "RMSE": round(float(np.sqrt((e ** 2).mean())), 2),
                         "Bias": round(e.mean(), 2)})
        return render.DataGrid(pd.DataFrame(rows))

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
