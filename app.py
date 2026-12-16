"""
Prediksi Kemacetan Jakarta — aplikasi Streamlit.

Menjalankan:
    streamlit run app.py

File yang dibutuhkan di folder yang sama:
    model.pkl, model_info.json, points.csv,
    tabel_perbandingan.csv (opsional), prediksi_test.parquet (opsional)

Fitur model dibuat persis seperti di notebook 03_prepare:
    jam, slot (15 menit), hari (0=Senin), weekend, precipitation_mm, one-hot ruas_P01..P12
"""

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import altair as alt
import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from streamlit_folium import st_folium

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
WARNA = {"Lancar": "#2E9E5B", "Padat": "#E8A317", "Macet": "#D3412F"}
RAMBU = "#0E6B46"
CUACA = {
    "Kering": 0.0,
    "Gerimis (±0,2 mm/jam)": 0.2,
    "Hujan (±1 mm/jam)": 1.0,
    "Hujan lebat (±2,5 mm/jam)": 2.5,
}
KELOMPOK_FITUR = {
    "jam": "Jam keberangkatan",
    "slot": "Jam keberangkatan",
    "hari": "Hari",
    "weekend": "Hari",
    "precipitation_mm": "Cuaca",
}

st.set_page_config(page_title="Prediksi Kemacetan Jakarta", page_icon="🚦", layout="wide")

# ---------------------------------------------------------------------------
# Gaya: identitas rambu petunjuk jalan
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
    font-family: 'Overpass', system-ui, sans-serif;
}}
h1, h2, h3 {{ font-family: 'Overpass', system-ui, sans-serif; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 1.6rem; max-width: 1180px; }}

.rambu {{
    background: {RAMBU};
    color: #fff;
    border-radius: 14px;
    border: 4px solid #fff;
    outline: 3px solid {RAMBU};
    padding: 1.1rem 1.5rem 1.2rem;
    margin: 0.4rem 0 1.2rem;
}}
.rambu .ruas {{ font-size: 1.05rem; font-weight: 600; opacity: 0.92; }}
.rambu .waktu {{ font-size: 0.95rem; opacity: 0.8; margin-top: 0.1rem; }}
.rambu .baris {{ display: flex; align-items: center; gap: 1rem; margin-top: 0.7rem; flex-wrap: wrap; }}
.rambu .status {{ font-size: 2.6rem; font-weight: 800; line-height: 1; }}
.rambu .lampu {{ width: 26px; height: 26px; border-radius: 50%; border: 3px solid #fff; flex: none; }}
.rambu .yakin {{ font-size: 1rem; opacity: 0.9; }}

.catatan {{ color: #4a5157; font-size: 0.92rem; }}
.kotak-info {{
    border-left: 4px solid {RAMBU};
    background: #f2f6f3;
    padding: 0.7rem 1rem;
    border-radius: 0 8px 8px 0;
    margin: 0.4rem 0 1rem;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data & model
# ---------------------------------------------------------------------------
@st.cache_resource
def muat_model():
    model = joblib.load(HERE / "model.pkl")
    with open(HERE / "model_info.json", encoding="utf-8") as f:
        info = json.load(f)
    return model, info


@st.cache_data
def muat_ruas():
    df = pd.read_csv(HERE / "points.csv", comment="#")
    df = df[df["point_id"].astype(str).str.match(r"^P\d+$")].copy()
    df["label"] = df["point_id"] + " · " + df["name"]
    return df.reset_index(drop=True)


model, INFO = muat_model()
FITUR = INFO["fitur"]
KELAS = INFO["kelas"]
RUAS = muat_ruas()
NAMA_RUAS = dict(zip(RUAS["point_id"], RUAS["name"]))


def buat_fitur(point_id, hari, jam, menit, hujan_mm):
    """Satu baris fitur, sama persis dengan aturan di 03_prepare."""
    baris = {f: 0 for f in FITUR}
    baris["jam"] = jam
    baris["slot"] = jam * 4 + menit // 15
    baris["hari"] = hari
    baris["weekend"] = int(hari >= 5)
    baris["precipitation_mm"] = hujan_mm
    kolom_ruas = f"ruas_{point_id}"
    if kolom_ruas in baris:
        baris[kolom_ruas] = 1
    return baris


def prediksi(baris_list):
    """Kembalikan DataFrame peluang per kelas + label + skor risiko (0–100)."""
    X = pd.DataFrame(baris_list)[FITUR]
    proba = model.predict_proba(X)
    hasil = pd.DataFrame(proba, columns=KELAS)
    hasil["kondisi"] = hasil[KELAS].idxmax(axis=1)
    hasil["yakin"] = hasil[KELAS].max(axis=1)
    hasil["risiko"] = (hasil["Padat"] * 50 + hasil["Macet"] * 100).round(1)
    return hasil


def kontribusi(baris, kelas):
    """Kontribusi tiap kelompok fitur terhadap kelas tertentu (nilai SHAP dari XGBoost)."""
    X = pd.DataFrame([baris])[FITUR]
    nilai = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    nilai = np.asarray(nilai)[0, KELAS.index(kelas), :-1]  # buang kolom bias
    s = pd.Series(nilai, index=FITUR)
    return s.groupby(lambda c: "Ruas jalan" if c.startswith("ruas_") else KELOMPOK_FITUR[c]).sum()


def format_jam(jam, menit=0):
    return f"{jam:02d}.{menit:02d}"


# ---------------------------------------------------------------------------
# Input (sidebar)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Rencana perjalanan")
    pilih_ruas = st.selectbox("Ruas jalan", RUAS["point_id"], format_func=lambda p: f"{p} · {NAMA_RUAS[p]}")
    tanggal = st.date_input("Tanggal berangkat", value=date.today(), format="DD/MM/YYYY")
    waktu = st.time_input("Jam berangkat", value=time(17, 0), step=timedelta(minutes=15))
    cuaca = st.selectbox("Perkiraan cuaca", list(CUACA))
    st.markdown(
        "<p class='catatan'>Prediksi dibuat dari pola 17 Nov–7 Des 2026 di 12 ruas jalan. "
        "Kejadian mendadak seperti kecelakaan atau penutupan jalan tidak terbaca model.</p>",
        unsafe_allow_html=True,
    )

hari_idx = tanggal.weekday()
menit = (waktu.minute // 15) * 15
hujan_mm = CUACA[cuaca]

# ---------------------------------------------------------------------------
# Judul
# ---------------------------------------------------------------------------
st.title("Prediksi Kemacetan Jakarta")
st.markdown(
    "<p class='catatan'>Rencanakan jam berangkat di 12 koridor utama Jakarta. "
    "Model memprediksi kondisi lalu lintas dari jam, hari, ruas, dan cuaca.</p>",
    unsafe_allow_html=True,
)

tab_prediksi, tab_minggu, tab_peta, tab_model = st.tabs(
    ["Prediksi", "Rencana mingguan", "Peta 12 ruas", "Tentang model"]
)

# ---------------------------------------------------------------------------
# Tab 1: Prediksi
# ---------------------------------------------------------------------------
with tab_prediksi:
    baris_utama = buat_fitur(pilih_ruas, hari_idx, waktu.hour, menit, hujan_mm)
    hasil = prediksi([baris_utama]).iloc[0]
    kondisi = hasil["kondisi"]

    st.markdown(
        f"""
<div class="rambu" role="status" aria-live="polite">
  <div class="ruas">{NAMA_RUAS[pilih_ruas]}</div>
  <div class="waktu">{HARI[hari_idx]}, {tanggal:%d/%m/%Y} · pukul {format_jam(waktu.hour, menit)} · {cuaca.split(' (')[0].lower()}</div>
  <div class="baris">
    <span class="lampu" style="background:{WARNA[kondisi]}"></span>
    <span class="status">{kondisi}</span>
    <span class="yakin">keyakinan model {hasil['yakin']:.0%}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    kiri, kanan = st.columns([1, 1.35], gap="large")

    with kiri:
        st.subheader("Peluang tiap kondisi")
        df_peluang = pd.DataFrame({"Kondisi": KELAS, "Peluang": [hasil[k] for k in KELAS]})
        grafik_peluang = (
            alt.Chart(df_peluang)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Peluang:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None),
                y=alt.Y("Kondisi:N", sort=KELAS, title=None),
                color=alt.Color("Kondisi:N", scale=alt.Scale(domain=KELAS, range=[WARNA[k] for k in KELAS]), legend=None),
                tooltip=["Kondisi", alt.Tooltip("Peluang:Q", format=".0%")],
            )
            .properties(height=150)
        )
        st.altair_chart(grafik_peluang, width="stretch")

        # Simulasi cuaca (what-if)
        st.subheader("Kalau cuacanya berbeda")
        baris_cuaca = [buat_fitur(pilih_ruas, hari_idx, waktu.hour, menit, mm) for mm in CUACA.values()]
        hasil_cuaca = prediksi(baris_cuaca)
        hasil_cuaca.insert(0, "Cuaca", [c.split(" (")[0] for c in CUACA])
        st.dataframe(
            hasil_cuaca[["Cuaca", "kondisi", "risiko"]].rename(columns={"kondisi": "Kondisi", "risiko": "Skor risiko"}),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            "<p class='catatan'>Skor risiko 0–100 = peluang Padat × 50 + peluang Macet × 100.</p>",
            unsafe_allow_html=True,
        )

    with kanan:
        # Jam berangkat terbaik: ±2 jam, per 15 menit
        st.subheader("Jam berangkat terbaik (±2 jam)")
        mulai = datetime.combine(tanggal, time(waktu.hour, menit))
        slot_waktu = [mulai + timedelta(minutes=15 * i) for i in range(-8, 9)]
        slot_waktu = [t for t in slot_waktu if t.date() == tanggal]
        hasil_slot = prediksi([buat_fitur(pilih_ruas, hari_idx, t.hour, t.minute, hujan_mm) for t in slot_waktu])
        hasil_slot["Jam"] = [format_jam(t.hour, t.minute) for t in slot_waktu]
        hasil_slot["Dipilih"] = hasil_slot["Jam"] == format_jam(waktu.hour, menit)
        terbaik = hasil_slot.loc[hasil_slot["risiko"].idxmin()]

        grafik_slot = (
            alt.Chart(hasil_slot)
            .mark_bar()
            .encode(
                x=alt.X("Jam:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("risiko:Q", title="Skor risiko", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("kondisi:N", scale=alt.Scale(domain=KELAS, range=[WARNA[k] for k in KELAS]), title="Kondisi"),
                opacity=alt.condition(alt.datum.Dipilih, alt.value(1), alt.value(0.65)),
                tooltip=["Jam", alt.Tooltip("kondisi:N", title="Kondisi"), alt.Tooltip("risiko:Q", title="Skor risiko")],
            )
            .properties(height=260)
        )
        st.altair_chart(grafik_slot, width="stretch")

        selisih = hasil["risiko"] - terbaik["risiko"]
        if terbaik["Jam"] == format_jam(waktu.hour, menit) or selisih < 3:
            saran = f"Jam pilihanmu ({format_jam(waktu.hour, menit)}) sudah termasuk yang terbaik di rentang ini."
        else:
            saran = (
                f"Berangkat pukul <b>{terbaik['Jam']}</b> menurunkan skor risiko dari "
                f"{hasil['risiko']:.0f} menjadi {terbaik['risiko']:.0f} (perkiraan kondisi: {terbaik['kondisi']})."
            )
        st.markdown(f"<div class='kotak-info'>{saran}</div>", unsafe_allow_html=True)

        # Penjelasan prediksi
        st.subheader("Kenapa hasilnya begini?")
        kontrib = kontribusi(baris_utama, kondisi).sort_values()
        df_kontrib = kontrib.rename("Pengaruh").reset_index().rename(columns={"index": "Faktor"})
        df_kontrib["Arah"] = np.where(df_kontrib["Pengaruh"] >= 0, f"Mendorong ke {kondisi}", f"Menjauhkan dari {kondisi}")
        grafik_kontrib = (
            alt.Chart(df_kontrib)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Pengaruh:Q", title=f"Pengaruh terhadap prediksi \"{kondisi}\""),
                y=alt.Y("Faktor:N", sort="-x", title=None),
                color=alt.Color(
                    "Arah:N",
                    scale=alt.Scale(range=[WARNA[kondisi], "#9aa3a8"],
                                    domain=[f"Mendorong ke {kondisi}", f"Menjauhkan dari {kondisi}"]),
                    legend=None,
                ),
                tooltip=["Faktor", "Arah", alt.Tooltip("Pengaruh:Q", format=".2f")],
            )
            .properties(height=alt.Step(38))
        )
        st.altair_chart(grafik_kontrib, width="stretch")
        faktor_utama = kontrib.idxmax()
        st.markdown(
            f"<p class='catatan'>Batang berwarna mendorong prediksi ke <b>{kondisi}</b>, batang abu-abu menjauhkannya. "
            f"Faktor terkuat: <b>{faktor_utama.lower()}</b>. Dihitung per prediksi dengan metode SHAP bawaan XGBoost.</p>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Tab 2: Rencana mingguan
# ---------------------------------------------------------------------------
with tab_minggu:
    st.subheader(f"Risiko kemacetan seminggu: {NAMA_RUAS[pilih_ruas]}")
    st.markdown(
        f"<p class='catatan'>Rata-rata skor risiko per jam (4 slot 15 menit), cuaca: {cuaca.split(' (')[0].lower()}. "
        "Ganti ruas atau cuaca di panel kiri.</p>",
        unsafe_allow_html=True,
    )

    @st.cache_data
    def grid_mingguan(point_id, mm):
        baris = [buat_fitur(point_id, h, j, m, mm) for h in range(7) for j in range(24) for m in (0, 15, 30, 45)]
        hasil = prediksi(baris)
        hasil["hari"] = [HARI[h] for h in range(7) for _ in range(24 * 4)]
        hasil["jam"] = [j for _ in range(7) for j in range(24) for _ in range(4)]
        return hasil.groupby(["hari", "jam"], as_index=False)["risiko"].mean().round(1)

    grid = grid_mingguan(pilih_ruas, hujan_mm)
    heatmap = (
        alt.Chart(grid)
        .mark_rect(stroke="#ffffff", strokeWidth=1.5)
        .encode(
            x=alt.X("jam:O", title="Jam", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("hari:N", sort=HARI, title=None),
            color=alt.Color(
                "risiko:Q",
                scale=alt.Scale(domain=[0, 50, 100], range=[WARNA["Lancar"], WARNA["Padat"], WARNA["Macet"]]),
                title="Skor risiko",
            ),
            tooltip=["hari", "jam", alt.Tooltip("risiko:Q", title="Skor risiko")],
        )
        .properties(height=290)
    )
    st.altair_chart(heatmap, width="stretch")

    kiri2, kanan2 = st.columns(2, gap="large")
    with kiri2:
        st.markdown("**Waktu paling berisiko**")
        top = grid.sort_values("risiko", ascending=False).head(5)
        for _, r in top.iterrows():
            st.markdown(f"- {r['hari']}, pukul {format_jam(int(r['jam']))} (skor {r['risiko']:.0f})")
    with kanan2:
        st.markdown("**Hari kerja paling aman pukul 07.00–09.00**")
        pagi = grid[grid["jam"].between(7, 9) & grid["hari"].isin(HARI[:5])]
        rata_pagi = pagi.groupby("hari")["risiko"].mean().reindex(HARI[:5]).sort_values()
        for h, v in rata_pagi.head(3).items():
            st.markdown(f"- {h} (rata-rata skor {v:.0f})")

# ---------------------------------------------------------------------------
# Tab 3: Peta
# ---------------------------------------------------------------------------
with tab_peta:
    st.subheader(f"Kondisi 12 ruas: {HARI[hari_idx]} pukul {format_jam(waktu.hour, menit)}")
    hasil_peta = prediksi([buat_fitur(p, hari_idx, waktu.hour, menit, hujan_mm) for p in RUAS["point_id"]])
    peta_df = pd.concat([RUAS.reset_index(drop=True), hasil_peta], axis=1)

    # Basemap tanpa API key (CARTO sekarang wajib API key). Esri abu-abu sebagai default, OSM sebagai cadangan.
    peta = folium.Map(location=[-6.215, 106.815], zoom_start=12, tiles=None, control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri", name="Peta abu-abu",
    ).add_to(peta)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(peta)

    for _, r in peta_df.iterrows():
        dipilih = r["point_id"] == pilih_ruas
        warna = WARNA[r["kondisi"]]
        popup_html = (
            f"<div style='font-family:sans-serif;font-size:13px;min-width:210px'>"
            f"<b>{r['point_id']} · {r['name']}</b><br>"
            f"Kondisi: <b style='color:{warna}'>{r['kondisi']}</b> (yakin {r['yakin']*100:.0f}%)<br>"
            f"Skor risiko: <b>{r['risiko']:.0f}</b>/100<hr style='margin:4px 0'>"
            f"Lancar {r['Lancar']*100:.0f}% · Padat {r['Padat']*100:.0f}% · Macet {r['Macet']*100:.0f}%</div>"
        )
        # lingkaran: ukuran mengikuti skor risiko
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=7 + r["risiko"] / 12 + (3 if dipilih else 0),
            color="#111111" if dipilih else "#ffffff",
            weight=3 if dipilih else 2,
            fill=True, fill_color=warna, fill_opacity=0.9,
            tooltip=f"{r['point_id']} · {r['name']}: {r['kondisi']} (risiko {r['risiko']:.0f})",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(peta)
        # label ID permanen di samping titik
        folium.Marker(
            location=[r["lat"], r["lon"]],
            icon=folium.DivIcon(
                icon_size=(40, 18), icon_anchor=(-12, 9),
                html=f"<div style='font:600 12px sans-serif;color:#222;text-shadow:0 0 3px #fff,0 0 3px #fff'>{r['point_id']}</div>",
            ),
        ).add_to(peta)

    legenda = (
        "<div style='position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:8px 12px;"
        "border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:13px sans-serif;line-height:1.7'>"
        "<b>Kondisi</b><br>"
        + "".join(
            f"<span style='display:inline-block;width:12px;height:12px;border-radius:50%;background:{WARNA[k]};"
            f"margin-right:6px;vertical-align:middle'></span>{k}<br>" for k in ["Lancar", "Padat", "Macet"]
        )
        + "<span style='color:#666'>Ukuran = skor risiko</span></div>"
    )
    peta.get_root().html.add_child(folium.Element(legenda))
    folium.LayerControl(collapsed=True).add_to(peta)
    st_folium(peta, height=520, use_container_width=True, returned_objects=[])  # parameter milik streamlit-folium

    st.dataframe(
        peta_df[["point_id", "name", "kondisi", "risiko"]]
        .rename(columns={"point_id": "ID", "name": "Ruas", "kondisi": "Kondisi", "risiko": "Skor risiko"})
        .sort_values("Skor risiko", ascending=False),
        hide_index=True,
        height=36 * (len(peta_df) + 1) + 3,
        width="stretch",
    )

# ---------------------------------------------------------------------------
# Tab 4: Tentang model
# ---------------------------------------------------------------------------
with tab_model:
    skor = INFO["skor_test"]
    st.subheader(f"Model: {INFO['model']}")
    k1, k2, k3 = st.columns(3)
    k1.metric("Accuracy (data test)", f"{skor['accuracy']:.1%}")
    k2.metric("F1 macro (data test)", f"{skor['f1_macro']:.3f}")
    k3.metric("F1 kelas Macet", f"{skor['f1_macet']:.3f}")

    st.markdown(
        """
**Data.** Dikumpulkan sendiri dari TomTom Traffic Flow API setiap 15 menit di 12 ruas Jakarta
(17 Nov–7 Des 2026, 23.121 baris setelah cleaning), ditambah curah hujan dari Open-Meteo.

**Label.** Rasio kecepatan saat ini dibanding kecepatan normal: ≥ 0,75 Lancar, 0,50–0,75 Padat, < 0,50 Macet.

**Validasi.** Data dibagi berdasarkan waktu: latih 17–30 Nov, uji 1–7 Des. Pemilihan model memakai
cross validation k = 5 (`TimeSeriesSplit`), lalu data uji dipakai sekali untuk angka akhir.
"""
    )

    tabel_path = HERE / "tabel_perbandingan.csv"
    if tabel_path.exists():
        st.markdown("**Perbandingan model**")
        tabel = pd.read_csv(tabel_path).rename(columns={
            "model": "Model", "cv_accuracy": "CV accuracy", "cv_f1_macro": "CV F1 macro",
            "test_accuracy": "Test accuracy", "test_f1_macro": "Test F1 macro", "test_f1_macet": "Test F1 Macet",
        })
        st.dataframe(tabel, hide_index=True, width="stretch")

    kiri3, kanan3 = st.columns(2, gap="large")
    with kiri3:
        st.markdown("**Faktor paling berpengaruh (keseluruhan)**")
        fi = pd.Series(INFO["feature_importance"]).rename(
            {"ruas": "Ruas jalan", "jam": "Jam", "slot": "Slot 15 menit", "hari": "Hari",
             "precipitation_mm": "Curah hujan", "weekend": "Akhir pekan"}
        )
        df_fi = fi.rename("Kepentingan").reset_index().rename(columns={"index": "Faktor"})
        st.altair_chart(
            alt.Chart(df_fi).mark_bar(color=RAMBU, cornerRadiusEnd=3).encode(
                x=alt.X("Kepentingan:Q", axis=alt.Axis(format="%"), title=None),
                y=alt.Y("Faktor:N", sort="-x", title=None),
                tooltip=["Faktor", alt.Tooltip("Kepentingan:Q", format=".1%")],
            ).properties(height=210),
            width="stretch",
        )
    with kanan3:
        pred_path = HERE / "prediksi_test.parquet"
        if pred_path.exists():
            st.markdown("**Confusion matrix (data test)**")
            pt = pd.read_parquet(pred_path)
            cm = pd.crosstab(pt["label"], pt["prediksi"]).reindex(index=KELAS, columns=KELAS, fill_value=0)
            df_cm = cm.stack().rename("Jumlah").reset_index()
            df_cm.columns = ["Sebenarnya", "Prediksi", "Jumlah"]
            dasar = alt.Chart(df_cm).encode(
                x=alt.X("Prediksi:N", sort=KELAS), y=alt.Y("Sebenarnya:N", sort=KELAS)
            )
            st.altair_chart(
                (dasar.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="greens"), legend=None))
                 + dasar.mark_text(fontSize=14).encode(
                     text="Jumlah:Q",
                     color=alt.condition(alt.datum.Jumlah > 2000, alt.value("white"), alt.value("#2b2f33"))))
                .properties(height=210),
                width="stretch",
            )

    st.markdown(
        """
**Keterbatasan.**
- Hanya 12 ruas; tidak berlaku untuk seluruh jalan Jakarta.
- Data latih ±2 minggu; akurasi diperkirakan naik bila data dikumpulkan lebih lama.
- Model tidak tahu kejadian mendadak (kecelakaan, penutupan jalan, demonstrasi).
- Curah hujan diambil dari satu titik pusat kota.
- Sebagian data (terutama Kebon Jeruk Raya dan Tol Dalam Kota) sering tanpa data live dari TomTom,
  sehingga ruas tersebut cenderung terbaca lebih lancar.

**Etika.** Data berupa kecepatan rata-rata per ruas, tanpa data pribadi. Prediksi ditampilkan bersama
tingkat keyakinan dan bukan pengganti aplikasi navigasi real-time.
"""
    )
