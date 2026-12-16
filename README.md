# Prediksi Kemacetan Jakarta

Aplikasi web (Streamlit) untuk merencanakan jam berangkat di 12 koridor utama Jakarta.
Model XGBoost memprediksi kondisi lalu lintas (Lancar / Padat / Macet) dari jam, hari, ruas, dan curah hujan.

Final Project Artificial Intelligence (COMP6065001), BINUS School of Computer Science.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `model.pkl` | Model XGBoost hasil tuning (dari notebook `07_tuning_final`) |
| `model_info.json` | Daftar fitur, urutan kelas, skor test, feature importance, versi library |
| `points.csv` | Nama dan koordinat 12 ruas jalan |
| `tabel_perbandingan.csv` | Perbandingan Logistic Regression, Random Forest, XGBoost |
| `prediksi_test.parquet` | Prediksi model di data test (untuk confusion matrix) |
| `requirements.txt` | Library yang dibutuhkan (versi sama dengan Google Colab) |
| `.streamlit/config.toml` | Tema dan pengaturan server |

## Menjalankan di komputer sendiri

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501 di browser.

## Fitur

- **Prediksi**: kondisi + tingkat keyakinan untuk ruas, tanggal, jam, dan cuaca yang dipilih.
- **Jam berangkat terbaik**: skor risiko per 15 menit dalam rentang ±2 jam.
- **Simulasi cuaca**: perbandingan kering, gerimis, hujan, hujan lebat.
- **Penjelasan prediksi**: kontribusi tiap faktor (SHAP bawaan XGBoost).
- **Rencana mingguan**: heatmap risiko hari × jam untuk satu ruas.
- **Peta 12 ruas**: kondisi semua ruas pada waktu yang dipilih.
- **Tentang model**: metrik, perbandingan model, confusion matrix, keterbatasan, etika.

Skor risiko = peluang Padat × 50 + peluang Macet × 100 (0–100).

## Mengganti model

Latih ulang di notebook `07_tuning_final`, lalu ganti `model.pkl`, `model_info.json`,
`tabel_perbandingan.csv`, dan `prediksi_test.parquet` dengan file baru dari `output/model/`.
Kode aplikasi tidak perlu diubah selama daftar fitur tetap sama.
