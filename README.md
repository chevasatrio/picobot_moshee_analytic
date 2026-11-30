# Dashboard Evaluasi Penerimaan Teknologi PICOBOT MOSHEE

## 1. Konteks Proyek

- **Nama Proyek:** Dashboard Evaluasi Penerimaan Teknologi PICOBOT (Data Mining)
- **Tujuan:** Memenuhi output Laporan Akhir Magang Internal Bulan November 2026 (Tahap III).
- **Penulis:** Cheva Satrio Utomo (102062400031), S1 Sistem Informasi, Telkom University Surabaya.
- **Latar Belakang:** PICOBOT adalah robot fisioterapi engkel untuk pasien pasca stroke. Proyek ini mengolah data kuesioner (Technology Acceptance Model/TAM) menjadi *insight* segmentasi pengguna menggunakan metode CRISP-DM.
- **Metode Wajib:** CRISP-DM (*Cross-Industry Standard Process for Data Mining*).
- **Algoritma Utama:** K-Means Clustering (3 Klaster).
- **Tech Stack:** Python, Pandas, Scikit-Learn, Plotly, Streamlit, Ngrok (opsional untuk akses lokal).

---

## 2. Aturan Debugging dan Modifikasi (Guardrails)

Bagian ini wajib dipatuhi. Jika melakukan debugging, jangan mengubah poin-poin berikut agar hasil analisis tetap valid dan signifikan secara akademis.

1. **Dilarang Menghapus Algoritma K-Means:** Tab "Data Mining (K-Means)" adalah nilai jual utama proyek ini untuk tugas besar (Tubes) Data Mining. Jangan menggantinya dengan visualisasi biasa.
2. **Jumlah Klaster Tetap 3:** K-Means menggunakan `n_clusters=3` (Antusias, Netral, Ragu-ragu). Jangan mengubah jumlah klaster menjadi 2 atau 4 kecuali ada instruksi dosen pembimbing. Jika data terlalu sedikit (< 3 responden) atau terlalu seragam (< 3 pola unik), tampilkan pesan info, bukan fallback ke klaster lebih sedikit.
3. **Mapping Skala Likert Tidak Boleh Berubah:**
   - Teks ke Angka: Sangat Setuju (5), Setuju (4), Netral (3), Tidak Setuju (2), Sangat Tidak Setuju (1).
   - Mapping dilakukan case-insensitive dan strip spasi untuk menangani variasi format.
   - Nilai kosong/NaN wajib diisi dengan angka 3 (Netral).
4. **Kolom yang Wajib Dihapus (Drop Columns):** `Timestamp`, `Nama`, dan `Dapat kuisioner ini dari siapa?` / `Dapat kuesioner ini dari siapa?`. Alasan: privasi responden dan tidak relevan untuk analisis data.
5. **Keamanan Token Ngrok:** Jangan pernah menuliskan token Ngrok secara hardcode di dalam file `app.py`. Gunakan environment variable `NGROK_AUTHTOKEN` via file `.env` atau Colab Secrets.
6. **Struktur Tab Dashboard:** Minimal 3 tab inti: `Demografi`, `Analisis TAM`, `Data Mining (K-Means)`. Tab tambahan `Kesimpulan` diperbolehkan. Jangan menggabung atau mengurangi tab inti agar laporan sesuai dengan Bab III dan IV.

---

## 3. Alur Data (CRISP-DM)

Berikut alur logika yang wajib dipertahankan saat troubleshooting:

1. **Data Preparation:**
   - Membaca CSV dari workspace (default) atau dari file yang di-upload pengguna di dashboard.
   - Menghapus kolom non-analitis (Timestamp, Nama, referral).
   - Mendeteksi kolom pertanyaan Likert secara otomatis (kolom dengan 80%+ respons berupa skala 1-5 atau teks Likert).
   - Melakukan mapping teks Likert menjadi angka numerik (case-insensitive).
   - Mengelompokkan usia menjadi 5 kategori (Remaja, Dewasa Muda, Dewasa, Dewasa Akhir, Lansia) dan mendukung format campuran (rentang teks dan angka langsung).

2. **Modeling:**
   - Mengambil semua kolom pertanyaan kuesioner yang terdeteksi sebagai Likert.
   - Melakukan `StandardScaler` (wajib untuk K-Means agar skala seragam).
   - Melakukan fitting K-Means dengan `n_clusters=3` tetap.
   - Memberi label klaster berdasarkan rata-rata skor total (terendah = Ragu-ragu, tengah = Netral, tertinggi = Antusias).

3. **Evaluation:**
   - Tab Kesimpulan menampilkan interpretasi skor per konstruk TAM (Perceived Usefulness, Perceived Ease of Use, Social Influence, Facilitating Conditions, Behavioral Intention).
   - Menampilkan distribusi klaster dan segmen dominan.
   - Menyediakan rekomendasi otomatis berbasis tingkat penerimaan.

4. **Deployment:**
   - **Streamlit Community Cloud:** Push ke GitHub, hubungkan repo di share.streamlit.io, entry point `app.py`.
   - **Lokal + Ngrok:** Jalankan `run_ngrok.py` yang menjalankan Streamlit di background dan membuka tunnel Ngrok otomatis.

---

## 4. Struktur File

```
dashboard_picobot/
  app.py               # Aplikasi Streamlit utama
  run_ngrok.py          # Launcher lokal Streamlit + Ngrok tunnel
  requirements.txt      # Dependensi Python untuk pip install
  .gitignore            # Mengecualikan .venv, __pycache__, .env
  README.md             # Dokumen ini
  *.csv                 # File data kuesioner (opsional, bisa di-upload via dashboard)
```

---

## 5. Cara Menjalankan

### A. Deploy ke Streamlit Community Cloud (Rekomendasi)

1. Push seluruh file ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan repo `chevasatrio/picobot_moshee_analytic`.
3. Set entry point ke `app.py`, branch `main`.
4. Dashboard live. Pengguna bisa upload CSV langsung di halaman dashboard.

### B. Jalankan Lokal

```bash
py -3 -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
streamlit run app.py
```

### C. Jalankan Lokal + Ngrok (Akses Publik Sementara)

```bash
pip install pyngrok
set NGROK_AUTHTOKEN=token_anda_di_sini
python run_ngrok.py
```

---

## 6. Troubleshooting

- **Dashboard menampilkan "Belum ada file CSV default":** Pastikan file CSV ada di folder yang sama dengan `app.py`, atau upload CSV via widget di dashboard.
- **"Tidak ditemukan kolom pertanyaan skala Likert":** Pastikan CSV memiliki kolom dengan respons berupa angka 1-5 atau teks Likert (Sangat Setuju, Setuju, Netral, Tidak Setuju, Sangat Tidak Setuju).
- **"Minimal diperlukan 3 responden":** Data terlalu sedikit atau terlalu seragam untuk K-Means 3 klaster. Tambah jumlah responden.
- **Error Plotly/encoding:** Dashboard mendukung encoding UTF-8, UTF-8 BOM, CP1252, dan Latin1. Jika CSV dari Excel Indonesia menggunakan delimiter titik koma, dashboard menangani otomatis.
- **Ngrok session expired:** Batas Ngrok gratis sekitar 2 jam. Jalankan ulang `run_ngrok.py`.

---

*Dokumen ini dibuat sebagai acuan tunggal (Single Source of Truth) untuk pengerjaan Dashboard Magang PICOBOT Bulan November 2026.*
