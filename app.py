from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_NAME = (
    "Kuesioner Penelitian \u2013 Penerimaan Teknologi Robot Picobot dalam "
    "Menunjang Rehabilitasi Pasien Pasca Stroke  (Jawaban) - Form Responses 1.csv"
)

DROP_COLUMNS = {
    "timestamp",
    "nama",
    "dapat kuisioner ini dari siapa?",
    "dapat kuesioner ini dari siapa?",
}

LIKERT_MAP = {
    "sangat tidak setuju": 1.0,
    "tidak setuju": 2.0,
    "netral": 3.0,
    "setuju": 4.0,
    "sangat setuju": 5.0,
}

AGE_ORDER = [
    "Remaja (<20)",
    "Dewasa Muda (20-29)",
    "Dewasa (30-39)",
    "Dewasa Akhir (40-59)",
    "Lansia (≥60)",
    "Lainnya",
]


def find_default_csv() -> Path | None:
    """Return the default workspace CSV path, or the first CSV in app dir."""
    preferred = APP_DIR / DEFAULT_CSV_NAME
    if preferred.is_file():
        return preferred
    csv_files = sorted(APP_DIR.glob("*.csv"))
    return csv_files[0] if csv_files else None


def read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes across common encodings and delimiters."""
    if not raw_bytes:
        return pd.DataFrame()

    text = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise ValueError("Format encoding file CSV tidak dikenali.")

    df = pd.read_csv(io.StringIO(text))
    # Fallback for Indonesian Excel exports that use semicolon delimiters.
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(io.StringIO(text), sep=";")
    return df


@st.cache_data
def load_csv_from_path(file_path: str, mtime: float) -> pd.DataFrame:
    """Load and cache workspace CSV keyed by path and modification time."""
    del mtime
    return read_csv_bytes(Path(file_path).read_bytes())


@st.cache_data
def load_csv_from_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Load and cache an uploaded CSV payload."""
    return read_csv_bytes(raw_bytes)


def find_column(
    columns: list[str],
    exact_names: set[str],
    keyword_groups: list[tuple[str, ...]] | None = None,
) -> str | None:
    """Locate a column by normalized exact name or fallback keywords."""
    norm_map = {col.strip().lower(): col for col in columns}
    for target in exact_names:
        if target in norm_map:
            return norm_map[target]

    if keyword_groups:
        for keywords in keyword_groups:
            for col in columns:
                lower_col = col.strip().lower()
                if all(kw in lower_col for kw in keywords):
                    return col
    return None


def is_likert_series(series: pd.Series) -> bool:
    """Identify columns containing 1-5 numeric or Indonesian Likert labels."""
    non_null = series.dropna()
    if non_null.empty:
        return False

    text_vals = non_null.astype(str).str.strip()
    non_empty = text_vals[text_vals != ""]
    if non_empty.empty:
        return False

    lower_vals = non_empty.str.lower()
    is_text_likert = lower_vals.isin(LIKERT_MAP.keys())

    num_vals = pd.to_numeric(non_empty, errors="coerce")
    is_num_likert = num_vals.isin([1, 2, 3, 4, 5])

    valid_ratio = (is_text_likert | is_num_likert).mean()
    return bool(valid_ratio >= 0.8)


def parse_likert_series(series: pd.Series) -> pd.Series:
    """Convert mixed Likert text and numeric responses to float scores (1-5)."""
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = series.astype(str).str.strip().str.lower().map(LIKERT_MAP)
    combined = numeric.combine_first(mapped).clip(lower=1.0, upper=5.0)
    return combined.fillna(3.0).astype(float)


def categorize_age(value: object) -> str:
    """Group numeric ages and text age ranges into standard age brackets."""
    if pd.isna(value):
        return "Lainnya"

    text = str(value).strip()
    if not text:
        return "Lainnya"

    num = pd.to_numeric(text, errors="coerce")
    if pd.notna(num):
        if num < 20:
            return "Remaja (<20)"
        if num <= 29:
            return "Dewasa Muda (20-29)"
        if num <= 39:
            return "Dewasa (30-39)"
        if num <= 59:
            return "Dewasa Akhir (40-59)"
        return "Lansia (≥60)"

    norm = " ".join(text.lower().split()).replace(" - ", "-")
    if "<20" in norm or "< 20" in norm:
        return "Remaja (<20)"
    if "20-29" in norm:
        return "Dewasa Muda (20-29)"
    if "30-39" in norm:
        return "Dewasa (30-39)"
    if "40-59" in norm:
        return "Dewasa Akhir (40-59)"
    if "≥60" in norm or "≥ 60" in norm or ">=60" in norm or ">= 60" in norm or "60" in norm:
        return "Lansia (≥60)"
    return "Lainnya"


def prepare_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, str | None]]:
    """Clean column headers, drop PII columns, and extract TAM Likert columns."""
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()

    cols_to_drop = [col for col in df.columns if col.strip().lower() in DROP_COLUMNS]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    all_cols = list(df.columns)
    meta = {
        "usia": find_column(all_cols, {"usia", "umur"}),
        "jenis_kelamin": find_column(all_cols, {"jenis kelamin", "gender"}),
        "riwayat_keluarga": find_column(
            all_cols,
            {"apakah ada keluarga/kerabat dekat yang pernah atau sedang mengalami stroke?"},
            keyword_groups=[("keluarga", "stroke")],
        ),
        "pengalaman_robot": find_column(
            all_cols,
            {"apakah anda pernah melihat atau menggunakan alat rehabilitasi robotik sebelumnya?"},
            keyword_groups=[("alat rehabilitasi",), ("robotik",)],
        ),
    }

    reserved_cols = {col for col in meta.values() if col is not None}
    q_cols = [
        col for col in all_cols if col not in reserved_cols and is_likert_series(df[col])
    ]

    for col in q_cols:
        df[col] = parse_likert_series(df[col])

    if meta["usia"]:
        df["Kelompok Usia"] = df[meta["usia"]].apply(categorize_age)

    return df, q_cols, meta


def render_demografi_tab(df: pd.DataFrame, meta: dict[str, str | None]) -> None:
    st.header("Demografi Responden")
    col1, col2 = st.columns(2)

    with col1:
        if "Kelompok Usia" in df.columns:
            fig_usia = px.pie(
                df,
                names="Kelompok Usia",
                title="Distribusi Usia",
                category_orders={"Kelompok Usia": AGE_ORDER},
            )
            st.plotly_chart(fig_usia, width="stretch")
        else:
            st.info("Kolom Usia tidak ditemukan pada CSV.")

    with col2:
        jk_col = meta["jenis_kelamin"]
        if jk_col:
            fig_jk = px.histogram(
                df,
                x=jk_col,
                color=jk_col,
                title="Jenis Kelamin",
            )
            st.plotly_chart(fig_jk, width="stretch")
        else:
            st.info("Kolom Jenis Kelamin tidak ditemukan pada CSV.")

    col3, col4 = st.columns(2)
    with col3:
        stroke_col = meta["riwayat_keluarga"]
        if stroke_col:
            fig_stroke = px.pie(
                df,
                names=stroke_col,
                title="Riwayat Keluarga Terkait Stroke",
            )
            st.plotly_chart(fig_stroke, width="stretch")
        else:
            st.info("Kolom Riwayat Keluarga Terkait Stroke tidak ditemukan pada CSV.")

    with col4:
        robot_col = meta["pengalaman_robot"]
        if robot_col:
            fig_robot = px.pie(
                df,
                names=robot_col,
                title="Pengalaman Melihat/Menggunakan Alat Robotik",
            )
            st.plotly_chart(fig_robot, width="stretch")


def render_tam_tab(df: pd.DataFrame, q_cols: list[str]) -> None:
    st.header("Analisis Technology Acceptance Model (TAM)")
    st.markdown("Rata-rata Skor Jawaban Kuesioner (Skala 1-5)")

    mean_scores = df[q_cols].mean().reset_index()
    mean_scores.columns = ["Pertanyaan", "Rata-rata Skor"]
    mean_scores["Pertanyaan Pendek"] = mean_scores["Pertanyaan"].apply(
        lambda x: x[:55] + "..." if len(x) > 55 else x
    )

    fig_tam = px.bar(
        mean_scores,
        x="Rata-rata Skor",
        y="Pertanyaan Pendek",
        orientation="h",
        title="Skor Rata-rata Penerimaan PICOBOT",
        color="Rata-rata Skor",
        color_continuous_scale="Blues",
        hover_data={"Pertanyaan": True, "Pertanyaan Pendek": False, "Rata-rata Skor": ":.2f"},
        range_x=[1, 5],
    )
    chart_height = max(450, len(q_cols) * 38)
    fig_tam.update_layout(
        height=chart_height,
        yaxis_title="Pernyataan",
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(mean_scores["Pertanyaan Pendek"]))},
    )
    st.plotly_chart(fig_tam, width="stretch")

    with st.expander("Lihat tabel skor lengkap"):
        st.dataframe(
            mean_scores[["Pertanyaan", "Rata-rata Skor"]].round(2),
            width="stretch",
            hide_index=True,
        )


def render_clustering_tab(df: pd.DataFrame, q_cols: list[str]) -> None:
    st.header("Data Mining: Segmentasi Pengguna (K-Means Clustering)")
    st.markdown("Mengelompokkan responden berdasarkan pola jawaban kuesioner mereka.")

    if len(df) < 3:
        st.info("Minimal diperlukan 3 responden untuk menjalankan K-Means Clustering.")
        return

    scaled_features = StandardScaler().fit_transform(df[q_cols].values)
    n_distinct = len(np.unique(scaled_features, axis=0))
    if n_distinct < 2:
        st.info("Jawaban responden terlalu seragam untuk dibagi ke dalam klaster.")
        return

    n_clusters = min(3, n_distinct)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clustered = df.copy()
    clustered["Cluster"] = kmeans.fit_predict(scaled_features)

    cluster_means = clustered.groupby("Cluster")[q_cols].mean().mean(axis=1)
    sorted_clusters = list(cluster_means.sort_values().index)
    label_pool = (
        ["Klaster Ragu-ragu", "Klaster Antusias"]
        if n_clusters == 2
        else ["Klaster Ragu-ragu", "Klaster Netral", "Klaster Antusias"]
    )
    labels = dict(zip(sorted_clusters, label_pool))
    clustered["Profil Pengguna"] = clustered["Cluster"].map(labels)

    summary_counts = clustered["Profil Pengguna"].value_counts().reset_index()
    summary_counts.columns = ["Profil Pengguna", "Jumlah Responden"]
    st.dataframe(summary_counts, width="stretch", hide_index=True)

    if len(q_cols) >= 2:
        default_y_idx = len(q_cols) - 2 if len(q_cols) >= 3 else len(q_cols) - 1
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            x_col = st.selectbox("Pilih Pertanyaan Sumbu X", q_cols, index=0)
        with sel_col2:
            y_col = st.selectbox("Pilih Pertanyaan Sumbu Y", q_cols, index=default_y_idx)

        grouped_points = (
            clustered.groupby([x_col, y_col, "Profil Pengguna"])
            .size()
            .reset_index(name="Jumlah Responden")
        )
        fig_cluster = px.scatter(
            grouped_points,
            x=x_col,
            y=y_col,
            color="Profil Pengguna",
            size="Jumlah Responden",
            size_max=34,
            title="Sebaran Klaster Pengguna berdasarkan Pertanyaan Pilihan",
            labels={
                x_col: x_col[:45] + ("..." if len(x_col) > 45 else ""),
                y_col: y_col[:45] + ("..." if len(y_col) > 45 else ""),
            },
            range_x=[0.7, 5.3],
            range_y=[0.7, 5.3],
        )
        st.plotly_chart(fig_cluster, width="stretch")

    st.subheader("Karakteristik Tiap Klaster (Rata-rata Skor)")
    cluster_profile = clustered.groupby("Profil Pengguna")[q_cols].mean().T.round(2)
    st.dataframe(cluster_profile, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Dashboard PICOBOT", layout="wide")
    st.title("Dashboard Evaluasi Penerimaan Teknologi PICOBOT")
    st.markdown("Dibuat oleh: Cheva Satrio Utomo - 102062400031")

    uploaded_file = st.file_uploader(
        "Upload / Drop File CSV Kuesioner (opsional)",
        type=["csv"],
        help="Jika tidak mengunggah file, dashboard otomatis memakai CSV default dari workspace.",
    )

    raw_df = pd.DataFrame()
    source_label = ""

    if uploaded_file is not None:
        try:
            raw_df = load_csv_from_bytes(uploaded_file.getvalue())
            source_label = f"File diunggah: {uploaded_file.name}"
        except Exception as exc:
            st.error(f"Gagal membaca file CSV yang diunggah: {exc}")
            return
    else:
        default_csv = find_default_csv()
        if default_csv is None:
            st.warning(
                "Belum ada file CSV default di workspace. Silakan upload/drop file CSV kuesioner di atas."
            )
            return
        try:
            raw_df = load_csv_from_path(str(default_csv), default_csv.stat().st_mtime)
            source_label = f"Dataset default workspace: {default_csv.name}"
        except Exception as exc:
            st.error(f"Gagal membaca file CSV default: {exc}")
            return

    if raw_df.empty:
        st.warning("File CSV kosong. Silakan periksa isi file atau upload file CSV lain.")
        return

    df, q_cols, meta = prepare_data(raw_df)
    if not q_cols:
        st.error(
            "Tidak ditemukan kolom pertanyaan skala Likert (1-5 atau Sangat Tidak Setuju - Sangat Setuju) pada CSV ini."
        )
        return

    st.caption(f"{source_label} | {len(df)} responden | {len(q_cols)} item pertanyaan TAM")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Responden", f"{len(df)}")
    m2.metric("Jumlah Item Pernyataan", f"{len(q_cols)}")
    m3.metric("Rata-rata Skor TAM", f"{df[q_cols].mean().mean():.2f} / 5.00")

    tab1, tab2, tab3 = st.tabs(["Demografi", "Analisis TAM", "Data Mining (K-Means)"])
    with tab1:
        render_demografi_tab(df, meta)
    with tab2:
        render_tam_tab(df, q_cols)
    with tab3:
        render_clustering_tab(df, q_cols)


if __name__ == "__main__":
    main()
