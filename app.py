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
    "Lansia (\u226560)",
    "Lainnya",
]

TAM_CONSTRUCTS = {
    "Perceived Usefulness (Persepsi Kemanfaatan)": [
        "bermanfaat",
        "mempercepat",
        "konsisten",
        "berguna",
    ],
    "Perceived Ease of Use (Persepsi Kemudahan)": [
        "mudah dioperasikan",
        "mudah dipahami",
        "tidak dibutuhkan usaha",
        "sederhana",
    ],
    "Social Influence (Pengaruh Sosial)": [
        "keluarga saya menyarankan",
        "pendamping",
        "citra",
    ],
    "Facilitating Conditions (Kondisi Fasilitas)": [
        "fasilitas kesehatan",
        "bantuan teknis",
        "sarana yang memadai",
    ],
    "Behavioral Intention (Niat Penggunaan)": [
        "bersedia menggunakan",
        "merekomendasikan",
        "mencari informasi",
    ],
}


def find_default_csv() -> Path | None:
    preferred = APP_DIR / DEFAULT_CSV_NAME
    if preferred.is_file():
        return preferred
    csv_files = sorted(APP_DIR.glob("*.csv"))
    return csv_files[0] if csv_files else None


def read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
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
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(io.StringIO(text), sep=";")
    return df


@st.cache_data
def load_csv_from_path(file_path: str, mtime: float) -> pd.DataFrame:
    del mtime
    return read_csv_bytes(Path(file_path).read_bytes())


@st.cache_data
def load_csv_from_bytes(raw_bytes: bytes) -> pd.DataFrame:
    return read_csv_bytes(raw_bytes)


def find_column(
    columns: list[str],
    exact_names: set[str],
    keyword_groups: list[tuple[str, ...]] | None = None,
) -> str | None:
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
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = series.astype(str).str.strip().str.lower().map(LIKERT_MAP)
    combined = numeric.combine_first(mapped).clip(lower=1.0, upper=5.0)
    return combined.fillna(3.0).astype(float)


def categorize_age(value: object) -> str:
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
        return "Lansia (\u226560)"

    norm = " ".join(text.lower().split()).replace(" - ", "-")
    if "<20" in norm or "< 20" in norm:
        return "Remaja (<20)"
    if "20-29" in norm:
        return "Dewasa Muda (20-29)"
    if "30-39" in norm:
        return "Dewasa (30-39)"
    if "40-59" in norm:
        return "Dewasa Akhir (40-59)"
    if "\u226560" in norm or "\u2265 60" in norm or ">=60" in norm or ">= 60" in norm or "60" in norm:
        return "Lansia (\u226560)"
    return "Lainnya"


def prepare_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, str | None]]:
    df = raw_df.copy()
    df.columns = df.columns.astype(str).str.strip()

    cols_to_drop = [col for col in df.columns if col.strip().lower() in DROP_COLUMNS]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    all_cols = list(df.columns)
    meta = {
        "usia": find_column(all_cols, {"usia", "umur"}),
        "jenis_kelamin": find_column(all_cols, {"jenis kelamin", "gender"}),
        "pernah_stroke": find_column(
            all_cols,
            set(),
            keyword_groups=[("pernah", "mengalami", "stroke")],
        ),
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


def classify_construct(col_name: str) -> str:
    lower = col_name.lower()
    for construct, keywords in TAM_CONSTRUCTS.items():
        if any(kw in lower for kw in keywords):
            return construct
    return "Lainnya"


def interpret_score(score: float) -> tuple[str, str]:
    if score >= 4.2:
        return "Sangat Tinggi", "success"
    if score >= 3.4:
        return "Tinggi", "success"
    if score >= 2.6:
        return "Sedang", "warning"
    if score >= 1.8:
        return "Rendah", "error"
    return "Sangat Rendah", "error"


def run_clustering(df: pd.DataFrame, q_cols: list[str]) -> pd.DataFrame | None:
    if len(df) < 3:
        return None

    scaled_features = StandardScaler().fit_transform(df[q_cols].values)
    n_distinct = len(np.unique(scaled_features, axis=0))
    if n_distinct < 3:
        return None

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clustered = df.copy()
    clustered["Cluster"] = kmeans.fit_predict(scaled_features)

    cluster_means = clustered.groupby("Cluster")[q_cols].mean().mean(axis=1)
    sorted_clusters = list(cluster_means.sort_values().index)
    labels = {
        sorted_clusters[0]: "Klaster Ragu-ragu",
        sorted_clusters[1]: "Klaster Netral",
        sorted_clusters[2]: "Klaster Antusias",
    }
    clustered["Profil Pengguna"] = clustered["Cluster"].map(labels)
    return clustered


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
            st.plotly_chart(fig_usia, use_container_width=True)
        else:
            st.info("Kolom Usia tidak ditemukan pada CSV.")

    with col2:
        jk_col = meta["jenis_kelamin"]
        if jk_col:
            fig_jk = px.histogram(df, x=jk_col, color=jk_col, title="Jenis Kelamin")
            st.plotly_chart(fig_jk, use_container_width=True)
        else:
            st.info("Kolom Jenis Kelamin tidak ditemukan pada CSV.")

    col3, col4 = st.columns(2)
    with col3:
        stroke_col = meta["riwayat_keluarga"]
        if stroke_col:
            fig_stroke = px.pie(df, names=stroke_col, title="Riwayat Keluarga Terkait Stroke")
            st.plotly_chart(fig_stroke, use_container_width=True)
        else:
            st.info("Kolom Riwayat Keluarga Terkait Stroke tidak ditemukan pada CSV.")

    with col4:
        robot_col = meta["pengalaman_robot"]
        if robot_col:
            fig_robot = px.pie(df, names=robot_col, title="Pengalaman Melihat/Menggunakan Alat Robotik")
            st.plotly_chart(fig_robot, use_container_width=True)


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
    st.plotly_chart(fig_tam, use_container_width=True)

    with st.expander("Lihat tabel skor lengkap"):
        st.dataframe(
            mean_scores[["Pertanyaan", "Rata-rata Skor"]].round(2),
            use_container_width=True,
            hide_index=True,
        )


def render_clustering_tab(df: pd.DataFrame, q_cols: list[str], clustered: pd.DataFrame | None) -> None:
    st.header("Data Mining: Segmentasi Pengguna (K-Means Clustering)")
    st.markdown("Mengelompokkan responden berdasarkan pola jawaban kuesioner mereka.")

    if clustered is None:
        st.info(
            "Minimal diperlukan 3 responden dengan variasi jawaban yang cukup "
            "untuk menjalankan K-Means Clustering (3 klaster)."
        )
        return

    summary_counts = clustered["Profil Pengguna"].value_counts().reset_index()
    summary_counts.columns = ["Profil Pengguna", "Jumlah Responden"]
    st.dataframe(summary_counts, use_container_width=True, hide_index=True)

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
        st.plotly_chart(fig_cluster, use_container_width=True)

    st.subheader("Karakteristik Tiap Klaster (Rata-rata Skor)")
    cluster_profile = clustered.groupby("Profil Pengguna")[q_cols].mean().T.round(2)
    st.dataframe(cluster_profile, use_container_width=True)


def render_kesimpulan_tab(
    df: pd.DataFrame,
    q_cols: list[str],
    meta: dict[str, str | None],
    clustered: pd.DataFrame | None,
) -> None:
    st.header("Kesimpulan Analisis")

    overall_mean = df[q_cols].mean().mean()
    level, level_type = interpret_score(overall_mean)

    st.subheader("1. Tingkat Penerimaan Keseluruhan")
    kol1, kol2 = st.columns([1, 2])
    with kol1:
        st.metric("Skor TAM Keseluruhan", f"{overall_mean:.2f} / 5.00")
    with kol2:
        if level_type == "success":
            st.success(f"Tingkat penerimaan: **{level}**")
        elif level_type == "warning":
            st.warning(f"Tingkat penerimaan: **{level}**")
        else:
            st.error(f"Tingkat penerimaan: **{level}**")

    st.markdown(
        f"Dari **{len(df)} responden** dan **{len(q_cols)} item pernyataan** kuesioner TAM, "
        f"rata-rata skor keseluruhan sebesar **{overall_mean:.2f}** menunjukkan bahwa tingkat "
        f"penerimaan teknologi PICOBOT berada pada kategori **{level}**."
    )

    st.subheader("2. Analisis Per Konstruk TAM")
    construct_data = []
    for construct, keywords in TAM_CONSTRUCTS.items():
        matched_cols = [
            col for col in q_cols
            if any(kw in col.lower() for kw in keywords)
        ]
        if matched_cols:
            mean_val = df[matched_cols].mean().mean()
            lvl, _ = interpret_score(mean_val)
            construct_data.append({
                "Konstruk TAM": construct,
                "Jumlah Item": len(matched_cols),
                "Rata-rata Skor": round(mean_val, 2),
                "Kategori": lvl,
            })

    unmatched = [col for col in q_cols if classify_construct(col) == "Lainnya"]
    if unmatched:
        mean_val = df[unmatched].mean().mean()
        lvl, _ = interpret_score(mean_val)
        construct_data.append({
            "Konstruk TAM": "Item Lainnya",
            "Jumlah Item": len(unmatched),
            "Rata-rata Skor": round(mean_val, 2),
            "Kategori": lvl,
        })

    if construct_data:
        construct_df = pd.DataFrame(construct_data)
        st.dataframe(construct_df, use_container_width=True, hide_index=True)

        fig_construct = px.bar(
            construct_df,
            x="Rata-rata Skor",
            y="Konstruk TAM",
            orientation="h",
            color="Rata-rata Skor",
            color_continuous_scale="Blues",
            range_x=[1, 5],
            title="Perbandingan Skor Antar Konstruk TAM",
        )
        fig_construct.update_layout(height=max(300, len(construct_data) * 55))
        st.plotly_chart(fig_construct, use_container_width=True)

        if construct_data:
            sorted_constructs = sorted(construct_data, key=lambda x: x["Rata-rata Skor"], reverse=True)
            top = sorted_constructs[0]
            bottom = sorted_constructs[-1]
            st.markdown(
                f"Konstruk dengan skor tertinggi adalah **{top['Konstruk TAM']}** "
                f"({top['Rata-rata Skor']:.2f}), sedangkan skor terendah pada "
                f"**{bottom['Konstruk TAM']}** ({bottom['Rata-rata Skor']:.2f})."
            )

    st.subheader("3. Hasil Segmentasi K-Means (3 Klaster)")
    if clustered is not None:
        profile_counts = clustered["Profil Pengguna"].value_counts()
        total = len(clustered)
        dominant = profile_counts.idxmax()
        dominant_pct = profile_counts.max() / total * 100

        for profil in ["Klaster Antusias", "Klaster Netral", "Klaster Ragu-ragu"]:
            if profil in profile_counts.index:
                count = profile_counts[profil]
                pct = count / total * 100
                profil_mean = clustered[clustered["Profil Pengguna"] == profil][q_cols].mean().mean()
                st.markdown(
                    f"- **{profil}**: {count} responden ({pct:.1f}%), "
                    f"rata-rata skor {profil_mean:.2f}"
                )

        st.markdown(
            f"\nSegmen dominan adalah **{dominant}** dengan **{dominant_pct:.1f}%** dari total responden. "
            f"{'Mayoritas responden menunjukkan sikap positif terhadap PICOBOT.' if 'Antusias' in dominant else ''}"
            f"{'Mayoritas responden masih bersikap netral, menandakan perlunya edukasi lebih lanjut.' if 'Netral' in dominant else ''}"
            f"{'Mayoritas responden masih ragu, menandakan perlunya strategi peningkatan kepercayaan.' if 'Ragu' in dominant else ''}"
        )
    else:
        st.info("Data tidak cukup untuk menjalankan K-Means Clustering (3 klaster).")

    st.subheader("4. Temuan Demografis")
    findings = []
    if "Kelompok Usia" in df.columns:
        dominant_age = df["Kelompok Usia"].value_counts().idxmax()
        dominant_age_pct = df["Kelompok Usia"].value_counts().max() / len(df) * 100
        findings.append(
            f"Kelompok usia terbanyak: **{dominant_age}** ({dominant_age_pct:.1f}%)"
        )

    jk_col = meta["jenis_kelamin"]
    if jk_col and jk_col in df.columns:
        dominant_gender = df[jk_col].value_counts().idxmax()
        dominant_gender_pct = df[jk_col].value_counts().max() / len(df) * 100
        findings.append(
            f"Jenis kelamin terbanyak: **{dominant_gender}** ({dominant_gender_pct:.1f}%)"
        )

    stroke_col = meta["riwayat_keluarga"]
    if stroke_col and stroke_col in df.columns:
        ya_count = df[stroke_col].astype(str).str.strip().str.lower().isin(["ya", "yes"]).sum()
        ya_pct = ya_count / len(df) * 100
        findings.append(
            f"Responden dengan riwayat keluarga stroke: **{ya_count}** orang ({ya_pct:.1f}%)"
        )

    if findings:
        for f in findings:
            st.markdown(f"- {f}")
    else:
        st.info("Data demografis tidak tersedia pada CSV ini.")

    st.subheader("5. Rekomendasi")
    if overall_mean >= 3.4:
        st.markdown(
            "- Tingkat penerimaan yang **tinggi** menunjukkan PICOBOT dinilai positif oleh responden.\n"
            "- Lanjutkan sosialisasi kepada kelompok usia dan segmen yang belum terjangkau.\n"
            "- Perkuat aspek konstruk dengan skor terendah untuk meningkatkan penerimaan secara merata."
        )
    else:
        st.markdown(
            "- Tingkat penerimaan yang **belum optimal** menandakan perlunya peningkatan pemahaman responden.\n"
            "- Fokuskan edukasi pada konstruk TAM dengan skor terendah.\n"
            "- Lakukan demo langsung kepada kelompok responden yang masih ragu untuk meningkatkan perceived usefulness."
        )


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
            "Tidak ditemukan kolom pertanyaan skala Likert (1-5 atau Sangat Tidak Setuju "
            "sampai Sangat Setuju) pada CSV ini."
        )
        return

    clustered = run_clustering(df, q_cols)

    st.caption(f"{source_label} | {len(df)} responden | {len(q_cols)} item pertanyaan TAM")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Responden", f"{len(df)}")
    m2.metric("Jumlah Item Pernyataan", f"{len(q_cols)}")
    m3.metric("Rata-rata Skor TAM", f"{df[q_cols].mean().mean():.2f} / 5.00")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Demografi",
        "Analisis TAM",
        "Data Mining (K-Means)",
        "Kesimpulan",
    ])
    with tab1:
        render_demografi_tab(df, meta)
    with tab2:
        render_tam_tab(df, q_cols)
    with tab3:
        render_clustering_tab(df, q_cols, clustered)
    with tab4:
        render_kesimpulan_tab(df, q_cols, meta, clustered)


if __name__ == "__main__":
    main()
