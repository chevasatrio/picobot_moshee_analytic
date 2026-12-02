from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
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


INK = "#12313A"
MUTED = "#5E7378"
TEAL = "#1F8A8A"
AMBER = "#E0A030"
ROSE = "#C8553D"
FONT = "Plus Jakarta Sans, Segoe UI, sans-serif"

CLUSTER_ORDER = ["Klaster Antusias", "Klaster Netral", "Klaster Ragu-ragu"]
CLUSTER_COLORS = {"Klaster Antusias": TEAL, "Klaster Netral": AMBER, "Klaster Ragu-ragu": ROSE}
CLUSTER_NOTE = {
    "Klaster Antusias": "Skor tinggi di hampir semua aspek. Siap mencoba PICOBOT.",
    "Klaster Netral": "Belum condong ke mana pun. Butuh contoh nyata dan edukasi.",
    "Klaster Ragu-ragu": "Skor paling rendah. Butuh demo langsung dan rasa aman.",
}
LIKERT_LABELS = {1: "Sangat tidak setuju", 2: "Tidak setuju", 3: "Netral", 4: "Setuju", 5: "Sangat setuju"}
LIKERT_COLORS = [ROSE, "#E39A7F", "#D5DCDC", "#7FBDBD", TEAL]
CATEGORY_COLORS = [TEAL, AMBER, ROSE, "#5B7DB1", "#8A6FA8", "#9AA5A5"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea {{ font-family: {FONT}; }}
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-symbols"] {{
  font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
footer {{ visibility: hidden; }}
.hero {{ background: linear-gradient(120deg, {INK} 0%, #1B4F57 100%); color: #fff;
  border-radius: 18px; padding: 28px 32px; margin-bottom: 18px; }}
.hero h1 {{ font-size: 1.9rem; font-weight: 800; margin: 0 0 6px 0; color: #fff; padding: 0; }}
.hero p {{ margin: 0; color: #C9E3E3; font-size: 0.98rem; max-width: 62ch; line-height: 1.55; }}
.hero .by {{ margin-top: 14px; font-size: 0.82rem; color: #9CC7C7; }}
.kpi {{ background: #fff; border: 1px solid #E1E8E8; border-radius: 14px; padding: 16px 18px; height: 100%; }}
.kpi .v {{ font-size: 1.7rem; font-weight: 800; color: {INK}; line-height: 1.15; }}
.kpi .l {{ font-size: 0.85rem; color: {MUTED}; margin-top: 2px; }}
.ccard {{ background: #fff; border: 1px solid #E1E8E8; border-left: 6px solid var(--c);
  border-radius: 14px; padding: 16px 18px; height: 100%; }}
.ccard .n {{ font-weight: 700; color: {INK}; font-size: 1.02rem; }}
.ccard .v {{ font-size: 1.9rem; font-weight: 800; color: var(--c); line-height: 1.2; }}
.ccard .s {{ color: {MUTED}; font-size: 0.85rem; line-height: 1.5; }}
.insight {{ background: #F1F7F7; border-radius: 12px; padding: 14px 16px; color: {INK}; line-height: 1.55; margin-bottom: 8px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid #E1E8E8; }}
.stTabs [data-baseweb="tab"] {{ height: 44px; padding: 0 18px; border-radius: 10px 10px 0 0; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: {TEAL}; }}
section[data-testid="stSidebar"] {{ background: #F1F6F6; }}
section[data-testid="stSidebar"] > div {{ overflow-x: hidden; }}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{ padding: 12px; }}
section[data-testid="stSidebar"] h3 {{ font-size: 1.05rem; font-weight: 700; margin-top: 0.4rem; }}
@media (max-width: 640px) {{ .hero {{ padding: 20px; }} .hero h1 {{ font-size: 1.45rem; }} }}
</style>
"""


def shorten(text: str, n: int = 52) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT, color=INK, size=13),
        margin=dict(l=10, r=10, t=56, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=16)),
        legend=dict(orientation="h", yanchor="top", y=-0.08, x=0),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


def construct_scores(df: pd.DataFrame, q_cols: list[str]) -> pd.DataFrame:
    rows = []
    for construct, keywords in TAM_CONSTRUCTS.items():
        cols = [c for c in q_cols if any(kw in c.lower() for kw in keywords)]
        if cols:
            mean_val = df[cols].mean().mean()
            rows.append({
                "Konstruk TAM": construct,
                "Singkat": construct.split(" (")[0],
                "Jumlah Item": len(cols),
                "Rata-rata Skor": round(mean_val, 2),
                "Kategori": interpret_score(mean_val)[0],
            })
    others = [c for c in q_cols if classify_construct(c) == "Lainnya"]
    if others:
        mean_val = df[others].mean().mean()
        rows.append({
            "Konstruk TAM": "Item Lainnya",
            "Singkat": "Item Lainnya",
            "Jumlah Item": len(others),
            "Rata-rata Skor": round(mean_val, 2),
            "Kategori": interpret_score(mean_val)[0],
        })
    return pd.DataFrame(rows)


def add_pca(clustered: pd.DataFrame, q_cols: list[str]) -> pd.DataFrame:
    """PCA hanya untuk visualisasi 2D. Klaster tetap berasal dari K-Means pada semua item."""
    out = clustered.copy()
    scaled = StandardScaler().fit_transform(out[q_cols].values)
    comps = PCA(n_components=2, random_state=42).fit_transform(scaled)
    out["PC1"], out["PC2"] = comps[:, 0], comps[:, 1]
    return out


def render_demografi_tab(df: pd.DataFrame, meta: dict[str, str | None]) -> None:
    st.subheader("Siapa yang mengisi kuesioner?")
    st.caption("Arahkan kursor ke grafik untuk melihat jumlah. Klik legenda untuk menyembunyikan kategori.")

    def donut(col: str, title: str, order: list[str] | None = None) -> go.Figure:
        counts = df[col].astype(str).str.strip().value_counts().reset_index()
        counts.columns = [col, "Jumlah"]
        if order:
            counts[col] = pd.Categorical(counts[col], categories=order, ordered=True)
            counts = counts.sort_values(col)
        fig = px.pie(counts, names=col, values="Jumlah", hole=0.58, title=title,
                     color_discrete_sequence=CATEGORY_COLORS)
        fig.update_traces(textinfo="percent", sort=False,
                          hovertemplate="%{label}<br>%{value} responden (%{percent})<extra></extra>")
        return style_fig(fig, 340)

    c1, c2 = st.columns(2)
    with c1:
        if "Kelompok Usia" in df.columns:
            st.plotly_chart(donut("Kelompok Usia", "Kelompok usia", AGE_ORDER), width="stretch")
        else:
            st.info("Kolom Usia tidak ditemukan pada CSV.")
    with c2:
        if meta["jenis_kelamin"]:
            st.plotly_chart(donut(meta["jenis_kelamin"], "Jenis kelamin"), width="stretch")
        else:
            st.info("Kolom Jenis Kelamin tidak ditemukan pada CSV.")

    c3, c4 = st.columns(2)
    with c3:
        if meta["riwayat_keluarga"]:
            st.plotly_chart(donut(meta["riwayat_keluarga"], "Ada keluarga/kerabat dengan stroke"),
                            width="stretch")
        else:
            st.info("Kolom riwayat keluarga stroke tidak ditemukan pada CSV.")
    with c4:
        if meta["pengalaman_robot"]:
            st.plotly_chart(donut(meta["pengalaman_robot"], "Pernah melihat/memakai alat rehabilitasi robotik"),
                            width="stretch")


def render_tam_tab(df: pd.DataFrame, q_cols: list[str]) -> None:
    st.subheader("Bagaimana responden menilai PICOBOT?")
    cons = construct_scores(df, q_cols)

    left, right = st.columns([1, 1])
    with left:
        if len(cons) >= 3:
            labels = list(cons["Singkat"]) + [cons["Singkat"].iloc[0]]
            vals = list(cons["Rata-rata Skor"]) + [cons["Rata-rata Skor"].iloc[0]]
            fig = go.Figure(go.Scatterpolar(r=vals, theta=labels, fill="toself", line=dict(color=TEAL, width=3),
                                            fillcolor="rgba(31,138,138,0.25)",
                                            hovertemplate="%{theta}: %{r:.2f}<extra></extra>"))
            fig.update_layout(title="Profil skor per konstruk TAM",
                              polar=dict(radialaxis=dict(range=[1, 5], tickvals=[1, 2, 3, 4, 5])),
                              showlegend=False)
            st.plotly_chart(style_fig(fig, 400), width="stretch")
    with right:
        fig = px.bar(cons.sort_values("Rata-rata Skor"), x="Rata-rata Skor", y="Singkat", orientation="h",
                     text="Rata-rata Skor", range_x=[1, 5], title="Skor rata-rata tiap konstruk",
                     hover_data={"Kategori": True, "Jumlah Item": True, "Singkat": False})
        fig.update_traces(marker_color=TEAL, textposition="outside")
        fig.update_layout(yaxis_title=None)
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    st.markdown("#### Telusuri per pernyataan")
    f1, f2 = st.columns([2, 1])
    with f1:
        pilihan = ["Semua konstruk"] + list(cons["Konstruk TAM"])
        konstruk = st.selectbox("Konstruk", pilihan)
    with f2:
        urut = st.radio("Urutkan", ["Tertinggi", "Terendah"], horizontal=True)

    if konstruk == "Semua konstruk":
        items = q_cols
    elif konstruk == "Item Lainnya":
        items = [c for c in q_cols if classify_construct(c) == "Lainnya"]
    else:
        kws = TAM_CONSTRUCTS[konstruk]
        items = [c for c in q_cols if any(kw in c.lower() for kw in kws)]

    means = df[items].mean().sort_values(ascending=(urut == "Terendah")).reset_index()
    means.columns = ["Pertanyaan", "Skor"]
    means["Label"] = means["Pertanyaan"].apply(lambda x: shorten(x, 70))
    fig = px.bar(means, x="Skor", y="Label", orientation="h", range_x=[1, 5], text=means["Skor"].round(2),
                 color="Skor", color_continuous_scale=[ROSE, AMBER, TEAL], range_color=[1, 5],
                 hover_data={"Pertanyaan": True, "Label": False, "Skor": ":.2f"})
    fig.update_layout(yaxis=dict(autorange="reversed", title=None), coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig, max(300, len(items) * 44)), width="stretch")

    st.markdown("#### Sebaran jawaban satu pernyataan")
    stmt = st.selectbox("Pilih pernyataan", items, format_func=lambda x: shorten(x, 110))
    dist = df[stmt].round().astype(int).value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0) * 100
    dist_df = pd.DataFrame({"Jawaban": [LIKERT_LABELS[i] for i in dist.index], "Persen": dist.values.round(1)})
    fig = px.bar(dist_df, x="Jawaban", y="Persen", color="Jawaban", text="Persen",
                 color_discrete_sequence=LIKERT_COLORS, title=None)
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, yaxis_title="Persen responden", xaxis_title=None)
    st.plotly_chart(style_fig(fig, 320), width="stretch")

    with st.expander("Lihat tabel skor lengkap"):
        st.dataframe(df[q_cols].mean().round(2).rename("Rata-rata Skor").reset_index().rename(
            columns={"index": "Pertanyaan"}), width="stretch", hide_index=True)


def render_clustering_tab(df: pd.DataFrame, q_cols: list[str], clustered: pd.DataFrame | None,
                          view: pd.DataFrame | None) -> None:
    st.subheader("Segmentasi pengguna dengan K-Means (3 klaster)")
    st.caption("Responden dikelompokkan dari pola jawaban pada seluruh item kuesioner, bukan dari satu pertanyaan.")

    if clustered is None or view is None:
        st.info("Minimal diperlukan 3 responden dengan variasi jawaban yang cukup "
                "untuk menjalankan K-Means Clustering (3 klaster).")
        return

    total = len(clustered)
    cols = st.columns(3)
    for col, profil in zip(cols, CLUSTER_ORDER):
        sub = clustered[clustered["Profil Pengguna"] == profil]
        with col:
            st.markdown(
                f'<div class="ccard" style="--c:{CLUSTER_COLORS[profil]}">'
                f'<div class="n">{profil}</div>'
                f'<div class="v">{len(sub)} <span style="font-size:1rem;font-weight:600">responden ({len(sub) / total * 100:.0f}%)</span></div>'
                f'<div class="s">Rata-rata skor {sub[q_cols].mean().mean():.2f} / 5. {CLUSTER_NOTE[profil]}</div></div>',
                unsafe_allow_html=True,
            )
    if len(view) != total:
        st.caption(f"Grafik di bawah menampilkan {len(view)} dari {total} responden sesuai filter di sidebar. "
                   "Klaster tetap dihitung dari seluruh responden.")

    st.markdown("#### Peta responden")
    mode = st.radio("Tampilan peta", ["Ringkasan 2D (PCA)", "Pilih dua pertanyaan"], horizontal=True)
    if mode == "Ringkasan 2D (PCA)":
        fig = px.scatter(view, x="PC1", y="PC2", color="Profil Pengguna", color_discrete_map=CLUSTER_COLORS,
                         category_orders={"Profil Pengguna": CLUSTER_ORDER}, opacity=0.8,
                         hover_data={"PC1": False, "PC2": False, "Profil Pengguna": True})
        fig.update_traces(marker=dict(size=10, line=dict(width=1, color="#fff")))
        fig.update_layout(xaxis_title="Komponen 1", yaxis_title="Komponen 2")
        st.plotly_chart(style_fig(fig, 460), width="stretch")
        st.caption("PCA hanya meringkas semua item ke 2 sumbu agar mudah dilihat. Klaster tidak dihitung dari PCA.")
    else:
        default_y = len(q_cols) - 2 if len(q_cols) >= 3 else len(q_cols) - 1
        s1, s2 = st.columns(2)
        x_col = s1.selectbox("Sumbu X", q_cols, index=0, format_func=lambda x: shorten(x, 70))
        y_col = s2.selectbox("Sumbu Y", q_cols, index=default_y, format_func=lambda x: shorten(x, 70))
        grouped = view.groupby([x_col, y_col, "Profil Pengguna"]).size().reset_index(name="Jumlah Responden")
        fig = px.scatter(grouped, x=x_col, y=y_col, color="Profil Pengguna", size="Jumlah Responden",
                         size_max=34, color_discrete_map=CLUSTER_COLORS,
                         category_orders={"Profil Pengguna": CLUSTER_ORDER},
                         labels={x_col: shorten(x_col, 45), y_col: shorten(y_col, 45)},
                         range_x=[0.7, 5.3], range_y=[0.7, 5.3])
        st.plotly_chart(style_fig(fig, 460), width="stretch")

    st.markdown("#### Ciri khas tiap klaster")
    prof = clustered.groupby("Profil Pengguna")[q_cols].mean().reindex(CLUSTER_ORDER).T
    prof.index = [f"{i + 1}. {shorten(q, 48)}" for i, q in enumerate(prof.index)]
    fig = px.imshow(prof.round(2), text_auto=".2f", aspect="auto", zmin=1, zmax=5,
                    color_continuous_scale=[ROSE, "#F3E7C9", TEAL])
    fig.update_xaxes(side="top", title=None)
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig, max(380, len(q_cols) * 30)), width="stretch")

    with st.expander("Lihat data responden per klaster"):
        pilih = st.multiselect("Tampilkan klaster", CLUSTER_ORDER, default=CLUSTER_ORDER)
        shown = view[view["Profil Pengguna"].isin(pilih)].drop(columns=["Cluster", "PC1", "PC2"], errors="ignore")
        st.dataframe(shown, width="stretch", hide_index=True)


def render_kesimpulan_tab(df: pd.DataFrame, q_cols: list[str], meta: dict[str, str | None],
                          clustered: pd.DataFrame | None) -> None:
    st.subheader("Kesimpulan analisis")
    overall = df[q_cols].mean().mean()
    level, level_type = interpret_score(overall)
    cons = construct_scores(df, q_cols)

    g, t = st.columns([1, 1.4])
    with g:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=round(overall, 2),
            number=dict(suffix=" / 5", font=dict(size=34)),
            gauge=dict(axis=dict(range=[1, 5]), bar=dict(color=INK, thickness=0.25),
                       steps=[dict(range=[1, 2.6], color="#F2D2C9"), dict(range=[2.6, 3.4], color="#F4E4BE"),
                              dict(range=[3.4, 5], color="#C5E3E3")]),
            title=dict(text=f"Tingkat penerimaan: {level}", font=dict(size=16)),
        ))
        gauge.update_layout(margin=dict(l=20, r=20, t=90, b=10))
        st.plotly_chart(style_fig(gauge, 320), width="stretch")
    with t:
        st.markdown(
            f'<div class="insight">Dari <b>{len(df)} responden</b> dan <b>{len(q_cols)} item</b> kuesioner TAM, '
            f'skor rata-rata <b>{overall:.2f}</b> berada pada kategori <b>{level}</b>.</div>',
            unsafe_allow_html=True,
        )
        if not cons.empty:
            top = cons.sort_values("Rata-rata Skor", ascending=False)
            st.markdown(
                f'<div class="insight">Konstruk tertinggi: <b>{top.iloc[0]["Singkat"]}</b> ({top.iloc[0]["Rata-rata Skor"]:.2f}). '
                f'Konstruk terendah: <b>{top.iloc[-1]["Singkat"]}</b> ({top.iloc[-1]["Rata-rata Skor"]:.2f}).</div>',
                unsafe_allow_html=True,
            )
        if clustered is not None:
            counts = clustered["Profil Pengguna"].value_counts()
            dom, pct = counts.idxmax(), counts.max() / len(clustered) * 100
            msg = {"Antusias": "Mayoritas responden bersikap positif terhadap PICOBOT.",
                   "Netral": "Mayoritas responden masih netral, sehingga perlu edukasi lebih lanjut.",
                   "Ragu": "Mayoritas responden masih ragu, sehingga perlu strategi membangun kepercayaan."}
            note = next(v for k, v in msg.items() if k in dom)
            st.markdown(f'<div class="insight">Segmen dominan: <b>{dom}</b> ({pct:.1f}% responden). {note}</div>',
                        unsafe_allow_html=True)

    if not cons.empty:
        st.markdown("#### Skor per konstruk TAM")
        st.dataframe(cons.drop(columns=["Singkat"]), width="stretch", hide_index=True)

    findings = []
    if "Kelompok Usia" in df.columns:
        vc = df["Kelompok Usia"].value_counts()
        findings.append(f"Kelompok usia terbanyak: **{vc.idxmax()}** ({vc.max() / len(df) * 100:.1f}%)")
    if meta["jenis_kelamin"] and meta["jenis_kelamin"] in df.columns:
        vc = df[meta["jenis_kelamin"]].value_counts()
        findings.append(f"Jenis kelamin terbanyak: **{vc.idxmax()}** ({vc.max() / len(df) * 100:.1f}%)")
    if meta["riwayat_keluarga"] and meta["riwayat_keluarga"] in df.columns:
        ya = df[meta["riwayat_keluarga"]].astype(str).str.strip().str.lower().isin(["ya", "yes"]).sum()
        findings.append(f"Responden dengan riwayat keluarga stroke: **{ya}** orang ({ya / len(df) * 100:.1f}%)")
    if findings:
        st.markdown("#### Temuan demografis")
        for f in findings:
            st.markdown(f"- {f}")

    st.markdown("#### Rekomendasi")
    if overall >= 3.4:
        st.markdown(
            "- Penerimaan **tinggi**: PICOBOT dinilai positif oleh responden.\n"
            "- Lanjutkan sosialisasi ke kelompok usia dan segmen yang belum terjangkau.\n"
            "- Perkuat konstruk dengan skor terendah agar penerimaan merata."
        )
    else:
        st.markdown(
            "- Penerimaan **belum optimal**: pemahaman responden perlu ditingkatkan.\n"
            "- Fokuskan edukasi pada konstruk TAM dengan skor terendah.\n"
            "- Adakan demo langsung untuk responden yang masih ragu agar persepsi kemanfaatan naik."
        )

    if clustered is not None:
        export = clustered.drop(columns=["PC1", "PC2"], errors="ignore")
        st.download_button("Unduh hasil klaster (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                           file_name="hasil_klaster_picobot.csv", mime="text/csv")


def main() -> None:
    st.set_page_config(page_title="Dashboard PICOBOT", page_icon="🦿", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Data kuesioner")
        uploaded_file = st.file_uploader(
            "Unggah CSV (opsional)", type=["csv"],
            help="Jika tidak mengunggah file, dashboard memakai CSV default dari repositori.",
        )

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
            st.warning("Belum ada file CSV default. Unggah file CSV kuesioner lewat sidebar.")
            return
        try:
            raw_df = load_csv_from_path(str(default_csv), default_csv.stat().st_mtime)
            source_label = "Dataset bawaan repositori"
        except Exception as exc:
            st.error(f"Gagal membaca file CSV default: {exc}")
            return

    if raw_df.empty:
        st.warning("File CSV kosong. Periksa isi file atau unggah file CSV lain.")
        return

    df, q_cols, meta = prepare_data(raw_df)
    if not q_cols:
        st.error("Tidak ditemukan kolom pertanyaan skala Likert (1-5 atau Sangat Tidak Setuju "
                 "sampai Sangat Setuju) pada CSV ini.")
        return

    clustered = run_clustering(df, q_cols)
    if clustered is not None:
        clustered = add_pca(clustered, q_cols)
    base = clustered if clustered is not None else df

    with st.sidebar:
        st.markdown("### Filter tampilan")
        st.caption("Filter hanya mengubah isi grafik. Klaster K-Means tetap dihitung dari seluruh responden.")
        mask = pd.Series(True, index=base.index)

        def pick(label: str, options: list[str], fmt=lambda x: x) -> list[str]:
            chosen = st.pills(label, options, selection_mode="multi", format_func=fmt, key=f"f_{label}")
            return list(chosen) if chosen else list(options)

        st.caption("Tidak memilih apa pun berarti semua ditampilkan.")
        if "Kelompok Usia" in base.columns:
            opts = [a for a in AGE_ORDER if a in set(base["Kelompok Usia"])]
            mask &= base["Kelompok Usia"].isin(pick("Kelompok usia", opts))
        if meta["jenis_kelamin"]:
            opts = sorted(base[meta["jenis_kelamin"]].dropna().astype(str).unique())
            mask &= base[meta["jenis_kelamin"]].astype(str).isin(pick("Jenis kelamin", opts))
        if clustered is not None:
            mask &= base["Profil Pengguna"].isin(
                pick("Profil pengguna", CLUSTER_ORDER, lambda x: x.replace("Klaster ", ""))
            )
        st.divider()
        st.caption("Metode: CRISP-DM, TAM, K-Means (3 klaster).")

    view = base[mask]

    st.markdown(
        '<div class="hero"><h1>Seberapa siap orang menerima PICOBOT?</h1>'
        '<p>PICOBOT adalah robot fisioterapi engkel untuk pasien pasca stroke. Dashboard ini merangkum '
        'penilaian responden dan mengelompokkannya menjadi tiga profil pengguna.</p>'
        f'<div class="by">Cheva Satrio Utomo, 102062400031 &nbsp;|&nbsp; {source_label}</div></div>',
        unsafe_allow_html=True,
    )

    if view.empty:
        st.warning("Tidak ada responden yang cocok dengan filter. Longgarkan filter di sidebar.")
        return

    overall = view[q_cols].mean().mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi(f"{len(view)} <small style='font-size:1rem;color:{MUTED}'>dari {len(df)}</small>", "Responden ditampilkan"),
                unsafe_allow_html=True)
    k2.markdown(kpi(str(len(q_cols)), "Item pernyataan TAM"), unsafe_allow_html=True)
    k3.markdown(kpi(f"{overall:.2f} / 5", "Rata-rata skor TAM"), unsafe_allow_html=True)
    k4.markdown(kpi(interpret_score(overall)[0], "Tingkat penerimaan"), unsafe_allow_html=True)
    st.write("")

    tab1, tab2, tab3, tab4 = st.tabs(["Demografi", "Analisis TAM", "Data Mining (K-Means)", "Kesimpulan"])
    with tab1:
        render_demografi_tab(view, meta)
    with tab2:
        render_tam_tab(view, q_cols)
    with tab3:
        render_clustering_tab(df, q_cols, clustered, view if clustered is not None else None)
    with tab4:
        render_kesimpulan_tab(view, q_cols, meta, clustered)


if __name__ == "__main__":
    main()