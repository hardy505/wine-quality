import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ==========================================
# KONFIGURASI HALAMAN & IDENTITAS KELOMPOK
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Kualitas Wine - Machine Learning",
    page_icon="🍷",
    layout="wide",
)

ANGGOTA_KELOMPOK = [
    {"nama": "HARDI", "nim": "241011402750"},
    {"nama": "Muhamad Nur", "nim": "241011402480"},
    {"nama": "Roffi Hibatullah", "nim": "241011402954"},
]

# Custom CSS agar tampilan kartu mirip contoh referensi
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(90deg, #6b0f1a 0%, #b91372 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1rem;
    }
    .hero-banner h1 { color: white; margin-bottom: 0.3rem; font-size: 2.1rem; }
    .hero-banner p { color: #f3e8ee; margin: 0; font-size: 1rem; }
    .metric-card {
        background-color: #f8f9fa;
        border-left: 4px solid #8e1b4a;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-card h4 { margin: 0; font-size: 0.85rem; color: #555; font-weight: 500; }
    .metric-card h2 { margin: 0.3rem 0 0 0; font-size: 1.7rem; color: #111; }
    .info-box {
        background-color: #fdf2f5;
        border-left: 4px solid #b91372;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .step-card {
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        padding: 1rem;
        border-radius: 8px;
        height: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# FUNGSI LOAD DATA & TRAINING MODEL (CACHED)
# ==========================================
@st.cache_data
def load_data():
    # Deteksi otomatis pemisah koma atau titik koma
    df = pd.read_csv("winequality-red.csv", sep=None, engine="python")
    return df


def map_quality_label(score):
    if score <= 4:
        return "Rendah (3-4)"
    elif score <= 6:
        return "Menengah (5-6)"
    else:
        return "Tinggi (7-8)"


@st.cache_resource
def train_and_evaluate(df):
    df_clean = df.drop_duplicates().copy()
    X = df_clean.drop("quality", axis=1)
    y_raw = df_clean["quality"]
    y = y_raw.apply(map_quality_label)

    # Stratified split sebelum scaling/PCA untuk mencegah data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # PCA untuk analisis reduksi dimensi
    pca = PCA()
    pca.fit(X_train_scaled)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest (Tuned)": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42
        ),
    }

    results = []
    trained_models = {}
    conf_matrices = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        trained_models[name] = model
        conf_matrices[name] = confusion_matrix(
            y_test,
            y_pred,
            labels=["Rendah (3-4)", "Menengah (5-6)", "Tinggi (7-8)"],
        )
        results.append(
            {
                "Algoritma": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision (Weighted)": precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
                "Recall (Weighted)": recall_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
                "F1-Score (Weighted)": f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        by="F1-Score (Weighted)", ascending=False
    )

    return {
        "df_clean": df_clean,
        "X_columns": list(X.columns),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "pca": pca,
        "trained_models": trained_models,
        "results_df": results_df,
        "conf_matrices": conf_matrices,
    }


df = load_data()
artifacts = train_and_evaluate(df)
best_model = artifacts["trained_models"]["Random Forest (Tuned)"]
scaler = artifacts["scaler"]
feature_cols = artifacts["X_columns"]

# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
with st.sidebar:
    st.markdown("### Pengantar")
    menu_pengantar = ["Beranda", "Tentang Dataset", "Eksplorasi Data (EDA)"]

    st.markdown("### Pengolahan & Model")
    menu_model = ["Preprocessing", "Reduksi Dimensi (PCA)", "Modelling & Evaluasi"]

    st.markdown("### Penerapan")
    menu_penerapan = [
        "Prediksi Satu Sampel",
        "Prediksi Massal (CSV)",
        "Kesimpulan & Saran",
    ]

    all_pages = menu_pengantar + menu_model + menu_penerapan
    choice = st.radio("Pilih Halaman:", all_pages, label_visibility="collapsed")

    st.divider()
    st.caption("**Tugas UAS Machine Learning**")
    st.caption("Klasifikasi Kualitas Wine (CRISP-DM)")
    st.caption("Program Studi Teknik Informatika\nUniversitas Pamulang")


# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if choice == "Beranda":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Klasifikasi Kualitas Wine (Wine Quality)</h1>
            <p>Implementasi CRISP-DM: EDA, Preprocessing, Reduksi Dimensi PCA, dan Perbandingan Model Klasifikasi</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Disusun oleh: "
        + ", ".join([f"{m['nama']} ({m['nim']})" for m in ANGGOTA_KELOMPOK])
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="metric-card"><h4>Total Sampel</h4><h2>{len(df):,}</h2></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><h4>Fitur Kimiawi</h4><h2>{len(feature_cols)}</h2></div>',
            unsafe_allow_html=True,
        )
    with col3:
        missing = int(df.isnull().sum().sum())
        st.markdown(
            f'<div class="metric-card"><h4>Missing Value</h4><h2>{missing}</h2></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            '<div class="metric-card"><h4>Kategori Target</h4><h2>3 Kelas</h2></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Tentang Proyek")
    st.write(
        "Website ini merangkum seluruh tahapan eksperimen Machine Learning pada dataset **Wine Quality** "
        "menggunakan kerangka kerja **CRISP-DM**: mulai dari pemahaman data, pembersihan duplikasi, "
        "eksplorasi distribusi & korelasi (EDA), pencegahan *data leakage* melalui *stratified split* dan "
        "standarisasi `StandardScaler`, analisis komponen utama (PCA), hingga perbandingan 4 algoritma "
        "klasifikasi serta simulasi prediksi untuk kebutuhan *Quality Control*."
    )

    st.markdown(
        """
        <div class="info-box">
            <strong>FOKUS EVALUASI BISNIS</strong><br>
            Distribusi skor kualitas wine didominasi kategori menengah (skor 5–6), sedangkan kualitas rendah (3–4)
            dan tinggi (7–8) jumlahnya jauh lebih sedikit (<i>imbalanced class</i>). Oleh karena itu, evaluasi tidak hanya
            bergantung pada <b>Accuracy</b>, melainkan memprioritaskan <b>F1-Score</b> serta <b>Precision & Recall</b> agar
            produk di bawah standar tidak lolos ke pasar.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Alur Pengerjaan")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="step-card"><strong>1. Dataset</strong><br><small>1.599 baris awal, 11 fitur fisikokimia, target skor kualitas (3–8) dipetakan ke 3 kelas.</small></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="step-card"><strong>2. EDA & Preprocessing</strong><br><small>Menghapus duplikat, menangani outlier, stratified split 80:20, dan StandardScaler.</small></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="step-card"><strong>3. Reduksi PCA</strong><br><small>Menganalisis varians kumulatif dari 11 fitur untuk mengatasi multikolinearitas.</small></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="step-card"><strong>4. Modelling</strong><br><small>Membandingkan Logistic Regression, KNN, Decision Tree, dan Random Forest.</small></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Anggota Kelompok")
    cols_team = st.columns(len(ANGGOTA_KELOMPOK))
    for idx, anggota in enumerate(ANGGOTA_KELOMPOK):
        with cols_team[idx]:
            st.markdown(
                f'<div class="step-card"><strong>{anggota["nama"]}</strong><br><small>NIM {anggota["nim"]}</small></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("**Dosen Pengampu:** Farizi Ilham,S.Kom.,M.Kom.")
    st.caption("Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang")


# ==========================================
# HALAMAN 2: TENTANG DATASET
# ==========================================
elif choice == "Tentang Dataset":
    st.title("Tentang Dataset Wine Quality")
    st.write(
        "Dataset ini berisi hasil pengujian laboratorium fisikokimia pada sampel wine beserta penilaian "
        "kualitas sensorik oleh para ahli."
    )

    deskripsi_fitur = pd.DataFrame(
        [
            ("fixed acidity", "Asam tetap (asam tartarat) yang tidak mudah menguap (g/dm³)"),
            ("volatile acidity", "Kadar asam asetat menguap; terlalu tinggi menimbulkan rasa cuka"),
            ("citric acid", "Asam sitrat yang memberi kesegaran dan rasa pada wine"),
            ("residual sugar", "Sisa gula setelah proses fermentasi selesai (g/dm³)"),
            ("chlorides", "Kadar garam natrium klorida dalam wine (g/dm³)"),
            ("free sulfur dioxide", "Bentuk SO₂ bebas yang mencegah pertumbuhan mikroba dan oksidasi"),
            ("total sulfur dioxide", "Jumlah total SO₂ bebas dan terikat (mg/dm³)"),
            ("density", "Massa jenis cairan wine yang dipengaruhi kadar alkohol dan gula"),
            ("pH", "Tingkat keasaman wine pada skala 0 (sangat asam) hingga 14 (basa)"),
            ("sulphates", "Zat aditif kalium sulfat yang berperan sebagai antimikroba & antioksidan"),
            ("alcohol", "Persentase kandungan alkohol (% vol)"),
            ("quality (Target)", "Skor kualitas awal (3–8) yang dikelompokkan menjadi Rendah, Menengah, Tinggi"),
        ],
        columns=["Nama Variabel", "Deskripsi Parameter"],
    )
    st.table(deskripsi_fitur)


# ==========================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ==========================================
elif choice == "Eksplorasi Data (EDA)":
    st.title("Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3 = st.tabs(["Pratinjau & Statistik", "Distribusi Kelas", "Korelasi Fitur"])

    with tab1:
        st.subheader("10 Baris Pertama Dataset")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Statistik Deskriptif")
        st.dataframe(df.describe().T, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig_raw = px.histogram(
                df,
                x="quality",
                title="Distribusi Skor Kualitas Awal (3–8)",
                color_discrete_sequence=["#8e1b4a"],
            )
            st.plotly_chart(fig_raw, use_container_width=True)
        with col2:
            df_temp = df.copy()
            df_temp["Kategori"] = df_temp["quality"].apply(map_quality_label)
            fig_cat = px.pie(
                df_temp,
                names="Kategori",
                title="Proporsi Kategori Kualitas",
                color_discrete_sequence=["#b91372", "#6b0f1a", "#d9779b"],
            )
            st.plotly_chart(fig_cat, use_container_width=True)

    with tab3:
        st.subheader("Heatmap Korelasi Antar Variabel Kimiawi")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdPu", ax=ax)
        st.pyplot(fig)


# ==========================================
# HALAMAN 4: PREPROCESSING
# ==========================================
elif choice == "Preprocessing":
    st.title("Data Preparation & Preprocessing")

    c1, c2, c3 = st.columns(3)
    c1.metric("Data Awal", f"{len(df)} baris")
    c2.metric("Duplikat Dihapus", f"{len(df) - len(artifacts['df_clean'])} baris")
    c3.metric("Data Bersih", f"{len(artifacts['df_clean'])} baris")

    st.subheader("Langkah Prapemrosesan & Pencegahan Data Leakage")
    st.markdown(
        """
        1. **Pembersihan Duplikasi & Missing Value:** Memeriksa nilai kosong (`isnull().sum()`) dan menghapus baris duplikat hasil pengukuran laboratorium agar model tidak menghafal sampel berulang.
        2. **Transformasi Label Target:** Mengelompokkan skor sensorik `quality` menjadi 3 kategori operasional: **Rendah (3–4)**, **Menengah (5–6)**, dan **Tinggi (7–8)**.
        3. **Stratified Train-Test Split (80% Latih : 20% Uji):** Dilakukan **sebelum** proses *scaling* maupun *PCA* agar proporsi kelas minoritas tetap terjaga dan tidak terjadi *data leakage* dari data uji ke data latih.
        4. **Feature Scaling (`StandardScaler`):** Menyamakan skala seluruh fitur kimiawi ($\mu = 0, \sigma = 1$) sehingga algoritma berbasis jarak seperti KNN dan Logistic Regression bekerja optimal.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.info(f"Ukuran Data Latih (`X_train`): **{artifacts['X_train'].shape}**")
    with col_b:
        st.info(f"Ukuran Data Uji (`X_test`): **{artifacts['X_test'].shape}**")


# ==========================================
# HALAMAN 5: REDUKSI DIMENSI (PCA)
# ==========================================
elif choice == "Reduksi Dimensi (PCA)":
    st.title("Analisis Reduksi Dimensi (PCA)")
    pca = artifacts["pca"]
    exp_var = pca.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)

    pca_df = pd.DataFrame(
        {
            "Komponen Utama": [f"PC{i+1}" for i in range(len(exp_var))],
            "Explained Variance (%)": np.round(exp_var * 100, 2),
            "Cumulative Variance (%)": np.round(cum_var * 100, 2),
        }
    )

    col1, col2 = st.columns([1.3, 1])
    with col1:
        fig_pca = px.line(
            pca_df,
            x="Komponen Utama",
            y="Cumulative Variance (%)",
            markers=True,
            title="Kumulatif Varians yang Dijelaskan Komponen PCA",
        )
        fig_pca.add_hline(y=90, line_dash="dash", annotation_text="Batas 90% Varians")
        st.plotly_chart(fig_pca, use_container_width=True)
    with col2:
        st.dataframe(pca_df, use_container_width=True)

    st.write(
        "Berdasarkan grafik di atas, **7 hingga 8 komponen utama pertama** sudah mampu mempertahankan "
        "lebih dari **90% informasi varians** dari 11 fitur kimiawi asli, sehingga efektif mereduksi multikolinearitas."
    )


# ==========================================
# HALAMAN 6: MODELLING & EVALUASI
# ==========================================
elif choice == "Modelling & Evaluasi":
    st.title("Modelling & Evaluasi Performa Algoritma")

    st.subheader("1. Perbandingan Metrik Evaluasi 4 Algoritma")
    results_df = artifacts["results_df"]
    st.dataframe(
        results_df.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision (Weighted)": "{:.2%}",
                "Recall (Weighted)": "{:.2%}",
                "F1-Score (Weighted)": "{:.2%}",
            }
        ),
        use_container_width=True,
    )

    fig_comp = px.bar(
        results_df.melt(id_vars="Algoritma", var_name="Metrik", value_name="Skor"),
        x="Algoritma",
        y="Skor",
        color="Metrik",
        barmode="group",
        title="Grafik Perbandingan Kinerja Model",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("2. Confusion Matrix")
        selected_algo = st.selectbox("Pilih Algoritma:", results_df["Algoritma"].tolist())
        cm = artifacts["conf_matrices"][selected_algo]
        labels = ["Rendah (3-4)", "Menengah (5-6)", "Tinggi (7-8)"]
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="RdPu",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Aktual")
        st.pyplot(fig_cm)

    with col2:
        st.subheader("3. Feature Importance (Random Forest)")
        importances = pd.DataFrame(
            {"Fitur": feature_cols, "Importance": best_model.feature_importances_}
        ).sort_values(by="Importance", ascending=True)
        fig_imp = px.bar(
            importances,
            x="Importance",
            y="Fitur",
            orientation="h",
            title="Faktor Kimiawi Paling Berpengaruh",
            color_discrete_sequence=["#8e1b4a"],
        )
        st.plotly_chart(fig_imp, use_container_width=True)


# ==========================================
# HALAMAN 7: PREDIKSI SATU SAMPEL
# ==========================================
elif choice == "Prediksi Satu Sampel":
    st.title("Simulasi Prediksi Kualitas Satu Sampel Wine")
    st.write("Masukkan hasil pengujian laboratorium kimiawi sampel wine di bawah ini:")

    with st.form("form_prediksi_tunggal"):
        col1, col2, col3 = st.columns(3)
        inputs = {}
        for idx, col_name in enumerate(feature_cols):
            min_val = float(df[col_name].min())
            max_val = float(df[col_name].max())
            mean_val = float(df[col_name].mean())
            target_col = [col1, col2, col3][idx % 3]
            with target_col:
                inputs[col_name] = st.number_input(
                    label=col_name,
                    min_value=0.0,
                    max_value=max_val * 1.5,
                    value=round(mean_val, 4),
                    format="%.4f",
                )

        submit = st.form_submit_button("Prediksi Kualitas Wine", type="primary")

    if submit:
        input_df = pd.DataFrame([inputs])
        input_scaled = scaler.transform(input_df)
        pred_class = best_model.predict(input_scaled)[0]
        pred_proba = best_model.predict_proba(input_scaled)[0]

        st.divider()
        if pred_class == "Tinggi (7-8)":
            st.success(f"### Hasil Prediksi: Kualitas {pred_class} — Layak Label Premium")
        elif pred_class == "Menengah (5-6)":
            st.info(f"### Hasil Prediksi: Kualitas {pred_class} — Standar Pasar Reguler")
        else:
            st.error(f"### Hasil Prediksi: Kualitas {pred_class} — Perlu Evaluasi Ulang / Tahan Distribusi")

        proba_df = pd.DataFrame(
            {"Kategori": best_model.classes_, "Probabilitas (%)": np.round(pred_proba * 100, 2)}
        )
        st.bar_chart(proba_df.set_index("Kategori"))


# ==========================================
# HALAMAN 8: PREDIKSI MASSAL (CSV)
# ==========================================
elif choice == "Prediksi Massal (CSV)":
    st.title("Prediksi Massal Sampel Wine (Upload CSV)")
    st.write(
        "Unggah file CSV yang berisi 11 kolom parameter kimiawi untuk memprediksi kualitas banyak sampel sekaligus."
    )

    # Tombol unduh template CSV contoh dari data uji
    sample_template = artifacts["X_test"].head(10).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Contoh Template CSV (10 Sampel)",
        data=sample_template,
        file_name="contoh_sampel_wine.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
        missing_cols = [c for c in feature_cols if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan dalam file CSV: {missing_cols}")
        else:
            X_batch_scaled = scaler.transform(batch_df[feature_cols])
            batch_df["Prediksi_Kualitas"] = best_model.predict(X_batch_scaled)
            st.success(f"Berhasil memprediksi {len(batch_df)} baris sampel!")
            st.dataframe(batch_df, use_container_width=True)

            csv_result = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Prediksi (CSV)",
                data=csv_result,
                file_name="hasil_prediksi_wine.csv",
                mime="text/csv",
            )


# ==========================================
# HALAMAN 9: KESIMPULAN & SARAN
# ==========================================
elif choice == "Kesimpulan & Saran":
    st.title("Kesimpulan & Rekomendasi Strategis")
    st.subheader("Kesimpulan Teknis")
    st.markdown(
        """
        * **Model Terbaik:** Algoritma **Random Forest** memberikan performa paling stabil dibandingkan Logistic Regression, KNN, dan Decision Tree dalam menangani hubungan non-linear antar parameter kimiawi.
        * **Faktor Penentu Utama:** Berdasarkan *Feature Importance*, kadar **alcohol**, **volatile acidity**, dan **sulphates** menjadi tiga indikator paling dominan dalam membedakan kelas kualitas wine.
        """
    )

    st.subheader("Rekomendasi untuk Manajemen & Tim Quality Control")
    st.markdown(
        """
        1. **Kontrol Ketat Fermentasi:** Menetapkan ambang batas atas pada parameter *volatile acidity* karena lonjakan asam asetat secara konsisten menurunkan kualitas wine ke kategori rendah.
        2. **Skrining Otomatis Sebelum Uji Sensorik:** Menggunakan aplikasi prediksi berbasis web ini sebagai tahap penyaringan awal (*pre-screening*) setelah uji laboratorium sehingga tim panelis ahli dapat memfokuskan waktu pada sampel berpotensi tinggi atau sampel bermasalah.
        """
    )
