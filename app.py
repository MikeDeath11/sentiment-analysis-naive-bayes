import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# DOWNLOAD NLTK
# ==========================

nltk.download('stopwords', quiet=True)
nltk.download('punkt',     quiet=True)

# ==========================
# KONFIGURASI HALAMAN
# ==========================

st.set_page_config(
    page_title='Analisis Sentimen',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ==========================
# CUSTOM CSS
# ==========================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

[data-testid="stSidebar"] {
    background-color: #0f172a;
}

[data-testid="stSidebar"] * {
    color: white;
}

h1, h2, h3 {
    color: #0f172a;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# HELPER: KARTU METRIC
# ==========================

def metric_card(label, value):
    st.markdown(f"""
    <div style="background-color:white; padding:15px 20px; border-radius:10px;
                box-shadow:0px 2px 6px rgba(0,0,0,0.1); margin-bottom:10px;">
        <p style="color:#64748b; font-size:13px; margin:0 0 4px 0;">{label}</p>
        <p style="color:#0f172a; font-size:22px; font-weight:bold; margin:0;">{value}</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================
# SIDEBAR MENU
# ==========================

with st.sidebar:
    selected = option_menu(
        menu_title="Analisis Sentimen",
        options=[
            "Dashboard",
            "Dataset",
            "Preprocessing",
            "Klasifikasi",
            "Visualisasi"
        ],
        icons=[
            "house",
            "database",
            "gear",
            "diagram-3",
            "bar-chart"
        ],
        default_index=0
    )

# ==========================
# PREPROCESSING SETUP
# ==========================

stop_words = set(stopwords.words('english'))

# mempertahankan negasi
stop_words.discard('not')
stop_words.discard('no')
stop_words.discard('never')

# kata negatif penting
negative_keywords = {
    'bad',
    'worst',
    'terrible',
    'awful',
    'poor',
    'broken',
    'damaged',
    'late',
    'disappointed',
    'waste',
    'refund',
    'problem'
}

# inisialisasi stemmer
stemmer = PorterStemmer()

def preprocess_text(text):

    text = str(text)

    # ==========================
    # 1. CLEANING
    # ==========================

    # hapus URL
    text = re.sub(r'http\S+', '', text)

    # hapus simbol dan karakter selain huruf
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # ==========================
    # 2. CASE FOLDING
    # ==========================

    text = text.lower()

    # ==========================
    # 3. TOKENIZATION
    # ==========================

    tokens = text.split()

    # ==========================
    # 4. STOPWORD REMOVAL
    # ==========================

    tokens = [
        word for word in tokens
        if word not in stop_words
        or word in negative_keywords
    ]

    # ==========================
    # 5. STEMMING
    # ==========================

    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)

# ==========================
# CONFUSION MATRIX
# ==========================

def plot_confusion_matrix(cm, labels):

    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1

    cm_percent = cm.astype('float') / row_sums * 100

    annot = np.empty_like(cm, dtype=object)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = (
                f"{cm[i, j]}\n"
                f"({cm_percent[i, j]:.1f}%)"
            )

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=annot,
        fmt='',
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        linewidths=1,
        linecolor='#e2e8f0',
        annot_kws={
            "size": 13,
            "weight": "bold"
        },
        ax=ax,
        cbar_kws={
            'shrink': 0.75,
            'label': 'Jumlah'
        }
    )

    ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)

    plt.tight_layout()

    return fig

# ==========================
# DASHBOARD
# ==========================

if selected == "Dashboard":

    st.title("📊 Dashboard Analisis Sentimen")

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card("Metode", "Naïve Bayes")

    with col2:
        metric_card("Feature", "TF-IDF")

    with col3:
        metric_card("Jenis", "3 Class Sentiment")

    st.markdown("---")

    st.subheader("Tentang Sistem")
    st.write(
        "Sistem ini digunakan untuk melakukan analisis sentimen "
        "ulasan pelanggan e-commerce menggunakan metode TF-IDF "
        "dan algoritma Naïve Bayes."
    )

    st.markdown("---")

    st.subheader("Tahapan Preprocessing")
    st.markdown("""
    <ol style="color:#0f172a; font-size:15px; line-height:2.2;">
    <li><b>Cleaning</b> — menghapus URL, karakter khusus, angka, dan simbol yang tidak diperlukan dalam teks</li>
    <li><b>Case Folding</b> — mengubah seluruh teks menjadi huruf kecil (<i>lowercase</i>)</li>
    <li><b>Tokenization</b> — memisahkan teks menjadi kumpulan kata (<i>token</i>)</li>
    <li><b>Filtering (<i>Stopword Removal</i>)</b> — menghapus kata umum yang tidak memiliki makna penting dengan tetap mempertahankan kata negasi (<i>not, no, never</i>) dan beberapa kata negatif penting</li>
    <li><b>Stemming</b> — mengubah setiap kata menjadi bentuk dasarnya menggunakan <i>Porter Stemmer</i></li>
</ol>
""", unsafe_allow_html=True)
# ==========================
# HALAMAN LAIN (butuh dataset)
# ==========================

else:

    st.title(f"📂 {selected}")

    # ==========================
    # UPLOAD FILE
    # ==========================

    uploaded_file = st.file_uploader(
        "Upload Dataset CSV",
        type=["csv"]
    )

    if uploaded_file is None:

        st.info("Silakan upload dataset CSV terlebih dahulu.")

    else:

        # baca csv
        df = pd.read_csv(uploaded_file)

        # ==========================
        # PILIH KOLOM
        # ==========================

        col_a, col_b = st.columns(2)

        with col_a:
            text_column = st.selectbox(
                "Pilih Kolom Review",
                df.columns
            )

        with col_b:
            rating_column = st.selectbox(
                "Pilih Kolom Rating",
                df.columns
            )

        # hapus data kosong
        df = df.dropna(subset=[text_column, rating_column])

        # ==========================
        # LABEL SENTIMEN
        # ==========================

        def label_sentiment(rating):
            try:
                rating = float(rating)
                if rating >= 4:
                    return "positif"
                elif rating == 3:
                    return "netral"
                else:
                    return "negatif"
            except:
                return "netral"

        df['sentiment'] = df[rating_column].apply(label_sentiment)

        sentiment_count = df['sentiment'].value_counts()

        # ==========================
        # DATASET
        # ==========================

        if selected == "Dataset":

            st.markdown("---")
            st.subheader("Dataset Awal")
            st.dataframe(df.head(20), use_container_width=True)

            st.markdown("---")
            st.subheader("Distribusi Sentimen")

            sentiment_df = sentiment_count.reset_index()
            sentiment_df.columns = ['Sentimen', 'Jumlah']
            st.dataframe(sentiment_df, use_container_width=True)

        # ==========================
        # PREPROCESSING + STEMMING
        # ==========================

        with st.spinner("Memproses teks dan stemming..."):
            df['clean_review'] = df[text_column].apply(preprocess_text)

        # hapus review kosong
        df = df[df['clean_review'].str.strip() != ""]

        if selected == "Preprocessing":

            st.markdown("---")
            st.subheader("Hasil Preprocessing (dengan Stemming)")

            # kolom setelah stopword removal sebelum stemming
            def stopword_only(text):
                text = re.sub(r'http\S+', '', str(text).lower())
                text = re.sub(r'[^a-zA-Z\s]', ' ', text)
                tokens = text.split()
                tokens = [
                    word for word in tokens
                    if word not in stop_words
                    or word in negative_keywords
                ]
                return " ".join(tokens)

            df['before_stem'] = df[text_column].apply(stopword_only)

            st.dataframe(
                df[[text_column, 'before_stem', 'clean_review']]
                .rename(columns={
                    text_column   : 'Teks Asli',
                    'before_stem' : 'Setelah Stopword Removal',
                    'clean_review': 'Setelah Stemming'
                })
                .head(20),
                use_container_width=True
            )

        # ==========================
        # TF-IDF
        # ==========================

        vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        X = vectorizer.fit_transform(df['clean_review'])
        y = df['sentiment']

        # ==========================
        # SPLIT DATA
        # (idx disertakan supaya teks asli pada data uji bisa dilacak kembali)
        # ==========================

        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
            X, y, df.index,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # ==========================
        # MODEL
        # ==========================

        model = MultinomialNB(alpha=1.0, fit_prior=False)
        model.fit(X_train, y_train)

        # ==========================
        # PREDIKSI & EVALUASI
        # ==========================

        y_pred   = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test, y_pred, output_dict=True
        )

        labels = sorted(df['sentiment'].unique())

        cm = confusion_matrix(y_test, y_pred, labels=labels)

        # ==========================
        # HASIL PREDIKSI OTOMATIS PADA DATA UJI
        # (tidak perlu input manual, langsung tampil)
        # ==========================

        auto_pred_df = pd.DataFrame({
            'Teks Asli'         : df.loc[test_idx, text_column].values,
            'Sentimen Aktual'   : y_test.values,
            'Sentimen Prediksi' : y_pred
        }).reset_index(drop=True)

        # ==========================
        # KLASIFIKASI
        # ==========================

        if selected == "Klasifikasi":

            st.markdown("---")
            st.subheader("Hasil Evaluasi Model")

            macro_f1    = report.get('macro avg',    {}).get('f1-score', 0)
            weighted_f1 = report.get('weighted avg', {}).get('f1-score', 0)

            col1, col2, col3 = st.columns(3)

            with col1:
                metric_card("Accuracy", f"{accuracy:.4f}")

            with col2:
                metric_card("Macro F1-Score", f"{macro_f1:.4f}")

            with col3:
                metric_card("Weighted F1-Score", f"{weighted_f1:.4f}")

            st.markdown("---")
            st.subheader("Classification Report")

            report_rows = []
            for label in labels:
                if label in report:
                    row = report[label]
                    report_rows.append({
                        'Kelas'    : label,
                        'Precision': f"{row['precision']:.4f}",
                        'Recall'   : f"{row['recall']:.4f}",
                        'F1-Score' : f"{row['f1-score']:.4f}",
                        'Support'  : int(row['support'])
                    })

            st.dataframe(
                pd.DataFrame(report_rows),
                use_container_width=True,
                hide_index=True
            )

            # ==========================
            # DAFTAR KOMENTAR PER SENTIMEN (OTOMATIS)
            # ==========================

            st.markdown("---")
            st.subheader("Daftar Komentar per Sentimen (Otomatis)")
            st.caption(
                "Model langsung mengklasifikasikan seluruh komentar pada data uji "
                "menjadi Positif, Netral, dan Negatif tanpa perlu input ulang."
            )

            n_pos = (auto_pred_df['Sentimen Prediksi'] == 'positif').sum()
            n_net = (auto_pred_df['Sentimen Prediksi'] == 'netral').sum()
            n_neg = (auto_pred_df['Sentimen Prediksi'] == 'negatif').sum()

            tab_pos, tab_net, tab_neg = st.tabs([
                f"✅ Positif ({n_pos})",
                f"➖ Netral ({n_net})",
                f"❌ Negatif ({n_neg})"
            ])

            def warnai_sentimen(val):
                warna = {
                    'positif': 'background-color:#dcfce7; color:#166534; font-weight:600;',
                    'netral' : 'background-color:#fef9c3; color:#854d0e; font-weight:600;',
                    'negatif': 'background-color:#fee2e2; color:#991b1b; font-weight:600;'
                }
                return warna.get(val, '')

            with tab_pos:
                tampil = auto_pred_df[auto_pred_df['Sentimen Prediksi'] == 'positif'][
                    ['Teks Asli', 'Sentimen Aktual', 'Sentimen Prediksi']
                ]
                st.dataframe(
                    tampil.style.applymap(
                        warnai_sentimen, subset=['Sentimen Aktual', 'Sentimen Prediksi']
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            with tab_net:
                tampil = auto_pred_df[auto_pred_df['Sentimen Prediksi'] == 'netral'][
                    ['Teks Asli', 'Sentimen Aktual', 'Sentimen Prediksi']
                ]
                st.dataframe(
                    tampil.style.applymap(
                        warnai_sentimen, subset=['Sentimen Aktual', 'Sentimen Prediksi']
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            with tab_neg:
                tampil = auto_pred_df[auto_pred_df['Sentimen Prediksi'] == 'negatif'][
                    ['Teks Asli', 'Sentimen Aktual', 'Sentimen Prediksi']
                ]
                st.dataframe(
                    tampil.style.applymap(
                        warnai_sentimen, subset=['Sentimen Aktual', 'Sentimen Prediksi']
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            # ==========================
            # PREDIKSI MANUAL (OPSIONAL)
            # ==========================

            st.markdown("---")
            st.subheader("Prediksi Sentimen Review (Manual, Opsional)")

            user_input = st.text_area(
                "Masukkan Review",
                placeholder="Contoh: The product quality is very bad and disappointing."
            )

            if st.button("Prediksi Sentimen", type="primary"):

                if user_input.strip() == "":
                    st.warning("Masukkan teks review terlebih dahulu.")

                else:
                    clean_input  = preprocess_text(user_input)
                    vector_input = vectorizer.transform([clean_input])
                    prediction   = model.predict(vector_input)
                    proba        = model.predict_proba(vector_input)[0]
                    proba_dict   = dict(zip(model.classes_, proba))
                    sentiment    = prediction[0]

                    if sentiment == "positif":
                        st.success(f"✅ Hasil Sentimen : {sentiment.upper()}")
                    elif sentiment == "negatif":
                        st.error(f"❌ Hasil Sentimen : {sentiment.upper()}")
                    else:
                        st.info(f"➖ Hasil Sentimen : {sentiment.upper()}")

                    st.markdown("**Probabilitas per Kelas:**")

                    prob_df = pd.DataFrame({
                        'Sentimen'    : list(proba_dict.keys()),
                        'Probabilitas': [f"{v:.4f}" for v in proba_dict.values()]
                    })

                    st.dataframe(
                        prob_df,
                        use_container_width=True,
                        hide_index=True
                    )

        # ==========================
        # VISUALISASI
        # ==========================

        if selected == "Visualisasi":

            st.markdown("---")
            st.subheader("Visualisasi Hasil Sentimen")

            col1, col2 = st.columns(2)

            with col1:

                colors = {
                    'positif': '#22c55e',
                    'netral' : '#f59e0b',
                    'negatif': '#ef4444'
                }

                pie_colors = [
                    colors.get(label, '#94a3b8')
                    for label in sentiment_count.index
                ]

                fig1, ax1 = plt.subplots(figsize=(5, 5))
                ax1.pie(
                    sentiment_count,
                    labels=sentiment_count.index,
                    autopct='%1.1f%%',
                    colors=pie_colors
                )
                ax1.set_title("Distribusi Sentimen")
                st.pyplot(fig1)

            with col2:

                metric_card("Accuracy Model", f"{accuracy:.4f}")

                fig2 = plot_confusion_matrix(cm, labels)
                st.pyplot(fig2)