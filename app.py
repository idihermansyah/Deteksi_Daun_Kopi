import os
import time
import uuid
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Deteksi Penyakit Kopi Robusta IG Pagar Alam",
    page_icon="☕",
    layout="wide"
)

MODEL_PATH = "mobilevit_xs_kopi_int8.tflite"
LABELS_PATH = "labels.txt"
DB_PATH = "kopi_robusta_pagar_alam.db"
REF_IMG_DIR = "database_referensi"
IMG_SIZE = (256, 256)
CONF_THRESHOLD = 0.7

os.makedirs(REF_IMG_DIR, exist_ok=True)

RECOMMENDATIONS = {
    "Karat_Daun": "Pangkas ranting terinfeksi, atur naungan kebun agar sirkulasi udara baik, dan pertimbangkan fungisida tembaga sesuai anjuran PPL.",
    "Bercak_Daun": "Perbaiki drainase dan pemupukan berimbang (Kalium & Nitrogen), serta bersihkan gulma di sekitar piringan tanaman.",
    "PBKo": "Lakukan petik bubuk (sanitasi buah jatuh), pasang perangkap Hypotan/feromon, atau aplikasikan agen hayati Beauveria bassiana.",
    "Sehat": "Tanaman dalam kondisi sehat. Pertahankan pemeliharaan rutin dan pemantauan berkala."
}

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reference_leaf_images (
            id TEXT PRIMARY KEY,
            disease_label TEXT NOT NULL,
            image_path TEXT NOT NULL,
            notes TEXT,
            contributor TEXT,
            created_at INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()

@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter

@st.cache_data
def load_labels():
    with open(LABELS_PATH, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

init_db()

st.title("☕ Deteksi Dini Penyakit Kopi Robusta IG Pagar Alam")
st.caption("Aplikasi **Offline-First** Berbasis **MobileViT-XS INT8 (LiteRT)** • Dilengkapi **Laman Admin Database Foto Pembanding**")

if not os.path.exists(MODEL_PATH):
    st.error(f"Berkas model `{MODEL_PATH}` tidak ditemukan.")
    st.stop()

interpreter = load_model()
labels = load_labels()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

tab_detect, tab_admin, tab_info = st.tabs([
    "🔍 Deteksi Penyakit (Petani)",
    "🛠️ Laman Admin: Database Foto Pembanding",
    "📊 Analisis & Ringkasan Sistem"
])

# ------------------------------------------------------------------------------
# TAB 1: DETEKSI PENYAKIT & PERBANDINGAN DENGAN DATABASE REFERENSI
# ------------------------------------------------------------------------------
with tab_detect:
    uploaded_file = st.file_uploader("Unggah foto daun atau buah kopi (JPG/PNG)", type=["jpg", "jpeg", "png"], key="scan_upload")

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        col_img, col_res = st.columns([1, 1.2])

        with col_img:
            st.image(image, caption="Citra Input Lapangan", use_container_width=True)

        img_resized = image.resize(IMG_SIZE)
        input_arr = np.expand_dims(np.asarray(img_resized, dtype=np.float32) / 255.0, axis=0)

        start = time.perf_counter()
        interpreter.set_tensor(input_details[0]["index"], input_arr)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_details[0]["index"])[0]
        latency_ms = (time.perf_counter() - start) * 1000.0

        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]
        confidence = float(probs[pred_idx])

        with col_res:
            st.subheader("Hasil Diagnosis Model")
            m1, m2 = st.columns(2)
            m1.metric("Prediksi", pred_label.replace("_", " "))
            m2.metric("Keyakinan", f"{confidence*100:.2f}%", f"{latency_ms:.1f} ms")

            if confidence < CONF_THRESHOLD:
                st.warning(
                    f"Tingkat keyakinan di bawah ambang batas ({CONF_THRESHOLD*100:.0f}%). "
                    "Disarankan mengambil foto ulang dengan pencahayaan lebih baik dan jarak lebih dekat."
                )
            else:
                st.success(f"**Rekomendasi Penanganan:** {RECOMMENDATIONS.get(pred_label, '-')}")

            df_probs = pd.DataFrame({
                "Kelas": [lbl.replace("_", " ") for lbl in labels],
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs]
            }).sort_values("Probabilitas (%)", ascending=False)
            st.bar_chart(df_probs.set_index("Kelas"))

        # Tampilkan Foto Pembanding dari Database Admin untuk kelas yang terdeteksi
        conn = sqlite3.connect(DB_PATH)
        ref_rows = conn.execute(
            "SELECT image_path, notes, contributor FROM reference_leaf_images WHERE disease_label = ? ORDER BY created_at DESC LIMIT 3",
            (pred_label,)
        ).fetchall()
        conn.close()

        if ref_rows:
            st.divider()
            st.subheader(f"📸 Foto Daun Pembanding dari Database Admin ({pred_label.replace('_', ' ')})")
            ref_cols = st.columns(len(ref_rows))
            for idx, (r_path, r_notes, r_contrib) in enumerate(ref_rows):
                if os.path.exists(r_path):
                    ref_cols[idx].image(r_path, caption=f"{r_notes or '-'} ({r_contrib or 'Admin'})", use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: LAMAN ADMIN INPUT DATABASE FOTO DAUN KOPI PEMBANDING
# ------------------------------------------------------------------------------
with tab_admin:
    st.subheader("🛠️ Manajemen Database Foto Daun Kopi Pembanding")
    st.info("Unggah foto daun/buah kopi yang telah tervalidasi pakar/PPL sebagai referensi visual pembanding bagi petani.")

    with st.form("form_admin_ref", clear_on_submit=True):
        c1, c2 = st.columns(2)
        ref_label = c1.selectbox("Kelas Penyakit / Kondisi", labels, format_func=lambda x: x.replace("_", " "))
        contributor = c2.text_input("Nama Validator / PPL / Admin", value="Tim Peneliti / PPL Pagar Alam")
        notes = st.text_area("Catatan Gejala / Ciri Khas Visual", placeholder="Contoh: Bercak oranye berbentuk serbuk di permukaan bawah daun.")
        ref_file = st.file_uploader("Unggah Foto Referensi (JPG/PNG)", type=["jpg", "jpeg", "png"], key="admin_upload")
        submitted = st.form_submit_button("Simpan ke Database Pembanding")

        if submitted:
            if ref_file is None:
                st.error("Silakan pilih file foto daun kopi pembanding terlebih dahulu.")
            else:
                ref_id = str(uuid.uuid4())
                save_path = os.path.join(REF_IMG_DIR, f"{ref_label}_{ref_id[:8]}.jpg")
                Image.open(ref_file).convert("RGB").save(save_path, quality=90)

                conn = sqlite3.connect(DB_PATH)
                conn.execute(
                    "INSERT INTO reference_leaf_images (id, disease_label, image_path, notes, contributor, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (ref_id, ref_label, save_path, notes.strip(), contributor.strip(), int(time.time() * 1000))
                )
                conn.commit()
                conn.close()
                st.success(f"Foto pembanding **{ref_label.replace('_', ' ')}** berhasil disimpan ke database lokal!")

    st.divider()
    st.subheader("📚 Daftar Foto Pembanding Tersimpan")
    conn = sqlite3.connect(DB_PATH)
    df_refs = pd.read_sql_query(
        "SELECT id, disease_label, image_path, notes, contributor FROM reference_leaf_images ORDER BY created_at DESC",
        conn
    )
    conn.close()

    if df_refs.empty:
        st.caption("Belum ada foto pembanding di database. Silakan unggah melalui formulir di atas.")
    else:
        for _, row in df_refs.iterrows():
            col_a, col_b, col_c = st.columns([1, 3, 1])
            if os.path.exists(row["image_path"]):
                col_a.image(row["image_path"], width=120)
            col_b.markdown(f"**{row['disease_label'].replace('_', ' ')}**")
            col_b.markdown(f"Catatan: {row['notes'] or '-'}")
            col_b.markdown(f"*Validator: {row['contributor'] or '-'}*")
            if col_c.button("Hapus", key=f"del_{row['id']}"):
                conn = sqlite3.connect(DB_PATH)
                conn.execute("DELETE FROM reference_leaf_images WHERE id = ?", (row["id"],))
                conn.commit()
                conn.close()
                if os.path.exists(row["image_path"]):
                    os.remove(row["image_path"])
                st.rerun()

# ------------------------------------------------------------------------------
# TAB 3: RINGKASAN SISTEM & STATISTIK DATABASE
# ------------------------------------------------------------------------------
with tab_info:
    st.subheader("📊 Ringkasan Arsitektur & Database Pembanding")
    conn = sqlite3.connect(DB_PATH)
    total_refs = conn.execute("SELECT COUNT(*) FROM reference_leaf_images").fetchone()[0]
    conn.close()
    st.metric("Total Foto Daun Pembanding Tersimpan", total_refs)
    st.markdown("""
    - **Arsitektur Model:** MobileViT-XS (Hybrid CNN + Multi-Head Self-Attention)
    - **Format Deployment:** LiteRT / TensorFlow Lite INT8 (`mobilevit_xs_kopi_int8.tflite`)
    - **Ambang Batas Keyakinan:** ≥ 70% (*reject option* untuk menghindari salah diagnosis di area *blank-spot*)
    - **Database Lokal:** SQLite (kompatibel dengan Room Database Android)
    """)

    analysis_md_path = "ANALISIS_AKADEMIS_DAN_SOLUSI.md"
    if os.path.exists(analysis_md_path):
        st.divider()
        with st.expander("📄 Lihat Laporan Analisis Akademis & Solusi (Jangka Pendek & Panjang)", expanded=True):
            with open(analysis_md_path, "r", encoding="utf-8") as f_md:
                st.markdown(f_md.read())
