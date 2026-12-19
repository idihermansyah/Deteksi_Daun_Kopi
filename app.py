import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Deteksi Penyakit Kopi Robusta IG Pagar Alam",
    page_icon="☕",
    layout="centered"
)

MODEL_PATH = "mobilevit_xs_kopi_int8.tflite"
LABELS_PATH = "labels.txt"
IMG_SIZE = (256, 256)
CONF_THRESHOLD = 0.7

RECOMMENDATIONS = {
    "Karat_Daun": "Pangkas ranting terinfeksi, atur naungan kebun agar sirkulasi udara baik, dan pertimbangkan fungisida tembaga sesuai anjuran PPL.",
    "Bercak_Daun": "Perbaiki drainase dan pemupukan berimbang (Kalium & Nitrogen), serta bersihkan gulma di sekitar piringan tanaman.",
    "PBKo": "Lakukan petik bubuk (sanitasi buah jatuh), pasang perangkap Hypotan/feromon, atau aplikasikan agen hayati Beauveria bassiana.",
    "Sehat": "Tanaman dalam kondisi sehat. Pertahankan pemeliharaan rutin dan pemantauan berkala."
}

@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter

@st.cache_data
def load_labels():
    with open(LABELS_PATH, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

st.title("☕ Deteksi Dini Penyakit Kopi Robusta IG")
st.caption("Prototipe Uji Coba Web • Arsitektur **MobileViT-XS INT8 (LiteRT)** • Kota Pagar Alam")

if not os.path.exists(MODEL_PATH):
    st.error(f"Berkas model `{MODEL_PATH}` tidak ditemukan.")
    st.stop()

interpreter = load_model()
labels = load_labels()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

uploaded_file = st.file_uploader("Unggah foto daun atau buah kopi (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Citra Input", use_container_width=True)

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

    st.divider()
    st.subheader("Hasil Diagnosis Model")
    col1, col2 = st.columns(2)
    col1.metric("Prediksi", pred_label.replace("_", " "))
    col2.metric("Keyakinan", f"{confidence*100:.2f}%", f"{latency_ms:.1f} ms")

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
