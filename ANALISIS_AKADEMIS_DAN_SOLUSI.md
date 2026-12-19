# Analisis Akademis dan Solusi Sistem
## Judul Penelitian
**Aplikasi Offline-First Berbasis Lightweight Vision Transformer untuk Deteksi Dini Penyakit Kopi Robusta IG di Area Blank-Spot Kota Pagar Alam**

---

### 1. Analisis Performa & Efisiensi Model (*Edge AI*)
* **Arsitektur & Kompleksitas:** Model **MobileViT-XS** memiliki total **2,910,964 parameter**, menggabungkan keunggulan ekstraksi fitur spasial lokal (*Inverted Residual / MV2*) untuk menangkap lesi/bintik karat dengan *Multi-Head Self-Attention* untuk memahami konteks global daun kopi.
* **Efektivitas Kuantisasi Post-Training (INT8):**
  * Ukuran model FP32: **33.94 MB**
  * Ukuran model FP16: **5.71 MB**
  * Ukuran model INT8: **3.19 MB** (penyusutan **90.6%**, rasio kompresi **10.65x**)
* **Degradasi Akurasi Pasca-Kuantisasi:** Selisih akurasi antara *baseline* FP32 (**25.00%**) dan INT8 (**29.17%**) adalah **-4.17%**, dengan *Macro F1-Score* INT8 sebesar **11.29%**.
* **Kelayakan Inferensi *On-Device*:** Waktu inferensi rata-rata INT8 di CPU adalah **824.80 ms/citra**. Berdasarkan target perangkat *edge* (< 15 MB dan < 200 ms), status kelayakan sistem dinyatakan: **PERLU OPTIMASI LANJUTAN**.

### 2. Analisis Keandalan Diagnosis & Mitigasi Risiko Lapangan
* Ambang batas keyakinan (*confidence threshold*) ditetapkan pada **70%**.
* Pada *Hold-out Test Set*, tingkat penolakan (*rejection rate*) tercatat sebesar **100.00%** dengan akurasi sampel yang diterima mencapai **0.00%**.
* **Implikasi Akademis:** Mekanisme *reject option* sangat krusial pada aplikasi pertanian *real-world* guna mencegah *false diagnosis* akibat foto buram, tetesan embun, atau pencahayaan kabut di lereng Gunung Dempo.

### 3. Analisis Integrasi Arsitektur *Offline-First* & Database Lokal
* **Status Verifikasi Database SQLite (Room Schema):** **BERHASIL**
* **Kesiapan Basis Pengetahuan Lokal:** **4 SOP penyakit** tersimpan permanen di perangkat untuk akses tanpa sinyal.
* **Validasi Siklus Data:** **5 sampel** berhasil diinferensi langsung oleh model INT8 dan disimpan dengan UUID unik + koordinat GPS (`PENDING`), lalu seluruhnya (**5 sampel**) terverifikasi beralih menjadi `SYNCED`.

### 4. Sintesis Solusi untuk Area *Blank-Spot* Kota Pagar Alam
1. **Kemandirian Deteksi di Kebun:** Petani Kopi Robusta IG di Kecamatan Dempo Utara, Dempo Tengah, dan Dempo Selatan dapat mendeteksi Karat Daun, Bercak Daun, dan PBKo secara langsung tanpa kuota atau sinyal seluler.
2. **Pencegahan Duplikasi & Kehilangan Data:** Penggunaan *Primary Key* berbasis **UUID v4** yang dikombinasikan dengan antrean **WorkManager (`NetworkType.CONNECTED`)** menjamin *idempotency* saat sinyal tidak stabil.
3. **Kesiapan Diseminasi & Pengujian Multi-Platform:**
   * **Folder `siap_ke_android/`:** Siap disalin ke `app/src/main/assets/` pada proyek Android Studio.
   * **Folder `uji_coba_github_streamlit/`:** Siap diunggah ke GitHub dan di-deploy ke Streamlit Community Cloud untuk demonstrasi publik dan validasi pakar/PPL.

---

### 5. Roadmap Solusi Jangka Pendek & Jangka Panjang

#### A. Solusi Jangka Pendek (0 – 6 Bulan: Validasi & Adopsi Awal)
* **Uji Coba Lapangan (*Field Trial*) & Pengayaan Dataset Lokal:** Mengumpulkan citra lapangan tambahan langsung dari kebun Kopi Robusta IG bersama MPIG dan PPL untuk memperkaya variasi kondisi kabut, embun, dan pencahayaan lereng Gunung Dempo.
* **Pemanfaatan Laman Admin Foto Pembanding:** Mengoptimalkan tab **Laman Admin** pada aplikasi Streamlit untuk memvalidasi foto daun kopi pembanding dari pakar pertanian sebelum dijadikan acuan petani.
* **Sosialisasi & Pelatihan Petani:** Melaksanakan pendampingan penggunaan aplikasi Android *offline-first* (termasuk panduan pengambilan foto ideal agar skor keyakinan $\ge 70\%$).
* **Evaluasi Kebergunaan (*Usability Testing*):** Mengukur penerimaan pengguna menggunakan kuesioner *System Usability Scale* (SUS) di area *blank-spot*.

#### B. Solusi Jangka Panjang (6 – 24 Bulan: Skalabilitas & Integrasi Ekosistem)
* **Pemetaan Spasial Wabah (Web GIS Terintegrasi):** Menghubungkan data sinkronisasi `WorkManager` ke server pusat berbasis PostgreSQL/PostGIS untuk menampilkan peta panas (*heatmap*) sebaran Karat Daun, Bercak Daun, dan PBKo di Kota Pagar Alam secara *real-time*.
* **Pembaruan Model *Over-the-Air* (OTA) & *Active Learning*:** Memanfaatkan foto lapangan terverifikasi dari *Laman Admin* untuk melatih ulang (*re-training*) MobileViT-XS secara berkala dan mendistribusikan pembaruan `.tflite` otomatis saat perangkat terhubung Wi-Fi.
* **Ekspansi Deteksi Multi-Varietas & Defisiensi Hara:** Memperluas kelas deteksi untuk mengenali penyakit tambahan, kekurangan unsur hara daun, serta estimasi tingkat keparahan serangan (*severity grading*).
* **Kemitraan Kelembagaan:** Mengintegrasikan hasil pemantauan dengan sistem informasi Dinas Pertanian dan MPIG Kopi Robusta IG Pagar Alam sebagai dasar pengambilan kebijakan pengendalian hama terpadu.
