# Membandingkan VGG16, ResNet50, dan MobileNetV2 untuk Deteksi Penyakit Daun Tomat

Ini catatan dari eksperimen saya membandingkan tiga arsitektur CNN untuk klasifikasi penyakit daun tomat, dilatih menggunakan CPU (tanpa GPU). Hasilnya cukup menarik untuk dibahas — bukan hanya soal model mana yang paling unggul, tapi juga soal salah satu model yang menunjukkan pola performa yang tidak terduga.

![Cover](assets/cover.jpg)
*Caption: Sampah daun tomat sehat vs sakit*

## Ringkasan cepat

| Model | Akurasi | F1-Score (Macro) | Catatan |
|---|---|---|---|
| **MobileNetV2** | **78%** | 0.77 | Paling stabil & efisien |
| VGG16 | 74% | 0.74 | Solid, tapi lambat konvergen |
| ResNet50 | 18% | 0.08 | Belum berhasil menggeneralisasi — polanya menarik untuk dibahas |

Model yang paling ringan justru unggul, sementara model yang secara arsitektur lebih kompleks belum menunjukkan performa yang sepadan pada skenario ini. Berikut ceritanya.

## Kenapa saya coba ini

Tomat (*Solanum lycopersicum*) itu komoditas yang lumayan rentan penyakit daun, dan selama ini identifikasinya masih banyak dilakukan manual — lambat, subjektif, dan susah diskalakan. Jadi saya penasaran, dengan pendekatan transfer learning sederhana, arsitektur CNN mana yang paling cocok dipakai kalau sumber dayanya terbatas (dalam kasus saya: cuma CPU).

Tiga arsitektur yang saya bandingkan:

- **VGG16** — sekuensial, filter 3×3 berlapis
- **ResNet50** — pakai residual/skip connection untuk jaringan dalam
- **MobileNetV2** — depthwise separable convolution, didesain buat efisiensi

Semua diuji di dataset **Tomato Leaf Disease Detection** (Kaggle), 10 kelas: 9 jenis penyakit + 1 kondisi sehat.

## Setup singkat

- Data: 3.000 citra training (300/kelas), 500 citra validasi (50/kelas) — saya reduksi dari dataset aslinya biar training di CPU nggak makan waktu berhari-hari
- Preprocessing: resize 224×224, normalisasi rescale 1/255, augmentasi (rotasi, shift, shear, zoom, flip)
- Base model: pre-trained ImageNet, di-*freeze* (feature extraction), lalu ditambah `GlobalAveragePooling2D` → `Dense(256, ReLU)` → `Dropout(0.5)` → `Dense(10, Softmax)`
- Optimizer Adam, loss Categorical Crossentropy, 15 epoch dengan early stopping (`patience=5`), batch size 32
- Semua jalan di TensorFlow/Keras, CPU-only

## Hasilnya

![Grafik akurasi dan loss validasi](assets/grafik-perbandingan-akurasi-loss.png)
*Caption: Perbandingan akurasi & loss validasi ketiga model selama training*

### MobileNetV2 — juara tak terduga

Akurasinya 78%, dan paling menonjol di kelas *Tomato Yellow Leaf Curl Virus* (F1-score 0.96). Loss-nya turun stabil, nggak ada tanda overfitting parah. Kesalahan klasifikasi paling sering muncul antara *Target Spot* dan *Early blight* — masuk akal, dua-duanya sama-sama punya pola bercak cokelat yang memang mirip kalau dilihat sekilas.

![Confusion Matrix MobileNetV2](assets/confusion-matrix-mobilenetv2.png)
*Caption: Confusion matrix MobileNetV2*

### VGG16 — solid, tapi berat

Akurasi 74%. Sempurna (recall 1.00) di kelas *Tomato mosaic virus*, tapi kesulitan di *Target Spot* (recall cuma 0.50). Konvergensinya jauh lebih lambat dibanding MobileNetV2 — wajar sih, parameternya jauh lebih banyak.

![Confusion Matrix VGG16](assets/confusion-matrix-vgg16.png)
*Caption: Confusion matrix VGG16*

### ResNet50 — pola kegagalan yang cukup spesifik

Bagian ini yang paling menarik perhatian saya. Akurasinya berada di angka 18%, dengan nilai precision/recall mendekati 0.00 di sebagian besar kelas. Namun ketika saya perhatikan confusion matrix-nya, ternyata modelnya tidak menebak secara acak — sebagian besar prediksi dari hampir semua kelas asli justru terus-menerus diarahkan ke satu kelas yang sama, yaitu *Target Spot*. Jadi bukan tebakan acak, melainkan model yang cenderung "terjebak" pada satu output dominan.

![Confusion Matrix ResNet50](assets/confusion-matrix-resnet50.png)
*Caption: Confusion matrix ResNet50*

Di laporan saya, kegagalan ini saya kaitkan dengan minimnya fine-tuning tambahan untuk arsitektur sedalam ResNet50 pada skenario CPU-only dan epoch terbatas ini. Dugaan saya pribadi (belum saya validasi lebih jauh secara eksperimen), penyebabnya bisa jadi kombinasi dari:

- ResNet50 biasanya butuh skema normalisasi input yang lebih spesifik dibanding VGG16/MobileNetV2 — kalau tetap pakai rescale generik 1/255, distribusi input bisa nggak sesuai dengan ekspektasi bobot pre-trained-nya
- Perilaku BatchNorm pada base model yang di-freeze bisa nggak konsisten antara mode training dan inference
- Learning rate yang saya pakai mungkin cocok untuk arsitektur yang lebih dangkal, tapi belum tentu pas untuk jaringan sedalam ResNet50

Ini masih dugaan, bukan sesuatu yang saya buktikan lewat eksperimen tambahan — tapi jadi salah satu hal pertama yang mau saya cek kalau lanjut riset ini.

**Pelajarannya:** sebaiknya tidak terburu-buru menyimpulkan "arsitektur yang lebih dalam pasti sulit menggeneralisasi" sebelum benar-benar memastikan tidak ada masalah di pipeline preprocessing.

## Hal menarik lain: model dengan performa rendah justru paling percaya diri

Saat saya uji melalui dashboard interaktif (upload gambar, lihat prediksi ketiga model sekaligus), ada pola yang tidak terlihat hanya dari angka akurasi:

- **MobileNetV2 & VGG16** — pada gambar yang ambigu, confidence score-nya cenderung berada di kisaran menengah (40–55%). Ini menandakan model cukup "sadar" akan ketidakpastiannya.
- **ResNet50** — cukup sering salah prediksi, namun confidence-nya justru di atas 90%. Ini pola *overconfidence* yang cukup umum terjadi; kemungkinan model lebih fokus pada noise di latar belakang dibanding fitur penyakit yang sebenarnya.

Ini yang membuat saya semakin yakin: **akurasi statis saja belum cukup** untuk menilai kesiapan sebuah model sebelum benar-benar digunakan di sistem pertanian.

## Dashboard sederhana buat bandingkan

Saya juga membuat dashboard web sederhana (Flask) untuk mengunggah satu foto daun tomat dan langsung mendapat prediksi dari ketiga model sekaligus, lengkap dengan confidence score masing-masing — sehingga tidak perlu menjalankan skrip terpisah setiap kali ingin membandingkan.
![Dashboard](assets/dashboard.jpg)
*Caption: Dashboard Komparasi Sederhana*


## Kesimpulan

1. **MobileNetV2 paling optimal** untuk kasus ini — akurasi tertinggi dengan beban komputasi paling ringan.
2. **VGG16 kompetitif**, tapi biayanya (komputasi) nggak sepadan dengan gain yang didapat.
3. **ResNet50 masih membutuhkan investigasi lebih lanjut** — polanya mengindikasikan kemungkinan isu preprocessing/fine-tuning, bukan murni keterbatasan arsitektur.


---

*Ditulis berdasarkan tugas riset: "Analisis Komparatif Arsitektur CNN VGG16, ResNet50, dan MobileNetV2 dalam Klasifikasi Penyakit Daun Tanaman Tomat pada Dataset Tomato Leaf Disease Detection" — mata kuliah Computer Vision*
