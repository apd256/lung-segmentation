// Laporan ini disusun menggunakan Typst. Untuk dapat mengekspornya ke dalam PDF, bisa dilakukan dengan memasang program typst di perangkat lokal.
//
// Pelajari lebih lanjut mengenai Typst: https://typst.app

// #import "@preview/charged-ieee:0.1.4": *
#import "ieee_id.typ": *
#import "@preview/codelst:2.0.2": sourcecode

#set text(lang: "id")

#show: ieee.with(
  title: [Deteksi Penyakit Tuberculosis Menggunakan Citra X-ray Dengan Pendekatan Pengolahan dan Analisis Citra Digital],
  abstract: [Tuberkulosis (TB) merupakan penyakit infeksi paru yang masih menjadi salah satu penyebab kematian tertinggi di dunia. Diagnosis berbasis citra X-ray sering kali dilakukan secara manual oleh tenaga medis, sehingga berpotensi menimbulkan perbedaan interpretasi serta memerlukan waktu yang tidak sedikit. Pada proyek ini dikembangkan sebuah sistem deteksi Tuberkulosis berbasis pengolahan citra digital dan machine learning non–deep learning yang dirancang untuk bekerja secara efisien dan dapat diimplementasikan pada perangkat dengan sumber daya terbatas. Proses analisis dimulai dari tahap preprocessing menggunakan histogram equalization, diikuti segmentasi paru menggunakan Gaussian Blur, Otsu Thresholding, morphological closing, dan analisis komponen terhubung guna memperoleh area paru. Ekstraksi fitur tekstur dilakukan menggunakan Gray Level Co-occurrence Matrix (GLCM) serta fitur statistik berupa nilai rata-rata dan standar deviasi intensitas citra. Fitur yang diperoleh digunakan untuk melatih model klasifikasi Random Forest dan Support Vector Machine (SVM) dengan dataset TBX11K Simplified. Sistem diintegrasikan ke dalam aplikasi berbasis Streamlit, sehingga pengguna dapat mengunggah citra, melihat hasil segmentasi, serta memperoleh prediksi kondisi secara interaktif. Hasil implementasi menunjukkan bahwa model berbasis fitur tekstur mampu mendeteksi TB secara efektif tanpa memerlukan komputasi besar, sehingga berpotensi menjadi alat bantu diagnosis awal di fasilitas kesehatan.],
  index-terms: (
    "Tuberkulosis",
    "Pengolahan Citra Digital",
    "Segmentasi Paru-Paru",
    "GLCM",
    [_Machine Learning_],
    [_Random Forest_],
    "SVM",
    [_X-ray_],
    "Streamlit",
  ),
  authors: (
    (
      name: "Muhammad Aditya Pratama Dirgantara",
      department: [Fakultas Matematika & Ilmu Pengetahuan Alam],
      organization: "Universitas Gadjah Mada",
    ),
    (
      name: "Chelvin Aryo Bimantoro",
      department: [Fakultas Matematika & Ilmu Pengetahuan Alam],
      organization: "Universitas Gadjah Mada",
    ),
  ),
  paper-size: "a4",
)

= Pendahuluan

TBC (Tuberkulosis Paru) adalah penyakit infeksius yang disebabkan oleh bakteri Mycobacterium tuberculosis dan menginfeksi organ paru-paru. Penyakit ini menyebar melalui udara yang dikeluarkan oleh penderita TBC saat batuk atau bersin. Gejala utama TBC meliputi batuk berdahak yang berlangsung selama dua minggu atau lebih, serta gejala tambahan seperti batuk berdahak berdarah, sesak napas, penurunan berat badan, penurunan nafsu makan, lemas, berkeringat pada malam hari, dan demam yang berlangsung lebih dari satu bulan. Berdasarkan data dari World Health Organization pada tahun 2018, sekitar sepuluh juta orang di dunia menderita TBC, dengan 98 ribu di antaranya meninggal dunia.
Pencegahan penyebaran TBC sangat penting untuk mencegah penyakit ini semakin meluas. Salah satu langkah pencegahan yang dapat dilakukan adalah dengan mendiagnosis orang yang terindikasi terjangkit TBC. Rontgen dada (chest x-ray) merupakan metode yang umum digunakan untuk mendiagnosis TBC . Pada prosedur rontgen, sinar-X difokuskan pada area tubuh yang akan dianalisis untuk mendeteksi adanya kelainan pada paru-paru. Namun, saat ini proses pembacaan hasil rontgen masih dilakukan secara manual oleh dokter, yang dapat mengakibatkan perbedaan interpretasi antar dokter satu dengan lainnya. Oleh karena itu, dibutuhkan sebuah sistem yang dapat mendukung pengambilan keputusan dalam pembacaan hasil rontgen guna meningkatkan akurasi dan konsistensi diagnosis.
Seiring dengan perkembangan teknologi, kecerdasan buatan (AI) telah memberikan kontribusi besar dalam bidang medis, khususnya dalam membantu dokter dalam proses diagnosis. Salah satu aplikasi AI yang menjanjikan adalah machine learning, yang memungkinkan komputer untuk belajar dari data dan membantu menganalisis hasil citra medis dengan akurasi yang tinggi. Machine learning dapat digunakan untuk menganalisis gambar medis, seperti hasil rontgen, dan mendeteksi pola yang mungkin terlewat oleh mata manusia. Dengan menggunakan model machine learning yang tepat, proses pembacaan rontgen dapat menjadi lebih cepat, akurat, dan konsisten.
Dalam konteks TBC, teknologi machine learning dapat digunakan untuk mendeteksi kelainan pada gambar rontgen dada, yang membantu dokter dalam mengambil keputusan diagnosis yang lebih tepat. Berbagai algoritma dalam machine learning, seperti support vector machines (SVM), random forests, atau neural networks, telah terbukti efektif dalam klasifikasi citra medis. Penelitian ini bertujuan untuk mengembangkan sebuah sistem berbasis machine learning untuk mendukung dokter dalam menganalisis hasil chest x-ray, guna meningkatkan kecepatan dan akurasi diagnosis TBC, serta implementasinya dalam bentuk aplikasi berbasis Android yang dapat digunakan di berbagai fasilitas kesehatan.

= Metode Penelitian

== Akuisisi

Data yang akan diambil adalah *TBX11K Simplified* (versi TBX11K yang telah disimplifikasi) oleh *vbookshelf* diambil dari Kaggle. Dataset ini memiliki jumlah sampel citra sebesar 11,7 ribu yang terdiri dari citra yang akan dilatih dan citra uji coba (diawali dengan nama "unknown\_\*.png").

#image(
  "./assets/inbox-1086574-a637d3837c261605a3c2f71a18a9b6f0-Screenshot 2023-02-08 at 12.26.29.png",
)

== Enhancement
Proses enhancement bertujuan untuk meningkatkan kualitas citra agar lebih jelas dan mudah untuk dianalisis. Citra x-ray yang digunakan untuk mendeteksi tuberculosis sering kali mengandung noise, kontras rendah, atau detail yang kurang jelas, yang dapat menghambat proses analisis dan deteksi. Oleh karena itu, penting untuk menerapkan teknik enhancement guna memaksimalkan informasi yang ada pada gambar.

*_Histogram Equalization_* adalah teknik enhancement yang digunakan untuk meningkatkan kontras citra. Teknik ini bekerja dengan cara meratakan distribusi intensitas piksel dalam citra, sehingga perbedaan antara area terang dan gelap menjadi lebih jelas. Histogram equalization sangat berguna ketika gambar memiliki kontras rendah atau gambar latar belakang gelap dan bagian penting (seperti area paru-paru) sulit dibedakan. Dengan meningkatkan kontras, fitur-fitur yang relevan menjadi lebih mudah dikenali.
Filtering digunakan untuk mengurangi noise yang dapat mengganggu detail penting dalam citra. Noise sering kali muncul dalam citra medis akibat faktor teknis atau kualitas gambar yang rendah. Filter seperti *_Gaussian Filter_* atau *_Median Filter_* digunakan untuk meratakan intensitas piksel di sekitar piksel pusat, menghilangkan gangguan yang mungkin disebabkan oleh noise sambil mempertahankan tepi yang penting. Median filter sangat efektif dalam menghilangkan noise jenis salt-and-pepper, yang sering muncul dalam gambar medis.

*_Image Sharpening_* juga dapat digunakan sebagai bagian dari teknik enhancement. Proses ini mengarah pada peningkatan ketajaman gambar dengan menyoroti detail yang ada, seperti tepi dan kontur area paru-paru. Ini dapat membantu model deteksi dalam mengenali batas antara jaringan sehat dan yang terinfeksi lebih jelas.

Dengan melakukan enhancement, citra yang dihasilkan akan lebih mudah diproses untuk tahap-tahap analisis selanjutnya, sehingga model dapat bekerja dengan lebih baik dan akurat.
== Segmentasi
Segmentasi adalah teknik penting dalam pengolahan citra yang bertujuan untuk memisahkan bagian citra yang relevan dengan analisis, yang dalam hal ini adalah bagian paru-paru yang terinfeksi tuberculosis (TB). Segmentasi ini mengisolasi bagian paru-paru dari latar belakang, memungkinkan analisis lebih lanjut tanpa gangguan dari informasi yang tidak relevan.

*_Thresholding_* adalah teknik segmentasi yang paling sederhana dan digunakan untuk memisahkan objek dalam citra berdasarkan nilai intensitas piksel. Dalam konteks x-ray, teknik ini bekerja dengan memilih sebuah nilai ambang (threshold), dan semua piksel yang memiliki intensitas lebih tinggi atau lebih rendah dari nilai tersebut akan dikelompokkan dalam objek atau latar belakang. Misalnya, bagian paru-paru yang memiliki intensitas lebih terang dibandingkan dengan latar belakang yang lebih gelap bisa dipisahkan dengan thresholding, meskipun teknik ini sering kali membutuhkan penyesuaian yang hati-hati tergantung pada kualitas gambar.

*_Region Growing_* adalah teknik segmentasi yang lebih canggih yang memulai segmentasi dari titik-titik awal yang sudah diketahui (seed points). Proses ini kemudian berkembang dengan menambahkan piksel-piksel yang memiliki kesamaan karakteristik dengan seed points, seperti intensitas atau tekstur. Teknik ini lebih fleksibel dan dapat menangani kondisi citra yang lebih kompleks di mana batas objek tidak selalu tajam atau jelas, seperti pada gambar paru-paru yang terkadang memiliki perubahan intensitas yang bertahap.
Edge Detection, seperti Canny Edge Detection, adalah teknik segmentasi lain yang dapat digunakan untuk mendeteksi tepi-tepi dalam citra. Teknik ini sangat berguna untuk mendeteksi batas antara area paru-paru dan latar belakang, yang memungkinkan proses analisis untuk memfokuskan hanya pada area yang relevan. Pendekatan ini efektif dalam memetakan kontur organ dan membantu model mengisolasi bagian yang perlu dianalisis lebih lanjut.
Segmentasi yang efektif akan memungkinkan model untuk fokus hanya pada bagian paru-paru, sehingga meminimalkan kebingungannya dengan noise atau area lain yang tidak penting dalam citra x-ray.

== Feature Extraction
Ekstraksi fitur adalah tahap krusial dalam deteksi penyakit berbasis citra, yang bertujuan untuk menggali informasi penting dari citra yang dapat digunakan untuk klasifikasi. Di sini, fitur-fitur tekstur, bentuk, dan pola dalam gambar akan diidentifikasi untuk membantu membedakan antara gambar yang sehat dan yang menunjukkan tanda-tanda tuberculosis.

*GLCM (Gray-Level Co-occurrence Matrix)* adalah salah satu teknik ekstraksi fitur tekstural yang paling sering digunakan. GLCM menghitung frekuensi pasangan nilai piksel dengan intensitas tertentu yang muncul pada jarak tertentu dalam citra. Matriks ini memberikan wawasan tentang hubungan antara piksel-piksel di dalam gambar dan menangkap karakteristik tekstur seperti kekasaran, kehalusan, kontras, dan energi. Dalam konteks x-ray paru-paru, GLCM sangat berguna untuk mendeteksi perubahan tekstur pada jaringan paru-paru yang dapat menunjukkan adanya kelainan seperti lesi atau infeksi yang terkait dengan tuberculosis.

== Modelling

Setelah fitur direpresentasikan, langkah selanjutnya adalah pemilihan dan pelatihan model pembelajaran mesin untuk klasifikasi citra berdasarkan fitur-fitur yang telah diekstraksi. Model ini bertugas untuk membedakan gambar x-ray yang sehat dengan yang menunjukkan tanda-tanda tuberculosis.

*_Support Vector Machine (SVM)_* adalah salah satu algoritma yang sering digunakan dalam klasifikasi berbasis fitur. SVM bekerja dengan mencari hyperplane optimal yang memisahkan dua kelas data dengan margin terbesar. Model ini dapat menangani data non-linear dengan menggunakan kernel, memungkinkan model untuk bekerja dengan data yang memiliki hubungan kompleks antara fitur. SVM sangat baik dalam klasifikasi data dengan dimensi tinggi, seperti gambar x-ray.

*_Random Forest (RF)_* adalah algoritma ensemble yang menggunakan banyak pohon keputusan untuk meningkatkan akurasi dan mengurangi overfitting. Setiap pohon dalam Random Forest dilatih pada subset acak dari data, dan keputusan akhir didasarkan pada suara mayoritas dari semua pohon. Metode ini sangat baik dalam menangani data dengan kombinasi fitur kompleks dan dapat mengatasi masalah overfitting dengan lebih efektif.

== Training & Evaluasi

Setiap model klasifikasi akan diuji dengan berbagai kombinasi fitur ini untuk mengevaluasi sejauh mana masing-masing fitur berkontribusi dalam meningkatkan akurasi klasifikasi. Dengan demikian, penelitian ini tidak hanya berfokus pada pemilihan metode klasifikasi terbaik, tetapi juga pada eksplorasi kombinasi fitur yang memberikan performa optimal dalam setiap model klasifikasi.

Evaluasi performa klasifikasi akan dilakukan dengan menggunakan berbagai metrik, termasuk:

Accuracy: Mengukur seberapa banyak prediksi yang benar dibandingkan dengan total jumlah data. Metrik ini memberikan gambaran umum kinerja model.

Precision: Mengukur seberapa banyak prediksi positif yang benar-benar positif.

Recall: Mengukur seberapa banyak data positif yang benar-benar terdeteksi.

F1-Score: Merupakan rata-rata harmonis dari precision dan recall, memberikan gambaran yang lebih baik tentang keseimbangan antara kedua metrik tersebut.

Metrik ini digunakan untuk menilai efektivitas setiap model dalam berbagai skenario kombinasi fitur. Dengan pendekatan ini, penelitian ini diharapkan dapat mengidentifikasi kombinasi fitur serta metode klasifikasi yang paling optimal dalam mengenali x-ray tuberculosis berdasarkan karakteristik visualnya.

= Implementasi

Bagian ini menjelaskan tahap implementasi dari sistem deteksi Tuberkulosis (TB) berbasis machine learning menggunakan fitur tekstur GLCM dan segmentasi paru non-deep learning. Implementasi meliputi pembangunan antarmuka aplikasi, persiapan dataset, preprocessing citra, ekstraksi fitur, pelatihan model, hingga visualisasi hasil prediksi. Seluruh proses diimplementasikan melalui bahasa pemrograman Python menggunakan beberapa pustaka seperti OpenCV,

Scikit-image, Scikit-learn, NumPy, Pandas, dan Streamlit sebagai antarmuka interaktif.

Implementasi ini dirancang untuk menghasilkan sistem yang mampu melakukan prediksi TB pada citra X-ray secara efisien, tanpa mengandalkan model deep learning yang membutuhkan sumber daya komputasi besar. Pendekatan yang digunakan berfokus pada pemanfaatan fitur tekstur berbasis GLCM, segmentasi paru sederhana, dan model machine learning konvensional.

== Arsitektur Sistem

Pada subbab ini dijelaskan arsitektur sistem yang digunakan dalam pengembangan aplikasi deteksi Tuberkulosis berbasis machine learning. Arsitektur sistem berfungsi sebagai kerangka dasar yang menggambarkan bagaimana setiap komponen dalam sistem saling berinteraksi dan memproses data secara berurutan.

Arsitektur ini dirancang secara modular sehingga setiap tahapan mulai dari input citra X-ray, preprocessing, segmentasi paru, ekstraksi fitur, pelatihan model, hingga prediksi—dapat dijalankan secara independen namun tetap terintegrasi. Dengan pendekatan modular ini, proses implementasi menjadi lebih terstruktur, mudah dipahami, serta memudahkan pengembangan dan pemeliharaan sistem di masa mendatang. Arsitektur sistem menggambarkan alur dari input citra X-ray hingga keluaran prediksi model. Sistem secara umum terdiri dari lima komponen utama:

+ modul input citra,
+ modul preprocessing,
+ modul segmentasi paru,
+ modul ekstraksi fitur, dan
+ modul klasifikasi.

== Implementasi Preprocessing Citra

Pada tahap ini menjelaskan implementasi tahap preprocessing citra yang berfungsi untuk menyiapkan citra X-ray sebelum memasuki proses segmentasi dan ekstraksi fitur. Preprocessing merupakan langkah penting dalam pengolahan citra karena kualitas dan konsistensi citra sangat memengaruhi akurasi fitur yang diekstraksi serta performa model klasifikasi. Pada tahap ini dilakukan serangkaian operasi seperti perubahan ukuran, normalisasi intensitas, dan peningkatan kontras untuk memastikan setiap citra berada dalam kondisi yang seragam. Dengan preprocessing yang baik, sistem dapat menghasilkan fitur yang lebih representatif dan stabil, sehingga meningkatkan keandalan hasil deteksi Tuberkulosis.

Tahapan preprocessing meliputi:

+ Resize citra ke ukuran 256×256 piksel
+ Konversi ke grayscale (jika diperlukan)
+ Histogram Equalization untuk meningkatkan kontras
+ Normalisasi intensitas

Potongan kode implementasi:

#sourcecode[
  ```py
  img = cv2.resize(img, (256, 256))
  img_eq = exposure.equalize_hist(img)
  ```
]

== Implementasi Segmentasi Paru-Paru

Pada tahapan ini menjelaskan implementasi tahap segmentasi paru-paru pada citra X-ray yang bertujuan untuk memisahkan area paru dari struktur anatomi lain di sekitarnya. Segmentasi merupakan langkah penting karena proses ekstraksi fitur dan klasifikasi hanya relevan apabila dilakukan pada area paru, bukan pada latar belakang atau bagian tubuh lainnya. Pada penelitian ini digunakan metode segmentasi non deep learning yang mengombinasikan teknik thresholding, operasi morfologi, dan analisis komponen terhubung. Pendekatan ini dipilih karena relatif ringan secara komputasi namun tetap mampu menghasilkan mask area paru yang cukup baik untuk kebutuhan ekstraksi fitur tekstur. Dengan segmentasi yang tepat, sistem dapat menganalisis area paru secara lebih fokus dan meningkatkan kualitas fitur yang diperoleh.. Segmentasi dilakukan menggunakan metode thresholding dan morfologi untuk memperoleh area paru.

Tahapan segmentasi:

+ Gaussian Blur
+ Otsu Thresholding
+ Morphological Closing
+ Connected Components
+ Pengambilan komponen terbesar
+ Parameter yang digunakan:
+ Kernel Gaussian: (5,5)
+ Kernel morfologi: (7,7)

Area minimum komponen paru: > 5000 px

#sourcecode[
  ```py
  _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.OTSU)
  closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
  ```
]

== Implementasi Pelatihan Model Machine Learning
Subbab ini menjelaskan implementasi proses pelatihan model machine learning yang digunakan untuk melakukan klasifikasi citra X-ray menjadi dua kategori, yaitu Tuberkulosis (TB) dan Normal. Pelatihan model dilakukan menggunakan dua algoritma berbeda, yakni Random Forest dan Support Vector Machine (SVM). Pemilihan kedua algoritma ini didasarkan pada performanya yang baik dalam menangani data berukuran kecil hingga menengah serta kemampuannya dalam bekerja dengan fitur numerik hasil ekstraksi GLCM.
Tahap pelatihan model dilakukan setelah dataset selesai diproses, sehingga seluruh fitur dan label (X dan y) telah siap digunakan. Untuk mencegah terjadinya overfitting, dataset dibagi menjadi data latih dan data uji menggunakan metode train-test split dengan rasio 80:20. Setelah model dilatih, proses evaluasi dilakukan untuk menilai kinerja model menggunakan metrik akurasi dan classification report.

=== Pembagian Dataset
Dataset hasil pemrosesan dibagi menjadi:

- 80% untuk training
- 20% untuk testing

Tujuannya untuk memastikan bahwa model tidak hanya menghafal data latih, tetapi juga mampu melakukan generalisasi pada data baru.

#sourcecode[
  ```py
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
  ```
]

=== Model Random Forest
Random Forest adalah algoritma berbasis ensemble learning yang menggabungkan banyak decision tree untuk menghasilkan prediksi yang lebih stabil. Model ini dipilih karena:

- tahan terhadap noise
- tidak memerlukan normalisasi fitur
- cocok untuk dataset non-linear

= Kesimpulan

Secara keseluruhan, implementasi sistem deteksi Tuberkulosis (TB) berbasis citra X-Ray pada bab ini telah berhasil mengintegrasikan seluruh tahapan pemrosesan citra, ekstraksi fitur, pelatihan model Machine Learning, serta penyajiannya dalam bentuk aplikasi berbasis web menggunakan Streamlit. Setiap komponen yang diimplementasikan saling mendukung sehingga menghasilkan sebuah sistem yang fungsional dan mudah digunakan.
Tahap preprocessing citra memastikan kualitas citra lebih konsisten sebelum dilakukan proses analisis. Segmentasi paru-paru yang diterapkan bertujuan untuk memfokuskan area analisis pada bagian paru sehingga fitur yang diekstraksi lebih relevan dengan kondisi TB. Ekstraksi fitur dilakukan menggunakan metode Gray Level Co-occurrence Matrix (GLCM) serta fitur statistik sederhana, yang kemudian digunakan sebagai masukan bagi model Random Forest dan SVM.
Proses pelatihan model yang dilakukan pada aplikasi memungkinkan pembentukan model klasifikasi yang dapat membedakan kondisi TB dan normal berdasarkan fitur tekstur citra. Kedua model tersebut kemudian diintegrasikan ke dalam aplikasi Streamlit sehingga pengguna dapat melakukan prediksi secara langsung melalui antarmuka web. Selain itu, penerapan session state untuk penyimpanan sementara model meningkatkan efisiensi dengan menghindari pelatihan ulang pada setiap interaksi.
Dengan seluruh tahapan implementasi yang telah dilakukan, sistem ini menunjukkan bahwa pendekatan non deep learning melalui kombinasi segmentasi citra, ekstraksi fitur GLCM, dan model klasifikasi konvensional mampu digunakan sebagai solusi deteksi awal Tuberkulosis pada citra X-ray. Hasil integrasi dalam aplikasi Streamlit juga meningkatkan aksesibilitas dan mempermudah pengujian sistem oleh pengguna tanpa harus berinteraksi langsung dengan kode program.
