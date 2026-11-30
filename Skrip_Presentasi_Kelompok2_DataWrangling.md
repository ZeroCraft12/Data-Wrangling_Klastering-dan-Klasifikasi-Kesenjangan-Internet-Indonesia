# Skrip Lisan Presentasi Akhir & Bank Tanya Jawab (Kelompok 2)

**Mata Kuliah:** Data Wrangling (Semester Gasal 2026/2027) | **Program Studi:** S1 Sains Data, FMIPA Universitas Negeri Surabaya
**Tim Penyaji (Kelas 2025B):** Fathan Faqrurozi (`25031554107`) & Najwan Farhan Kusuma (`25031554045`)
**Dosen Pengampu:** Dr. Belgis Ainatul Iza, S.Si., M.Mat. dan Dr. Heri Purnawan, S.Si., M.Si.
**Alokasi Waktu Total:** 20 menit maksimal (`08:00` paparan utama terstruktur pada 21 slide + `10:00` tanya jawab teori & kode + `02:00` transisi).

---

## 1. Pembagian Porsi Waktu & Ringkasan Alur (`08:00` Tepat)

| Slide | Judul Ringkas | Penyaji | Rentang Waktu | Durasi |
| :---: | :--- | :--- | :---: | :---: |
| 01 | Analisis Kesenjangan Infrastruktur Seluler & Risiko Blankspot Indonesia | Fathan Faqrurozi | 00:00 - 00:20 | 20 dtk |
| 02 | Urgensi Masalah: Mengurai Blankspot Populasi dan Kongesti Kota | Najwan Farhan Kusuma | 00:20 - 00:45 | 25 dtk |
| 03 | Lima Sumber Data Terbuka Multi-Format (2,93 Juta Baris Mentah) | Najwan Farhan Kusuma | 00:45 - 01:05 | 20 dtk |
| 04 | Arsitektur Modular Raw -> Refined -> Produced & Diagram Alir | Fathan Faqrurozi | 01:05 - 01:30 | 25 dtk |
| 05 | Perbandingan Kualitas Sebelum dan Sesudah Wrangling & Schema Drift | Fathan Faqrurozi | 01:30 - 01:55 | 25 dtk |
| 06 | Taksonomi MCAR/MAR/MNAR & Resolusi Entitas (38->34 Prov, 522->514 Kab/Kota) | Najwan Farhan Kusuma | 01:55 - 02:20 | 25 dtk |
| 07 | Deteksi Outlier Lapis 1: Ambang Fisik Domain dibandingkan Jebakan IQR Naif | Fathan Faqrurozi | 02:20 - 02:45 | 25 dtk |
| 08 | Deteksi Outlier Lapis 2: Konsensus Isolation Forest + LOF (139 Sel) | Fathan Faqrurozi | 02:45 - 03:10 | 25 dtk |
| 09 | Transformasi log1p + RobustScaler & Kontrak Anti-Kebocoran Fitur | Fathan Faqrurozi | 03:10 - 03:25 | 15 dtk |
| 10 | Korelasi Peringkat, Uji Kolmogorov-Smirnov, & Simpson's Paradox Jakarta | Najwan Farhan Kusuma | 03:25 - 03:50 | 25 dtk |
| 11 | Disparitas 514 Kab/Kota & Zoom Grid H3 Res-6 pada Lima Kawasan | Najwan Farhan Kusuma | 03:50 - 04:10 | 20 dtk |
| 12 | Jalur 1 Clustering: Benchmarking 4 Paradigma (K-Means k=4 Terpilih) | Najwan Farhan Kusuma | 04:10 - 04:35 | 25 dtk |
| 13 | Empat Tipologi Operasional & Konvergensi HDBSCAN / Fuzzy C-Means | Najwan Farhan Kusuma | 04:35 - 05:00 | 25 dtk |
| 14 | Jalur 2 Klasifikasi Anti-Kebocoran & Kalibrasi Probabilitas Platt | Fathan Faqrurozi | 05:00 - 05:25 | 25 dtk |
| 15 | Interval Kepercayaan Klaster Provinsi, Ablasi 5 Grup, & Galat Irisan | Fathan Faqrurozi | 05:25 - 05:45 | 20 dtk |
| 16 | Interpretabilitas TreeSHAP: Penggerak Global & Kontras Lokal | Fathan Faqrurozi | 05:45 - 06:05 | 20 dtk |
| 17 | Spatial Nowcasting 26.768 Sel MNAR, Validasi Sparse <5, & Simulasi What-If | Fathan Faqrurozi | 06:05 - 06:35 | 30 dtk |
| 18 | Cross-Check Kualitatif Clustering dan Klasifikasi & Peta Zoom 5 Wilayah | Najwan Farhan Kusuma | 06:35 - 06:55 | 20 dtk |
| 19 | Clean Data Product & Atlas Interaktif 47.888 Sel Tanpa Watermark | Najwan Farhan Kusuma | 06:55 - 07:15 | 20 dtk |
| 20 | Lima Limitasi Metodologi & Transparansi Data | Fathan Faqrurozi | 07:15 - 07:30 | 15 dtk |
| 21 | Empat Rekomendasi Operasional Terukur & Kesiapan Tanya Jawab | Najwan & Fathan | 07:30 - 08:00 | 30 dtk |

- **Total Durasi Fathan Faqrurozi:** `260` detik (~`4:20` menit)
- **Total Durasi Najwan Farhan Kusuma:** `220` detik (~`3:40` menit)
- **Kontrol Praktis di HTML:** Tekan tombol **`S`** pada [Presentasi_Kelompok2_DataWrangling.html](file:///c:/Zero's%20Project/Data%20Wrangling_UAS_Internet/Presentasi_Kelompok2_DataWrangling.html) untuk membuka laci skrip lisan dan klik penghitung waktu **`08:00`** di bagian bawah untuk memulai hitungan mundur.

---

## 2. Naskah Lisan Lengkap per Slide (Siap Baca)

### Slide 01: Analisis Kesenjangan Infrastruktur Seluler & Risiko Blankspot Indonesia
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `00:00 - 00:20` (`20` detik)
- **Isyarat Visual & Interaksi:** Tunjukkan judul utama dan sorot empat angka KPI inti pada kartu hitam.

> Selamat pagi Bapak dan Ibu dosen pengampu serta rekan-rekan sekalian. Kami dari Kelompok 2 Kelas 2025B, Fathan Faqrurozi dan Najwan Farhan Kusuma, mempresentasikan proyek akhir Data Wrangling yang memetakan kesenjangan infrastruktur seluler dan kepadatan populasi terhadap risiko zona blankspot di Indonesia. Dari 2.929.414 baris data terbuka lintas lima format, pipeline kami mengintegrasikan 47.888 sel grid Uber H3 Resolusi 6, membangun model klasifikasi anti-kebocoran ber-PR-AUC 0,6091, dan memproyeksikan 4,96 juta jiwa berisiko pada zona belum terukur.
> *Transisi:* Penjelasan urgensi dan sumber data akan dilanjutkan oleh Najwan.

### Slide 02: Urgensi Masalah: Mengurai Blankspot Populasi dan Kongesti Kota
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `00:20 - 00:45` (`25` detik)
- **Isyarat Visual & Interaksi:** Arahkan perhatian ke perbandingan ekstrem Kota Denpasar dibandingkan Kabupaten Yalimo serta dua pembedaan operasional.

> Statistik agregat tingkat provinsi sering menyamarkan ketimpangan nyata di lapangan. Sebagai contoh kontras pada data terukur kami, Kota Denpasar mencatat rata-rata unduh 83,50 Mbps dengan latensi 23,3 milidetik, sedangkan Kabupaten Yalimo di Papua hanya mencapai 3,35 Mbps dengan latensi 645 milidetik. Oleh karena itu, proyek ini dirancang menjawab empat rumusan masalah, dengan dua pembedaan penting: memisahkan blankspot tak berpenghuni dari permukiman berpenghuni yang butuh menara, serta membedakan blankspot murni akibat ketiadaan BTS dari kemacetan kapasitas di inti kota padat.

### Slide 03: Lima Sumber Data Terbuka Multi-Format (2,93 Juta Baris Mentah)
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `00:45 - 01:05` (`20` detik)
- **Isyarat Visual & Interaksi:** Sorot grafik proporsi volume dan jelaskan peran spesifik tiap sumber pada tabel.

> Untuk menjaga objektivitas, kami memakai 56 berkas data terbuka resmi berukuran 1,255 gigabita yang memuat 2.929.414 baris unik. Sumber tersebut meliputi tujuh kuartal Ookla Speedtest Mobile sebagai ukuran mutu jaringan aktual dan sumber target klasifikasi, 64.798 catatan menara OpenCelliD MCC 510, 15 tabel resmi BPS 2021 hingga 2025 beserta tabel relasi provinsi, batas administratif HDX COD-AB per Juni 2026, serta 874.919 sel populasi Kontur H3 Resolusi 8.
> *Transisi:* Arsitektur pipeline rekayasa data akan dijelaskan kembali oleh Fathan.

### Slide 04: Arsitektur Modular Raw -> Refined -> Produced & Diagram Alir
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `01:05 - 01:30` (`25` detik)
- **Isyarat Visual & Interaksi:** Klik gambar diagram alir jika perlu diperbesar, jelaskan pemisahan tiga lapisan data.

> Seluruh pemrosesan dibangun modular dalam 13 modul Python berarsitektur Raw, Refined, dan Produced dengan basis data SQLite 16 tabel. Data mentah bersifat baca-saja, lalu melalui enam tahap wrangling mulai dari pembacaan bertahap Parquet PyArrow, audit mekanisme data hilang, penyelarasan batas daratan dan entitas administratif, agregasi seragam ke grid heksagon Uber H3 Resolusi 6 seluas rata-rata 37,98 kilometer persegi, hingga pembersihan outlier dua lapis dan validasi kontrak Pandera sebelum masuk ke jalur clustering dan klasifikasi.

### Slide 05: Perbandingan Kualitas Sebelum dan Sesudah Wrangling & Schema Drift
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `01:30 - 01:55` (`25` detik)
- **Isyarat Visual & Interaksi:** Tunjuk grafik dua panel fig00 dan baris skor pada tabel kualitas.

> Grafik dan tabel ini membuktikan dampak terukur dari tahap wrangling pada ketujuh dimensi mutu data. Di Ookla, kami mendeteksi pergeseran skema Arrow pada kuartal 2026 Q2 dan Q3 di mana kolom string dan int32 berubah menjadi large string dan double, lalu menyeragamkannya secara eksplisit. Pemotongan batas daratan Indonesia menyaring 440.744 ubin laut serta negara tetangga dan 657 BTS luar daratan, meningkatkan validitas spasial Ookla dari 72,73 persen menjadi 100 persen serta memastikan nol nilai hilang di seluruh 26 fitur prediktor X.
> *Transisi:* Audit mekanisme data hilang dan resolusi entitas wilayah dijelaskan oleh Najwan.

### Slide 06: Taksonomi MCAR/MAR/MNAR & Resolusi Entitas (38->34 Prov, 522->514 Kab/Kota)
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `01:55 - 02:20` (`25` detik)
- **Isyarat Visual & Interaksi:** Sorot kontras Jawa dibandingkan Maluku dan Papua pada grafik MNAR serta pengecualian ID6302.

> Pada audit kekosongan data, kami menolak mengimputasi sel kosong dengan rata-rata nasional karena 26.768 sel berpenghuni tanpa pengukuran Ookla valid merupakan kasus Missing Not at Random atau MNAR. Terlihat ketimpangan tajam: di Maluku dan Papua porsi MNAR mencapai 79,26 persen, sedangkan di Jawa hanya 12,46 persen. Di sisi administratif, kami menggulung 38 provinsi BPS 2025 kembali ke 34 kerangka COD-AB berbasis kode BPS karena kode Kemendagri Papua bertukar pada file relasi, menyaring 8 poligon danau atau hutan dari 522 menjadi 514 Kabupaten/Kota, menjaga Kabupaten Kota Baru berkode ID6302 tetap sebagai kabupaten, serta memisahkan 26 pasangan daerah kembar.
> *Transisi:* Penanganan outlier dua lapis dan penskalaan dilanjutkan oleh Fathan.

### Slide 07: Deteksi Outlier Lapis 1: Ambang Fisik Domain dibandingkan Jebakan IQR Naif
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `02:20 - 02:45` (`25` detik)
- **Isyarat Visual & Interaksi:** Tunjuk zona arsir amber pada panel kiri dan pagar merah pada panel kanan.

> Pada pembersihan Lapis 1 sebelum integrasi spasial, kami sengaja menghindari pemangkasan IQR linear naif. Karena latensi seluler sangat miring ke kanan, pagar atas IQR linear jatuh di angka 54 milidetik. Jika dipakai langsung, metode tersebut akan membuang keliru 94.380 observasi atau 8,03 persen pengukuran pedesaan dan wilayah 3T yang sebenarnya sah. Dengan ambang fisik domain, kami hanya membuang 84 baris latensi nol milidetik yang mustahil secara fisik sambil menyelamatkan seluruh data kemacetan riil di daerah.

### Slide 08: Deteksi Outlier Lapis 2: Konsensus Isolation Forest + LOF (139 Sel)
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `02:45 - 03:10` (`25` detik)
- **Isyarat Visual & Interaksi:** Tunjuk kuadran konsensus dan jelaskan bahwa 139 sel tidak dihapus tetapi diisolasi untuk audit.

> Setelah data teragregasi ke H3, Lapis 2 memadukan Isolation Forest untuk anomali global dan Local Outlier Factor dengan 20 tetangga terdekat pada enam metrik jaringan utama. Pada tingkat kontaminasi 3 persen, masing-masing metode menandai 634 sel, dan irisan konsensus keduanya mengisolasi tepat 139 sel anomali berkeyakinan tinggi di 82 Kabupaten/Kota. Hasil audit per sel membuktikan 93 kasus valid operasional dan 46 catatan sampel kecil, mencakup pusat CBD super padat, kecepatan tinggi tanpa BTS tercatat, latensi satelit di Papua, serta 9 sel kongesti perkotaan. Seluruh 139 sel ini tetap dipertahankan pada pemodelan namun penandanya dilarang masuk sebagai prediktor.

### Slide 09: Transformasi log1p + RobustScaler & Kontrak Anti-Kebocoran Fitur
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `03:10 - 03:25` (`15` detik)
- **Isyarat Visual & Interaksi:** Sorot penurunan kemencengan pada grafik dan tegaskan pemisahan 26 prediktor dari 19 kolom terlarang.

> Karena anomali ekstrem kota besar dipertahankan, kami memilih transformasi log1p pada 13 fitur paling miring diikuti RobustScaler yang memakai fallback simpangan baku untuk fitur BTS ber-IQR nol, sambil menjaga indikator biner nol-satu dan hanya melakukan fit pada 21.117 sel terukur. Validasi kontrak Pandera menjamin 26 prediktor X memiliki nol nilai kosong dan terpisah ketat dari 19 variabel target serta skor anomali.
> *Transisi:* Temuan eksplorasi statistik dan pembalikan tren metropolitan disampaikan oleh Najwan.

### Slide 10: Korelasi Peringkat, Uji Kolmogorov-Smirnov, & Simpson's Paradox Jakarta
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `03:25 - 03:50` (`25` detik)
- **Isyarat Visual & Interaksi:** Ganti tab ke Uji KS atau Simpson's Paradox bila perlu saat menjelaskan pembalikan korelasi Jakarta.

> Eksplorasi statistik mengonfirmasi tiga pola penting. Pertama, korelasi Spearman menangkap hubungan monotonik kepadatan penduduk terhadap penurunan latensi sebesar minus 0,45 yang teredam pada Pearson. Kedua, uji Kolmogorov-Smirnov dua sampel membuktikan perbedaan distribusi signifikan antara Jawa dengan Luar Jawa serta Urban dengan Rural. Ketiga, kami membuktikan fenomena Simpson's Paradox: secara nasional kepadatan BTS berasosiasi dengan penurunan latensi rho minus 0,310, namun saat dizoom ke 21 sel ber-BTS di DKI Jakarta, korelasinya justru berbalik menjadi positif plus 0,553 akibat kemacetan beban radio di inti kota.

### Slide 11: Disparitas 514 Kab/Kota & Zoom Grid H3 Res-6 pada Lima Kawasan
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `03:50 - 04:10` (`20` detik)
- **Isyarat Visual & Interaksi:** Tunjuk sebaran target provinsi dari Bali hingga Papua Barat dan sebut dimensi riil sel H3.

> Pada level 514 Kabupaten/Kota, laju sel underperforming merentang dari hanya 0,48 persen di Bali dan 1,05 persen di DI Yogyakarta hingga 74,04 persen di Papua dan 75,52 persen di Papua Barat, variasi provinsi inilah yang mendasari pemakaian validasi silang berkelompok berbasis provinsi. Kami juga mengidentifikasi 6 kota berluas wilayah sempit di bawah ukuran heksagon H3 Res-6 yang berradius sudut 3,82 kilometer agar tidak tertukar dengan wilayah tanpa layanan.

### Slide 12: Jalur 1 Clustering: Benchmarking 4 Paradigma (K-Means k=4 Terpilih)
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `04:10 - 04:35` (`25` detik)
- **Isyarat Visual & Interaksi:** Sorot perbandingan metrik K-Means dibandingkan GMM serta kurva pemilihan k=4 di slide gelap.

> Masuk ke pemodelan Jalur 1, kami mengadu K-Means, HDBSCAN, Gaussian Mixture Models, dan Fuzzy C-Means menggunakan 8 fitur infrastruktur, performa, dan populasi terstandarisasi seimbang. Seleksi model dinamis pada kedua granularitas memilih K-Means dengan empat klaster karena unggul di ketiga metrik validitas internal: meraih Silhouette penuh 0,2995, DBI 1,0333, dan CHI 9.990,05 pada 21.117 sel H3, serta Silhouette 0,3765 dan DBI 0,9417 pada 508 Kabupaten/Kota terukur tanpa membentuk klaster degeneratif.

### Slide 13: Empat Tipologi Operasional & Konvergensi HDBSCAN / Fuzzy C-Means
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `04:35 - 05:00` (`25` detik)
- **Isyarat Visual & Interaksi:** Bacakan komposisi 4 klaster pada tabel serta jelaskan temuan unmapped-BTS dan konvergensi HDBSCAN.

> K-Means memisahkan empat tipologi bermakna: High-Speed Metro sebesar 5,03 persen sel dengan unduh 51,05 Mbps; Adequate Access semi-urban sebesar 54,18 persen yang tetap berkecepatan baik 49,01 Mbps meski hanya 0,24 persen selnya tercatat memiliki BTS di OpenCelliD akibat pelaporan sukarela yang belum merata; High-Latency Rural atau Transisional 33,22 persen dengan laju bermasalah 38,43 persen; serta Populated Blankspot atau Defisit Kritis sebanyak 1.599 sel yang unduhnya anjlok ke 3,66 Mbps dengan 99,87 persen berstatus underperforming. Menariknya, noise ekstrem HDBSCAN mengonfirmasi anomali Lapis 2 dengan presisi 88,46 persen, dan Fuzzy C-Means menandai 68,31 persen Kabupaten/Kota bersifat transisional.
> *Transisi:* Pemodelan klasifikasi anti-kebocoran, kalibrasi, dan interpretasi SHAP akan dibahas oleh Fathan.

### Slide 14: Jalur 2 Klasifikasi Anti-Kebocoran & Kalibrasi Probabilitas Platt
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `05:00 - 05:25` (`25` detik)
- **Isyarat Visual & Interaksi:** Sorot baris Random Forest pada tabel perbandingan 5 model dan penurunan ECE-10 sebesar 91,6 persen.

> Pada Jalur 2, target biner underperforming didefinisikan murni dari batas kecepatan unduh di bawah 20 Mbps atau latensi di atas 100 milidetik, dan dilatih dengan StratifiedGroupKFold 5 lipatan berbasis provinsi agar sel bertetangga tidak bocor. Dari lima model, Random Forest terkalibrasi Platt dipilih sebagai model utama berbasis pohon dengan PR-AUC 0,6091, ROC-AUC 0,8572, F1 positif tertinggi 0,5919, dan stabil saat diuji ulang di GroupKFold biasa sebesar 0,6024. Kalibrasi Platt sukses memangkas kesalahan kalibrasi ECE-10 sebesar 91,6 persen dari 0,1163 turun ke 0,0097 sehingga probabilitas keluarannya bisa ditimbang langsung sebagai ekspektasi populasi.

### Slide 15: Interval Kepercayaan Klaster Provinsi, Ablasi 5 Grup, & Galat Irisan
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `05:25 - 05:45` (`20` detik)
- **Isyarat Visual & Interaksi:** Pindah antar tab fig_m03b dan fig_m04 untuk menunjukkan ketidakpastian G=34 dan irisan Urban dibandingkan Timur.

> Agar pelaporan ketidakpastian jujur terhadap ketergantungan spasial, kami menghitung bootstrap tingkat klaster 34 provinsi yang menghasilkan rentang 95 persen CI PR-AUC sebesar 0,4787 hingga 0,7121, 7,3 kali lebih lebar dibanding bootstrap tingkat sel biasa. Studi ablasi lima kelompok membuktikan bahwa fitur lokal infrastruktur dan populasi menyumbang sinyal dominan sebesar 0,5691 dibandingkan fitur makro BPS saja. Sementara itu, analisis galat memperlihatkan daya tangkap tinggi di Maluku dan Papua dengan recall 90,81 persen, tetapi recall lebih rendah di Urban karena gangguan kota bersifat kongesti lalu lintas sesaat.

### Slide 16: Interpretabilitas TreeSHAP: Penggerak Global & Kontras Lokal
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `05:45 - 06:05` (`20` detik)
- **Isyarat Visual & Interaksi:** Sorot tiga fitur teratas pada SHAP summary dan kontras Sarmi dibandingkan Jakarta Timur pada tab kedua.

> Pembedahan TreeSHAP pada 26 prediktor bersih menunjukkan tiga penggerak asosiasional utama model: kepadatan penduduk dengan nilai SHAP rata-rata 0,1166, total populasi 0,0982, serta jarak ke menara BTS terdekat 0,0393, diikuti bujur timur dan persentase desa tanpa sinyal BPS. Pada tingkat lokal, sebuah sel di Kabupaten Sarmi Papua tanpa BTS dengan 509 penduduk terdorong ke probabilitas risiko 0,8416, sangat kontras terhadap sel Jakarta Timur berpenduduk 514 ribu jiwa dan 299 BTS yang ditekan mendekati nol di 0,0032.

### Slide 17: Spatial Nowcasting 26.768 Sel MNAR, Validasi Sparse <5, & Simulasi What-If
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `06:05 - 06:35` (`30` detik)
- **Isyarat Visual & Interaksi:** Tekankan angka 4,96 juta jiwa terkalibrasi, validasi 5.045 sel sparse, dan kehati-hatian non-kausal pada what-if.

> Ketika model terkalibrasi diterapkan untuk spatial nowcasting pada 26.768 sel MNAR yang dihuni 9,23 juta jiwa, estimator utama ekspektasi terkalibrasi memproyeksikan 4,96 juta jiwa berisiko atau 53,77 persen dengan selang kepercayaan 2,55 hingga 9,11 juta jiwa, terkonsentrasi paling parah di Maluku dan Papua sebesar 80,35 persen. Kami memvalidasi proyeksi ini secara terbuka pada 5.045 sel bersampel tipis di bawah lima pengujian yang sengaja disisihkan dari pelatihan: hasilnya 73,06 persen memang benar underperforming dengan PR-AUC 0,8703. Terakhir, uji sensitivitas asosiasional what-if non-kausal pada 1.515 sel MNAR padat menunjukkan penurunan probabilitas risiko paling curam pada penambahan satu hingga tiga BTS awal sebelum mendatar di lima BTS.
> *Transisi:* Keselarasan kedua jalur, luaran produk data, serta kesimpulan akhir ditutup oleh Najwan.

### Slide 18: Cross-Check Kualitatif Clustering dan Klasifikasi & Peta Zoom 5 Wilayah
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `06:35 - 06:55` (`20` detik)
- **Isyarat Visual & Interaksi:** Tunjukkan gradien risiko monotonik antar klaster lalu beralih ke peta tipologi dan peta risiko 5 wilayah.

> Saat keluaran clustering tanpa label disilangkan dengan probabilitas klasifikasi anti-kebocoran, keduanya menunjukkan gradien yang sangat konsisten. Risiko rata-rata bergerak monotonik dari 0,0188 di High-Speed Metro menjadi 0,5842 dan 89,81 persen diprediksi berisiko pada klaster Populated Blankspot di level H3, maupun hingga 0,7494 di level Kabupaten/Kota. Peta zoom lima kawasan pun menggambarkan jelas batas koridor metro di Jawa dan Bali berbanding zona defisit kritis di pedalaman Kalimantan Timur dan Papua.

### Slide 19: Clean Data Product & Atlas Interaktif 47.888 Sel Tanpa Watermark
- **Penyaji:** Najwan Farhan Kusuma | **Waktu:** `06:55 - 07:15` (`20` detik)
- **Isyarat Visual & Interaksi:** Sorot 4 kartu artefak final dan tunjukkan tombol buka Atlas Interaktif 47.888 sel yang bebas watermark.

> Seluruh alur kerja menghasilkan produk data siap pakai yang terverifikasi utuh: satu basis data SQLite 461,20 megabita berisi 16 tabel dan 31 indeks dengan integrity check oke, satu notebook end-to-end ber-118 sel, serta 27 pengujian otomatis pytest yang seluruhnya lulus. Sebagai alat bantu eksplorasi interaktif, kami juga membangun Atlas HTML mandiri tanpa watermark berukuran 3,09 megabita yang memuat seluruh 47.888 sel H3 Indonesia lengkap dengan vektor peta luring, skala kilometer dinamis, serta diagnostik 139 anomali.
> *Transisi:* Sebelum kesimpulan akhir, Fathan akan meringkas limitasi ilmiah proyek ini.

### Slide 20: Lima Limitasi Metodologi & Transparansi Data
- **Penyaji:** Fathan Faqrurozi | **Waktu:** `07:15 - 07:30` (`15` detik)
- **Isyarat Visual & Interaksi:** Baca cepat lima poin limitasi sebagai bukti kedewasaan ilmiah analisis.

> Untuk menjaga kehati-hatian interpretasi, terdapat lima limitasi utama yang kami catat terbuka: pertama, sifat crowdsourced OpenCelliD menyebabkan 94,83 persen sel terukur bernilai nol BTS tercatat; kedua, sel H3 Res-6 seluas 37,98 kilometer persegi tidak menangkap sentroid enam kota otonom sempit di bawah 42 kilometer persegi; ketiga, indikator makro BPS masih beragregasi provinsi; keempat, SHAP dan simulasi what-if bersifat korelasional non-kausal; serta kelima, adanya pergeseran prior pada zona pedalaman MNAR yang mendorong pemakaian estimator terkalibrasi konservatif.

### Slide 21: Empat Rekomendasi Operasional Terukur & Kesiapan Tanya Jawab
- **Penyaji:** Najwan & Fathan | **Waktu:** `07:30 - 08:00` (`30` detik)
- **Isyarat Visual & Interaksi:** Najwan membacakan rekomendasi 1 dan 2, lalu Fathan menutup dengan poin 3, 4, dan mempersilakan sesi tanya jawab.

> [Najwan] Sebagai penutup, ada empat rekomendasi utama: pertama, memprioritaskan pembangunan satu hingga tiga BTS awal pada 1.515 sel MNAR berpopulasi padat terutama di Maluku, Papua, dan Kalimantan untuk menjangkau ekspektasi 4,96 juta jiwa berisiko; kedua, memisahkan kebijakan kapasitas kota seperti upgrade spektrum dan fiber backhaul di inti kota yang mengalami kongesti. [Fathan] Ketiga, memodernisasi backhaul pada 7.015 sel zona transisional; dan keempat, memanfaatkan daftar 139 anomali konsensus Lapis 2 sebagai daftar pantau audit lapangan. Sekian pemaparan dari Kelompok 2, terima kasih dan kami siap menerima pertanyaan pada sesi diskusi.
> *Transisi:* Selesai tepat 08:00.

---

## 3. Bank Tanya Jawab & Uji Pemahaman Individu (10 Menit)

Daftar jawaban ringkas dan terverifikasi berikut disiapkan agar baik Fathan maupun Najwan sama-sama menguasai alur *end-to-end*, teori perkuliahan, dan detail implementasi kode di [Kelompok2_Pipeline_EndToEnd_DataWrangling.ipynb](file:///c:/Zero's%20Project/Data%20Wrangling_UAS_Internet/notebooks/Kelompok2_Pipeline_EndToEnd_DataWrangling.ipynb) serta modul `src/`.

### Q1. Mengapa tidak memakai IQR linear biasa untuk membersihkan outlier latensi Ookla di Lapis 1?
Karena distribusi `avg_lat_ms` sangat miring kanan (`skewness > 4`). Pada `1.175.498` baris Ookla daratan, pagar atas IQR linear (`Q3 + 1,5 * IQR`) jatuh tepat di **`54,0 ms`**, yang apabila dibuang akan menghapus **`94.380` baris valid (`8,03%`)** dari wilayah pedesaan dan 3T. Lapis 1 hanya membuang **`84` baris (`0,007%`)** yang mustahil secara fisik (`avg_lat_ms <= 0` atau `> 10.000 ms`).

### Q2. Mengapa 139 sel anomali Lapis 2 tidak dihapus dari dataset pemodelan?
Anomali konsensus Lapis 2 (irisan `AND` antara *Isolation Forest* dan *LOF k=20* pada kontaminasi 3%) sebagian besar merepresentasikan kondisi lapangan nyata (`93` dari `139` sel terkonfirmasi valid operasional pada audit per sel, termasuk `15` pusat CBD ekstrem dan `9` sel kongesti ber-BTS). Menghapusnya akan membutakan model terhadap dinamika kota padat maupun wilayah terpencil, sehingga sel dipertahankan tetapi bendera/skor `iforest_score` dan `lof_score` dilarang masuk sebagai fitur prediktor `X` untuk mencegah kebocoran target.

### Q3. Mengapa 26.768 sel tanpa pengukuran Ookla disebut MNAR dan tidak diimputasi dengan rata-rata?
Menurut kerangka mekanisme data hilang Rubin, ketiadaan pengukuran Ookla (`total_tests < 5` atau kosong pada sel berpenghuni) bukan terjadi acak (**MCAR**), melainkan berkaitan langsung dengan rendahnya cakupan sinyal, minimnya BTS, dan sedikitnya pengguna aktif di pedalaman (**MNAR**). Mengisi skor kecepatan atau latensi MNAR memakai rata-rata nasional akan menghapus ketimpangan 3T yang menjadi inti penelitian. Pembuktiannya tervalidasi terbuka pada `5.045` sel *sparse `< 5` uji*: tingkat *underperforming* aktualnya **`73,06%`**, jauh di atas rata-rata nasional (`20,95%`).

### Q4. Bagaimana penanganan *schema drift* pada file Parquet Ookla?
Pada kuartal `2025_Q1` sampai `2026_Q1`, skema Arrow hulu memakai `string` dan `int32`, lalu bergeser pada `2026_Q2` dan `2026_Q3` menjadi `large_string` dan `double`. Modul `src/ingestion.py` membaca tiap kuartal secara bertahap dengan `pandas.read_parquet(..., engine='pyarrow')` dan melakukan penyeragaman tipe (`astype` ke `str` dan `float64`) sebelum pemotongan poligon daratan Indonesia (`idn_admin0`).

### Q5. Apa kendala resolusi entitas BPS 38 ke 34 provinsi dan 522 ke 514 Kabupaten/Kota?
Tabel BPS 2025 memuat 38 provinsi (termasuk 4 DOB Papua), sedangkan batas wilayah HDX COD-AB masih 34 provinsi. Pada berkas relasi SIG BPS ditemukan pertukaran kode PUM antara Papua dan Papua Barat, sehingga *rollup* di `src/bps_parser.py` wajib dikunci pada `kode_bps` (`91, 92 -> ID91`; `94, 95, 96, 97 -> ID94`) dan khusus `bps_desa_bts_2021` hanya mengambil provinsi induk agar tidak terhitung ganda. Pada Admin2, 8 poligon non-administratif (Danau Toba, 4 Danau, Waduk Cirata, Waduk Kedungombo, Hutan Jateng) dibuang, dan **`ID6302` (Kota Baru)** dikecualikan secara eksplisit sebagai Kabupaten (`is_kota = 0`) disertai pemisahan 26 pasangan Kabupaten/Kota bernama kembar melalui `adm2_pcode`.

### Q6. Mengapa memakai `RobustScaler` dengan *fallback* simpangan baku dan mempertahankan biner `{0, 1}`?
Karena outlier ekstrem dipertahankan, *Min-Max Scaling* akan memampatkan variasi wilayah tertinggal ke rentang sempit. `RobustScaler` memusatkan data di median dan membagi dengan IQR. Khusus 8 fitur infrastruktur BTS yang >94% nilainya nol sehingga ber-IQR nol, `src/outlier_scaling.py` otomatis memakai simpangan baku non-nol agar tidak terjadi pembagian nol, sedangkan fitur biner (`has_bts`, `is_jawa`, `is_kota`) dipertahankan apa adanya dalam `{0, 1}` dan hanya di-*fit* pada 21.117 sel terukur.

### Q7. Mengapa memakai grid Uber H3 Resolusi 6, bukan batas kecamatan, dan apa makna 6 kota enklave?
Grid heksagonal Uber H3 Resolusi 6 menyeragamkan unit analisis spasial seluas median **37,98 km2** (radius sudut `3,82 km`, apotema `3,31 km`) sehingga meredam *Modifiable Areal Unit Problem (MAUP)* akibat luas wilayah administratif yang sangat timpang. Namun 6 kota otonom sempit (`10,86` hingga `41,15 km2`, seperti Sibolga dan Magelang) tidak memuat satu pun sentroid H3 Res-6, sehingga dicatat jujur sebagai *Unmapped Small Kota* alih-alih diberi nilai nol.

### Q8. Bagaimana bukti *Simpson's Paradox* dan bagaimana menjelaskannya secara fisik?
Secara agregat nasional (`has_bts == 1`, `N = 1.092`), kepadatan BTS berkorelasi positif dengan unduh (`rho = +0,262`) dan menurunkan latensi (`rho = -0,310`). Namun pada 21 sel ber-BTS di DKI Jakarta, korelasi kepadatan BTS terhadap latensi berbalik tanda menjadi **`rho = +0,553`** (`r = +0,624`) dan terhadap unduh menjadi **`r = -0,153`**. Di pusat kota yang sudah padat, pertambahan titik BTS tanpa ekspansi spektrum atau *backhaul* mencerminkan daerah beban trafik sangat padat yang memicu kemacetan radio lokal.

### Q9. Mengapa di Proposal awal ada istilah *Congested Urban* di klaster, lalu berubah di Hasil?
Saat klasterisasi dijalankan dengan 8 fitur seimbang, `K-Means k=4` menemukan kelompok mayoritas (`54,18%`, `11.441` sel) berkecepatan baik (`49,01 Mbps`, `underperforming` hanya `1,01%`) tetapi hanya `0,24%` tercatat memiliki BTS di OpenCelliD. Menamainya *Congested Urban* tentu tidak jujur secara statistik, sehingga kami menamai ulang secara objektif sebagai ***Adequate Access (Unmapped-BTS / Semi-Urban)*** sementara fenomena kongesti perkotaan dibuktikan secara spesifik pada DKI Jakarta melalui *Simpson's Paradox*, irisan *Urban* (`pos_rate = 2,10%`), dan 9 sel anomali Lapis 2.

### Q10. Mengapa memilih `Random Forest` jika `Logistic Regression` memiliki PR-AUC 0,6177?
Dalam aturan seleksi kandidat berbasis pohon non-linear, `rf_balanced` meraih **`PR-AUC = 0,6091`**, **`ROC-AUC = 0,8572`**, dan **`F1 Positif = 0,5919`** (tertinggi), sekaligus paling stabil ketika diuji di skema `GroupKFold` non-stratifikasi (`0,6024` dibandingkan `0,5624` pada Logistic Regression) serta berkalibrasi terbaik (`ECE-10 = 0,0097`). Kami tetap melaporkan kesetaraan statistik keduanya di bawah *Province-Cluster Bootstrap 95% CI* (`[0,4787; 0,7121]` dengan `[0,4925; 0,7166]`).

### Q11. Bagaimana memastikan klasifikasi benar-benar bebas kebocoran (*no circular logic & no data leakage*)?
Pertama, label klastering sama sekali tidak dipakai sebagai target `y`; target `y` dibentuk 100% dari Ookla (`avg_d_mbps < 20` atau `avg_lat_ms > 100`). Kedua, `PREDICTOR_X_COLUMNS` (`26` kolom) diverifikasi saling lepas mutlak (`overlap = 0`) dari `LEAKAGE_FORBIDDEN_IN_X` (`19` kolom berisi seluruh metrik Ookla, bendera & skor anomali Lapis 2, serta `pop_per_bts` yang dibuang). Ketiga, pemecahan data memakai `StratifiedGroupKFold(5)` berbasis `adm1_pcode` sehingga sel H3 satu provinsi tidak pernah terpecah di latih dan uji.

### Q12. Mengapa memakai *Province-Cluster Bootstrap* (`G=34`) selain bootstrap biasa?
Sel H3 di dalam satu provinsi memiliki autokorelasi spasial dan berbagi fitur BPS tingkat provinsi, sehingga menganggap `21.117` sel independen i.i.d. menghasilkan interval kepercayaan semu yang terlalu sempit (`[0,5927; 0,6245]`). Resampling pada tingkat klaster provinsi (`G = 34`) memberikan rentang ketidakpastian yang realistis **`[0,4787; 0,7121]`**.

### Q13. Mengapa laporan menyebut estimasi MNAR `4,96` juta jiwa daripada angka hard cutoff `6,92` juta jiwa?
Setelah probabilitas Random Forest dikalibrasi dengan *Platt scaling* (`ECE-10 = 0,0097`), penjumlahan terkalibrasi $\sum (\text{population} \times \hat{p}_{\text{cal}})$ menghasilkan nilai harapan tak bias sebesar **`4,96` juta jiwa** (`95% CI [2,55; 9,11]` juta), sedangkan pemotongan keras di ambang batas `0,29` menghitung 100% penduduk pada sel probabilitas `0,30` sebagai berisiko penuh (`6,92` juta jiwa batas atas).

### Q14. Apakah hasil SHAP dan simulasi *what-if* (+1/+3/+5 BTS) membuktikan hubungan sebab-akibat?
**Tidak.** Kami menegaskan secara eksplisit pada notebook, laporan, dan slide bahwa nilai *TreeSHAP* dan simulasi *what-if* hanya mengukur **sensitivitas kontrafaktual asosiasional** atas pola data observasional. Estimasi kausal pembangunan menara memerlukan data kuasi-eksperimental panel sebelum dan sesudah pembangunan BTS beserta data spektrum serta topografi elevasi.

### Q15. Bagaimana memastikan visualisasi peta HTML bebas *watermark* dan akurat secara spasial?
Layanan tile publik OpenStreetMap mengembalikan `403 Access Blocked` saat dibuka dari berkas lokal, sedangkan CartoDB menyuntikkan *watermark* `API KEY REQUIRED`. Sebagai solusi, peta interaktif utama ([atlas_interaktif_h3_indonesia.html](file:///c:/Zero's%20Project/Data%20Wrangling_UAS_Internet/data/03_produced/maps/atlas_interaktif_h3_indonesia.html)) dirender dengan HTML5 Canvas menggunakan peta dasar vektor COD-AB 100% luring dan pilihan tile Esri tanpa *watermark*, memuat seluruh **`47.888` sel H3** disertai bilah skala metrik langsung dan kotak dimensi riil H3 Res-6 (`R sudut = 3,82 km`). Seluruh pipeline ini pun telah teruji otomatis dengan **`27/27` pengujian `pytest` lulus**.
