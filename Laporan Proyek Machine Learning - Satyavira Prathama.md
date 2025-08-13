# Laporan Proyek Machine Learning - Satyavira Prathama

## Project Overview

Sistem rekomendasi telah menjadi elemen penting dalam industri hiburan digital, termasuk platform streaming film dan layanan penyedia konten. Dengan meningkatnya jumlah pilihan film yang tersedia secara daring, pengguna seringkali mengalami kesulitan dalam memilih tontonan yang sesuai dengan preferensi mereka. Ketidakmampuan sistem dalam menyarankan film yang relevan dapat mengurangi keterlibatan pengguna, menurunkan kepuasan, dan pada akhirnya memengaruhi loyalitas pengguna terhadap platform tersebut.

Dalam praktiknya, banyak sistem rekomendasi tradisional yang masih mengandalkan daftar populer atau penilaian manual, yang seringkali tidak personal dan kurang efektif. Padahal, setiap pengguna memiliki selera yang unik dan dinamis berdasarkan riwayat tontonan, genre favorit, hingga pola perilaku menonton.

Seiring dengan berkembangnya teknologi dan ketersediaan data pengguna, pendekatan berbasis machine learning menawarkan solusi yang jauh lebih canggih dan personal. Dua metode yang menonjol dalam membangun sistem rekomendasi adalah Content-Based Filtering, yang merekomendasikan film berdasarkan kemiripan konten (misalnya genre), dan Collaborative Filtering, yang mempelajari preferensi pengguna berdasarkan pola interaksi antar pengguna dan item (film).

Dengan memanfaatkan kedua pendekatan ini, platform dapat memberikan rekomendasi yang lebih akurat, relevan, dan memuaskan — tidak hanya meningkatkan keterlibatan pengguna, tetapi juga memperkuat retensi dan pengalaman personalisasi secara keseluruhan.

Dari studi yang didapatkan, terdapat dua pendekatan algoritmik utama yang terbukti efektif dalam membangun sistem rekomendasi, yaitu metode berbasis konten (seperti cosine similarity) dan metode berbasis kolaboratif (seperti Deep Neural Network), yang telah berhasil meningkatkan akurasi rekomendasi dan kepuasan pengguna di berbagai platform digital (Chiny, 2022; Gospel, 2024). Dengan memanfaatkan kedua pendekatan ini, platform dapat memberikan rekomendasi yang lebih akurat, relevan, dan memuaskan — tidak hanya meningkatkan keterlibatan pengguna, tetapi juga memperkuat retensi dan pengalaman personalisasi secara keseluruhan.

Dalam proyek ini, akan digunakan dataset “Movie Lens Small Latest Dataset” dari Kaggle, yang mencakup 4 file. Tujuan dari proyek ini adalah mengembangkan model sistem rekomendasi yang tidak hanya akurat, tetapi juga dapat dijadikan alat bantu bagi aplikasi streaming dalam merancang strategi retensi pelanggan secara lebih tepat dan efisien.

Chiny, Mohamed & Chihab, Marouane & Bencharef, Omar & Younes, Chihab. (2022). Netflix Recommendation System based on TF-IDF and Cosine Similarity Algorithms. 15-20. 10.5220/0010727500003101.

L. Zhang, T. Luo, F. Zhang and Y. Wu, "A Recommendation Model Based on Deep Neural Network," in IEEE Access, vol. 6, pp. 9454-9463, 2018, doi: 10.1109/ACCESS.2018.2789866.

## Business Understanding

### Problem Statements

- Berdasarkan data mengenai pengguna, bagaimana membuat sistem rekomendasi yang dipersonalisasi dengan teknik Content-Based Filtering?
- Dengan data rating yang Anda miliki, bagaimana perusahaan dapat merekomendasikan film lain yang mungkin disukai dan belum pernah ditonton oleh pengguna?

### Goals

- Mengembangkan sistem rekomendasi film yang dipersonalisasi menggunakan pendekatan metode berbasis konten dan metode berbasis kolaboratif untuk meningkatkan pengalaman menonton pengguna.
- Mengevaluasi efektivitas sistem rekomendasi menggunakan metrik evaluasi untuk memastikan sistem mampu memberikan saran film yang sesuai dengan minat pengguna.

### Solution statements

- Membangun sistem rekomendasi Content-Based Filtering dengan memanfaatkan kemiripan antar film berdasarkan genre menggunakan teknik TF-IDF vectorization dan cosine similarity untuk merekomendasikan film yang serupa dengan yang pernah disukai pengguna.
- Mengembangkan sistem rekomendasi Collaborative Filtering berbasis user-item interaction menggunakan pendekatan Deep Neural Network (DNN) untuk menangkap preferensi pengguna dari pola rating.
- Mengevaluasi performa kedua pendekatan dengan metrik seperti precision (untuk mengukur relevansi rekomendasi) dan Root Mean Squared Error (RMSE) (untuk mengukur akurasi prediksi rating), guna mengetahui sistem mampu memberikan saran film yang sesuai dengan minat pengguna.


## Data Understanding
Dataset yang digunakan dalam proyek ini adalah Movie Lens Small Latest Dataset, Dataset ini berisi 4 csv yaitu movies, ratings, links, dan tags. Tetapi file yang akan digunakan hanya movies dan ratings untuk tujuan membuat sistem rekomendasi Content-Based Filtering dan Collaborative Filtering. Dataset diambil dari kaggle. [Movie Lens Small Latest Dataset](https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset).

### Variabel-variabel pada Movie Lens Small Latest Dataset adalah sebagai berikut:
Fitur yang terdapat pada lebih dari 1 file:
* **User Ids** -> Pengguna MovieLens dipilih secara acak untuk dimasukkan. ID mereka telah dianonimkan. ID pengguna konsisten antara `ratings.csv` dan `tags.csv` (yaitu, ID yang sama merujuk pada pengguna yang sama di kedua file tersebut).

* **Movie Ids** -> Hanya film yang memiliki setidaknya satu rating atau tag yang disertakan dalam dataset. ID film ini konsisten dengan yang digunakan di situs web MovieLens (misalnya, ID `1` sesuai dengan URL [https://movielens.org/movies/1](https://movielens.org/movies/1)). ID film konsisten antara `ratings.csv`, `tags.csv`, `movies.csv`, dan `links.csv` (yaitu, ID yang sama merujuk pada film yang sama di keempat file data tersebut).

Pembahasan fitur per file:

` movies.csv `

* File ini memiliki 9742 sampel data. Informasi film terdapat dalam file `movies.csv`. Setiap baris dalam file ini setelah baris header merepresentasikan satu film, dan memiliki format berikut: movieId,title,genres

* Title / Judul film dimasukkan secara manual atau diimpor dari [https://www.themoviedb.org/](https://www.themoviedb.org/), dan mencakup tahun rilis dalam tanda kurung. Kesalahan dan inkonsistensi mungkin terdapat dalam judul-judul ini.

* Genre adalah daftar yang dipisahkan dengan tanda pipe (|), dan dipilih dari daftar berikut:

    * Action
    * Adventure
    * Animation
    * Children's
    * Comedy
    * Crime
    * Documentary
    * Drama
    * Fantasy
    * Film-Noir
    * Horror
    * Musical
    * Mystery
    * Romance
    * Sci-Fi
    * Thriller
    * War
    * Western
    * (no genres listed)

` ratings.csv `

* File ini memiliki 100836 sampel data. Semua rating terdapat dalam file `ratings.csv`. Setiap baris dalam file ini setelah baris header merepresentasikan satu rating dari satu film oleh satu pengguna, dan memiliki format berikut: userId, movieId, rating, timestamp

* Rating diberikan dalam skala 5 bintang, dengan kenaikan setengah bintang (0.5 bintang - 5.0 bintang).

* Timestamp merepresentasikan jumlah detik sejak tengah malam Waktu Universal Terkoordinasi (UTC) pada tanggal 1 Januari 1970.

` links.csv `

* File ini memiliki 9742 sampel data. Identifier yang dapat digunakan untuk menghubungkan ke sumber data film lainnya terdapat dalam file `links.csv`. Setiap baris dalam file ini setelah baris header merepresentasikan satu film, dan memiliki format berikut: movieId, imdbId, tmdbId

* **movieId** adalah identifier untuk film yang digunakan oleh [https://movielens.org](https://movielens.org). Contoh: film Toy Story memiliki tautan [https://movielens.org/movies/1](https://movielens.org/movies/1).

* **imdbId** adalah identifier untuk film yang digunakan oleh [http://www.imdb.com](http://www.imdb.com). Contoh: film Toy Story memiliki tautan [http://www.imdb.com/title/tt0114709/](http://www.imdb.com/title/tt0114709/).

* **tmdbId** adalah identifier untuk film yang digunakan oleh [https://www.themoviedb.org](https://www.themoviedb.org). Contoh: film Toy Story memiliki tautan [https://www.themoviedb.org/movie/862](https://www.themoviedb.org/movie/862).

` tags.csv `

* File ini memiliki 3863 sampel data. Semua tag terdapat dalam file `tags.csv`. Setiap baris dalam file ini setelah baris header merepresentasikan satu tag yang diterapkan pada satu film oleh satu pengguna, dan memiliki format berikut: userId, movieId, tag, timestamp

* Tag adalah metadata yang dibuat pengguna tentang film. Setiap tag biasanya berupa satu kata atau frasa pendek. Makna, nilai, dan tujuan dari tag tertentu ditentukan oleh masing-masing pengguna.

* Timestamp merepresentasikan jumlah detik sejak tengah malam Waktu Universal Terkoordinasi (UTC) pada tanggal 1 Januari 1970.

### Tahapan Exploratory Data Analysis (EDA)
Untuk memahami data lebih dalam, beberapa langkah eksplorasi dilakukan, di antaranya:

1. Mengecek Informasi & Statistik Deskriptif Dataset: Menggunakan `.info` dan `.describe` untuk mengetahui informasi awal dan statistik deskriptif dari dataset.
```
Movies Dataset:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 9742 entries, 0 to 9741
Data columns (total 3 columns):
 #   Column   Non-Null Count  Dtype 
---  ------   --------------  ----- 
 0   movieId  9742 non-null   int64 
 1   title    9742 non-null   object
 2   genres   9742 non-null   object
dtypes: int64(1), object(2)
memory usage: 228.5+ KB

Ratings Dataset:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 100836 entries, 0 to 100835
Data columns (total 4 columns):
 #   Column     Non-Null Count   Dtype  
---  ------     --------------   -----  
 0   userId     100836 non-null  int64  
 1   movieId    100836 non-null  int64  
 2   rating     100836 non-null  float64
 3   timestamp  100836 non-null  int64  
dtypes: float64(1), int64(3)
memory usage: 3.1 MB

Links Dataset:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 9742 entries, 0 to 9741
Data columns (total 3 columns):
 #   Column   Non-Null Count  Dtype  
---  ------   --------------  -----  
 0   movieId  9742 non-null   int64  
 1   imdbId   9742 non-null   int64  
 2   tmdbId   9734 non-null   float64
dtypes: float64(1), int64(2)
memory usage: 228.5 KB

Tags Dataset:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 3683 entries, 0 to 3682
Data columns (total 4 columns):
 #   Column     Non-Null Count  Dtype 
---  ------     --------------  ----- 
 0   userId     3683 non-null   int64 
 1   movieId    3683 non-null   int64 
 2   tag        3683 non-null   object
 3   timestamp  3683 non-null   int64 
dtypes: int64(3), object(1)
memory usage: 115.2+ KB
```
Pada tahap ini, kita mengecek informasi dasar mengenai dataset. Terdapat empat buah dataset, yaitu **Movies**, **Ratings**, **Links**, dan **Tags**. Berikut rincian masing-masing:

1. Movies Dataset

Dataset ini terdiri dari **9742 entri** dan **3 kolom**. Semua kolom tidak mengandung nilai yang hilang. Tipe data untuk kolom `movieId` adalah integer, sedangkan kolom `title` dan `genres` bertipe object.

Kolom-kolom pada dataset ini terdiri dari:

* `movieId`
* `title`
* `genres`

2. Ratings Dataset

Dataset ini terdiri dari **100836 entri** dan **4 kolom**. Semua kolom tidak mengandung nilai yang hilang. Kolom `userId`, `movieId`, dan `timestamp` memiliki tipe data integer, sedangkan kolom `rating` bertipe float.

Kolom-kolom pada dataset ini terdiri dari:

* `userId`
* `movieId`
* `rating`
* `timestamp`

3. Links Dataset

Dataset ini terdiri dari **9742 entri** dan **3 kolom**. Kolom `tmdbId` memiliki 8 nilai yang hilang. Kolom `movieId` dan `imdbId` memiliki tipe data integer, sementara `tmdbId` bertipe float.

Kolom-kolom pada dataset ini terdiri dari:

* `movieId`
* `imdbId`
* `tmdbId`

4. Tags Dataset

Dataset ini terdiri dari **3683 entri** dan **4 kolom**. Semua kolom tidak mengandung nilai yang hilang. Kolom `userId`, `movieId`, dan `timestamp` bertipe integer, sementara kolom `tag` bertipe object.

Kolom-kolom pada dataset ini terdiri dari:

* `userId`
* `movieId`
* `tag`
* `timestamp`

```
Movies Dataset:
movieId
count	9742.000000
mean	42200.353623
std	52160.494854
min	1.000000
25%	3248.250000
50%	7300.000000
75%	76232.000000
max	193609.000000

Ratings Dataset:
	    userId	movieId	rating	timestamp
count	100836.000000	100836.000000	100836.000000	1.008360e+05
mean	326.127564	19435.295718	3.501557	1.205946e+09
std	182.618491	35530.987199	1.042529	2.162610e+08
min	1.000000	1.000000	0.500000	8.281246e+08
25%	177.000000	1199.000000	3.000000	1.019124e+09
50%	325.000000	2991.000000	3.500000	1.186087e+09
75%	477.000000	8122.000000	4.000000	1.435994e+09
max	610.000000	193609.000000	5.000000	1.537799e+09

Links Dataset:
        movieId	imdbId	tmdbId
count	9742.000000	9.742000e+03	9734.000000
mean	42200.353623	6.771839e+05	55162.123793
std	52160.494854	1.107228e+06	93653.481487
min	1.000000	4.170000e+02	2.000000
25%	3248.250000	9.518075e+04	9665.500000
50%	7300.000000	1.672605e+05	16529.000000
75%	76232.000000	8.055685e+05	44205.750000
max	193609.000000	8.391976e+06	525662.000000

Tags Dataset:
        userId	movieId	timestamp
count	3683.000000	3683.000000	3.683000e+03
mean	431.149335	27252.013576	1.320032e+09
std	158.472553	43490.558803	1.721025e+08
min	2.000000	1.000000	1.137179e+09
25%	424.000000	1262.500000	1.137521e+09
50%	474.000000	4454.000000	1.269833e+09
75%	477.000000	39263.000000	1.498457e+09
max	610.000000	193565.000000	1.537099e+09
```

Tabel statistik deskriptif memberikan gambaran mengenai distribusi fitur numerik dalam dataset. Beberapa informasi menarik yang dapat diperoleh dari masing-masing dataset adalah sebagai berikut:

` Movies Dataset `

| Fitur       | Penjelasan |
| ----------- |------------- |
| **movieId** | ID unik untuk setiap film. Nilainya berkisar dari **1** hingga **193609**, dengan rata-rata sekitar **42.200**. Nilai ID ini digunakan untuk referensi film di berbagai file dan platform, bukan untuk analisis langsung. |

` Ratings Dataset `

| Fitur         | Penjelasan |
| ------------- |--------------- |
| **userId**    | ID pengguna yang memberikan rating, berkisar dari **1** hingga **610**, dengan rata-rata **326**.|
| **movieId**   | ID film yang diberi rating, berkisar dari **1** hingga **193609**, dengan median sekitar **2991**.|
| **rating**    | Skor penilaian dari pengguna, mulai dari **0.5** hingga **5.0**, dengan rata-rata **3.50** dan standar deviasi **1.04**. Distribusi nilai cukup merata, namun cenderung ke arah tengah.|
| **timestamp** | Menunjukkan waktu rating dalam format Unix Timestamp. Nilai berkisar dari sekitar **828 juta** hingga **1.53 miliar**, menunjukkan rentang waktu data yang cukup luas.|

` Links Dataset `

| Fitur       | Penjelasan |
| ----------- | ------- |
| **movieId** | ID film yang sesuai dengan file lainnya, berkisar dari **1** hingga **193609**.                                                              |
| **imdbId**  | ID film versi IMDb, dengan nilai mulai dari **417** hingga **8.39 juta**. Nilai ini digunakan untuk menghubungkan data dengan situs IMDb.    |
| **tmdbId**  | ID film versi TMDb, mulai dari **2** hingga **525662**, dengan rata-rata sekitar **55162**. Terdapat 8 entri yang tidak memiliki nilai TMDb. |

` Tags Dataset `

| Fitur         | Penjelasan |
| ------------- |----------- |
| **userId**    | ID pengguna yang memberikan tag, berkisar antara **2** hingga **610**, dengan median **474**. |
| **movieId**   | ID film yang diberi tag, mulai dari **1** hingga **193565**, dengan rata-rata sekitar **27252**. |
| **timestamp** | Waktu saat tag diberikan dalam Unix Timestamp, dengan rata-rata **1.32 miliar** detik sejak 1 Januari 1970. Ini menunjukkan aktivitas tagging yang terjadi pada rentang waktu cukup panjang. |

2. Cek Missing Values: Mengevaluasi jumlah nilai NaN pada semua kolom yang bisa jadi merupakan data tidak tercatat.

Hasil pengecekan missing values menunjukkan bahwa hampir seluruh kolom pada keempat dataset tidak memiliki nilai yang hilang. Rinciannya adalah sebagai berikut:

* **Movies Dataset**: Tidak terdapat missing values. Semua kolom (`movieId`, `title`, `genres`) memiliki 9742 entri non-null.
* **Ratings Dataset**: Tidak terdapat missing values. Semua kolom (`userId`, `movieId`, `rating`, `timestamp`) memiliki 100836 entri non-null.
* **Links Dataset**: Terdapat **8 missing values** pada kolom `tmdbId`, sementara kolom `movieId` dan `imdbId` tidak memiliki missing values.
* **Tags Dataset**: Tidak terdapat missing values. Semua kolom (`userId`, `movieId`, `tag`, `timestamp`) memiliki 3683 entri non-null.

3. Pengecekan Duplicate Values: Mengevaluasi dataset apakah mengandung data duplikat yang dapat memengaruhi hasil akhir dari model.

Hasil pengecekan duplicate values menunjukkan bahwa seluruh data pada keempat dataset tidak memiliki nilai yang duplicate. Yang berarti kita tidak perlu melakukan penanganan terhadap duplicated values pada tahap data preparation.

4. Visualisasi: Histogram digunakan untuk melihat distribusi dari fitur-fitur numerik. Bar Chart digunakan untuk melihat distribusi dari fitur-fitur kategorikal

![Histogram Fitur](histogram.png)

Visualisasi distribusi data dari empat kolom utama dalam dataset `ratings` (Histogram + KDE).

1. **userId**

* **Insight:** Terlihat bahwa sebagian besar pengguna memberikan jumlah rating yang cukup bervariasi, namun ada satu atau beberapa pengguna yang memberikan rating secara signifikan lebih banyak dibandingkan yang lain (bar paling tinggi di ujung kanan).

2. **movieId**

* **Insight:** Distribusi sangat condong ke kiri, artinya sebagian besar film hanya menerima sedikit rating, sementara hanya segelintir film yang menerima banyak rating. Ini adalah **long tail distribution**, umum dalam sistem rekomendasi.

3. **rating**

* **Insight:** Nilai rating paling populer adalah **3.0 dan 4.0**, dengan puncak lainnya pada 5.0. Ini menunjukkan kecenderungan pengguna memberikan rating sedang hingga tinggi, bisa jadi karena bias positif.

4. **timestamp**

* **Insight:** Terlihat fluktuasi dalam jumlah rating dari waktu ke waktu. Ada periode dengan aktivitas tinggi, bisa dihubungkan dengan pertumbuhan pengguna atau peluncuran film populer.

Kesimpulan:

* Data menunjukkan ketimpangan umum yang biasa dihadapi dalam sistem rekomendasi: banyak pengguna pasif, sedikit film yang populer, dan distribusi rating yang tidak seragam.

![Bar Chart Fitur](bar.png)

Analisis Kolom Kategorikal -> Fitur kategorikal yang bisa dianalisis hanya kolom genre

Gambar diatas adalah **horizontal bar chart** yang menunjukkan seberapa sering masing-masing genre muncul di seluruh koleksi film. Berikut penjelasan lebih detailnya:

1. **Genre paling umum:**

* **Drama** mendominasi dengan jumlah film terbanyak.
* Diikuti oleh **Comedy**, **Thriller**, dan **Action**.

2. **Genre menengah:**

* Genre seperti **Romance**, **Adventure**, dan **Crime** juga cukup umum.

3. **Genre yang jarang muncul:**

* **Film-Noir**, **IMAX**, dan **(no genres listed)** muncul sangat jarang.
* **Western**, **Musical**, dan **War** juga tergolong minoritas.

Kesimpulan

* Pada saat data preparation perlu menghapus movies yang genre merupakan no genres listed dikarenakan maksud dari no genres listed adalah genres tidak ada.


## Data Preparation

Tahap ini bertujuan untuk menyiapkan data sebelum digunakan dalam proses pelatihan model machine learning. Berdasarkan hasil eksplorasi awal (EDA) di tahap Data Understanding, terdapat beberapa hal yang perlu diperhatikan dalam proses ini, seperti fitur genres yang terdapat no genres listed, fitur genres merupakan data kategorikal, fitur userId dan movieId perlu transformasi dikarenakan akan digunakan pada Embedding pada tahap Data Understanding. Oleh karena itu tahap ini akan dilanjutkan dengan proses menghapus nilai no genres listed, ekstraksi fitur genres, encoding userId, encoding movieId, dan splitting data.

### Menghapus Data Film Tanpa Genre
Menghapus data film tanpa genre adalah untuk meningkatkan kualitas data yang digunakan dalam sistem rekomendasi. Dalam proyek ini, terdapat sejumlah entri film dengan label genre "(no genres listed)" yang berarti film tersebut tidak memiliki informasi genre yang tersedia.

Langkah ini perlu dilakukan karena sistem Content-Based Filtering mengandalkan informasi genre sebagai fitur utama untuk menghitung kemiripan antar film. Jika film tidak memiliki genre, maka model tidak dapat membandingkan atau menghitung kesamaan film tersebut dengan yang lain, sehingga bisa menghasilkan rekomendasi yang tidak relevan atau error.

Langkah-langkah yang dilakukan:
1. **Filter data** berdasarkan nilai pada kolom `genres`.

2. Hasilnya disimpan pada `movies_df_clean`, yang hanya memuat film dengan genre terdefinisi dan siap digunakan dalam pemodelan berbasis konten.

### TF-IDF Vectorization → Mengubah Genre Film ke Representasi Numerik
TF-IDF adalah metode untuk mengubah data teks menjadi representasi numerik yang dapat diproses oleh model machine learning. Pada proyek ini, TF-IDF digunakan untuk mengolah fitur genre dari film sehingga dapat digunakan dalam sistem Content-Based Filtering.

Setiap genre pada film diperlakukan sebagai kata (term), dan TF-IDF menghitung bobot dari setiap genre berdasarkan frekuensi kemunculannya di setiap film (TF) dan seberapa umum genre tersebut dalam keseluruhan dataset (IDF). Genre yang umum akan memiliki bobot lebih rendah, sementara genre yang lebih jarang dan unik akan memiliki bobot lebih tinggi.

Langkah-langkah yang dilakukan:

1. **Inisialisasi `TfidfVectorizer()`** dari `sklearn.feature_extraction.text`.
   Ini digunakan untuk mengubah teks genre film menjadi vektor numerik berdasarkan frekuensi dan keunikan kata (term frequency-inverse document frequency).

2. Melakukan proses **`fit`** terhadap data genre di `movies_df_clean['genres']`. Proses ini menghitung IDF (inverse document frequency) dari semua genre yang ada.

3. Melakukan **transformasi (`fit_transform`)** untuk menghasilkan TF-IDF matrix. Matrix ini menunjukkan representasi numerik dari setiap genre per film.

4. Ukuran hasil matrix dapat dicek menggunakan `.shape`, yang memberikan dimensi: `(jumlah_film, jumlah_genre_unik)`.

5. Vektor TF-IDF diubah menjadi bentuk **dense matrix** dengan `todense()` agar dapat divisualisasikan.

6. Hasilnya divisualisasikan dalam bentuk DataFrame, di mana:

* **Baris** = judul film
* **Kolom** = genre unik
* **Nilai** = skor TF-IDF untuk genre tersebut pada film tersebut

### Encoding Data Kategorikal
Encoding Data Kategorikal adalah dimana data kategorikal diubah menjadi bentuk numerik agar dapat dipahami oleh model dikarenakan pada model machine learning yang bisa dimengerti hanya bentuk numerik.

Setelah melakukan TF-IDF, tahap selanjutnya adalah melakukan encoding terhadap fitur kategorikal yang tidak memiliki urutan (non-ordinal). Alasan dilakukan adalah agar data dapat digunakan dalam model embedding (neural network), kita perlu mengubah ID pengguna (`userId`) dan film (`movieId`) ke dalam bentuk numerik **terurut dan konsisten**. Ini penting karena layer embedding pada neural network hanya menerima input berupa indeks integer.

Langkah-langkah yang dilakukan:

1. **Ambil daftar userId unik** dari dataset rating.

   * Hasil: list berisi semua pengguna yang pernah memberikan rating.

2. **Lakukan encoding** terhadap `userId` dengan membuat kamus `user_to_user_encoded`.

   * Setiap `userId` diubah menjadi indeks integer dari 0 sampai jumlah user - 1.

3. **Buat mapping balik** dari integer ke `userId` dengan kamus `user_encoded_to_user`.

   * Ini berguna untuk mengembalikan hasil rekomendasi ke ID asli nantinya.

4. **Lakukan proses yang sama untuk movieId**:

   * Buat list unik dari `movieId`.
   * Encode menjadi indeks integer melalui `movie_to_movie_encoded`.
   * Buat mapping balik melalui `movie_encoded_to_movie`.

5. **Tambahkan kolom baru** pada `ratings_df`, yaitu kolom `user` dan `movie`, yang berisi hasil encoding dari `userId` dan `movieId`.

6. Hitung dan tampilkan informasi statistik:

   * Jumlah user unik (`num_users`)
   * Jumlah movie unik (`num_movie`)
   * Nilai rating minimum dan maksimum

### Splitting Dataset
Dataset dibagi menjadi 80% data latih dan 20% data uji. Data latih digunakan untuk membangun model, sementara data uji digunakan untuk mengevaluasi kinerja model. Pembagian ini memastikan bahwa model dapat diuji dengan data yang tidak pernah dilihat sebelumnya, memberikan gambaran yang lebih akurat tentang kemampuan generalisasi model.

Langkah-langkah:
1. Memisahkan variabel fitur (`X`) dan target (`y`) dari DataFrame untuk persiapan training dan evaluasi model.
2. Dataset dibagi menjadi 80% data latih dan 20% data uji. Data latih digunakan untuk membangun model, sementara data uji digunakan untuk mengevaluasi kinerja model. Pembagian ini memastikan bahwa model dapat diuji dengan data yang tidak pernah dilihat sebelumnya, memberikan gambaran yang lebih akurat tentang kemampuan generalisasi model.
3. Menampilkan jumlah sampel pada data latih dan data uji untuk memastikan pemisahan dataset berjalan sesuai proporsi.

## Modeling
Pada tahap ini, kita akan membangun dua pendekatan sistem rekomendasi untuk menyelesaikan masalah rekomendasi film, yaitu memberikan rekomendasi film yang relevan kepada pengguna berdasarkan data yang tersedia.


### Algoritma yang Digunakan

Dua pendekatan algoritma digunakan dalam proyek ini. Pemilihan algoritma ini dilakukan berdasarkan kesesuaiannya dengan karakteristik data dan popularitasnya dalam studi sistem rekomendasi film:

* **Content-Based Filtering (Cosine Similarity)**: Memberikan rekomendasi berdasarkan kemiripan konten antar film, khususnya melalui analisis genre. Sistem ini tidak membutuhkan data pengguna lain, dan cocok untuk situasi cold-start user (pengguna baru). Kelebihan dan kekurangan dari algoritma:
    * Kelebihan: Mudah diinterpretasikan, tidak membutuhkan data rating dari pengguna lain.
    * Kekurangan: Terbatas hanya pada fitur yang dimiliki item (film), dan tidak bisa menangkap selera unik pengguna yang berbeda dari pola umum.

* **Collaborative Filtering (Neural Network)**: memberikan rekomendasi film yang relevan kepada pengguna berdasarkan data rating yang tersedia. Pendekatan ini memanfaatkan embedding layer untuk merepresentasikan karakteristik pengguna dan film dalam bentuk vektor numerik berdimensi rendah, yang dapat dilatih. Kelebihan dan kekurangan dari algoritma:
    * Kelebihan: Mampu memberikan rekomendasi yang sangat personal dan akurat berdasarkan interaksi historis.
    * Kekurangan: Membutuhkan data rating yang cukup untuk dapat menghasilkan embedding yang representatif. Kurang efektif dalam menangani pengguna baru (cold-start user).

Pemilihan dua pendekatan ini bertujuan untuk mengevaluasi keunggulan masing-masing metode dalam konteks kualitas dan personalisasi rekomendasi.

### Training Model

Setiap sistem akan dibangun dengan pendekatan berbeda:

1. **Content-Based Filtering**:

  * Menggunakan representasi TF-IDF dari genre film.

  * Menghitung cosine similarity antar film berdasarkan vektor genre.

  * Rekomendasi diberikan dengan mencari film yang paling mirip secara konten terhadap film yang diberikan pengguna.


2. **Collaborative Filtering (Neural Network)**:

  Model dibangun menggunakan framework **TensorFlow Keras**, dengan langkah-langkah berikut:

1. **Input** berupa pasangan `userId` dan `movieId` yang telah diproses dari data rating.
2. Model melakukan **embedding** terhadap `userId` dan `movieId` ke dalam vektor berdimensi rendah.
3. Operasi **dot product** dilakukan antara kedua vektor embedding tersebut.
4. **Bias** pengguna dan film ditambahkan untuk memperbaiki prediksi.
5. Hasil akhir dikalkulasi menggunakan **fungsi aktivasi sigmoid**, sehingga output berada dalam rentang \[0,1].

Setelah kita telah membangun model collaborative filtering berbasis neural network yang mempelajari preferensi pengguna terhadap film. Kini, kita akan menggunakan model tersebut untuk menghasilkan rekomendasi film spesifik bagi pengguna tertentu.
    
Di sini, kita membuat fungsi `generate_user_recommendations` dengan parameter sebagai berikut:

* **userId**: ID pengguna yang ingin diberikan rekomendasi (default-nya akan mengambil satu user secara acak).
* **model**: Model collaborative filtering (dilatih sebelumnya).
* **ratings\_df**: Dataframe berisi data interaksi pengguna dan film.
* **movies\_df**: Dataframe berisi informasi film (judul dan genre).
* **user\_to\_user\_encoded**, **movie\_to\_movie\_encoded**, **movie\_encoded\_to\_movie**: Dictionary yang menyimpan mapping antara ID asli dan ID yang sudah di-encode.
* **top\_k**: Jumlah rekomendasi yang ingin diberikan (default 10).
* **top\_user\_rated**: Jumlah film dengan rating tertinggi yang pernah diberikan oleh pengguna, untuk referensi (default 5).

Langkah-langkah yang dilakukan:

1. **Identifikasi Film yang Sudah Ditonton**
   Mengambil daftar film yang sudah diberi rating oleh pengguna berdasarkan `userId`.

2. **Filter Film yang Belum Ditonton**
   Menyaring film dari `movies_df` yang belum ditonton oleh pengguna, lalu mengubah ID-nya ke format encoded untuk keperluan prediksi.

3. **Membentuk Input Model**
   Membentuk pasangan user-film untuk semua film yang belum ditonton oleh pengguna.

4. **Prediksi Rating oleh Model**
   Model memberikan prediksi skor minat pengguna terhadap setiap film yang belum ditonton.

5. **Ambil Top K Rekomendasi**
   Dari hasil prediksi, dipilih `k` film teratas dengan skor tertinggi untuk direkomendasikan ke pengguna.

6. **Menampilkan Film dengan Rating Tertinggi dari Pengguna**
   Untuk referensi, juga ditampilkan 5 film dengan rating tertinggi yang pernah diberi oleh pengguna tersebut.

Fungsi ini mengembalikan dua hal:

* Film dengan rating tertinggi dari pengguna (sebagai referensi minat pengguna)
* Film yang direkomendasikan oleh model (Top K)

### Input Model
Setiap sistem akan meminta input yang berbeda:

* **Content-Based Filtering**:
```python
movie_recommendations('Final Cut, The (2004)')
```

Bisa dilihat bahwa untuk content based filtering memerlukan nama film.

* **Collaborative Filtering (Neural Network)**:
```python
userId = ratings_df.userId.sample(1, random_state=42).iloc[0]
result = generate_user_recommendations(userId)
```

Untuk Collaborative Filtering memerlukan userId.

### Output Model

Setiap sistem akan menghasilkan output yang sama tapi akan menampilkannya dengan pendekatan berbeda:

* **Content-Based Filtering**:

```
    title	genres
0	Time After Time (1979)	Sci-Fi|Thriller
1	Limitless (2011)	Sci-Fi|Thriller
2	The Darkest Minds (2018)	Sci-Fi|Thriller
3	Atomic Submarine, The (1959)	Sci-Fi|Thriller
4	Futureworld (1976)	Sci-Fi|Thriller
```

Contoh output diatas dihasilkan menggunakan contoh input yang sebelumnya sudah ditampilkan. Dimana output menghasilkan 5 rekomendasi film.

* **Collaborative Filtering (Neural Network)**:

```
Showing recommendations for user: 432
==============================
Movies with high ratings from user:
------------------------------
Casablanca (1942) : Drama|Romance
Notebook, The (2004) : Drama|Romance
[REC] (2007) : Drama|Horror|Thriller
Paranormal Activity (2009) : Horror|Thriller
Girl with the Dragon Tattoo, The (2011) : Drama|Thriller
------------------------------
Top 10 movie recommendation:
------------------------------
Postman, The (Postino, Il) (1994) : Comedy|Drama|Romance
Rob Roy (1995) : Action|Drama|Romance|War
French Kiss (1995) : Action|Comedy|Romance
Murder in the First (1995) : Drama|Thriller
Fargo (1996) : Comedy|Crime|Drama|Thriller
Grand Day Out with Wallace and Gromit, A (1989) : Adventure|Animation|Children|Comedy|Sci-Fi
Life Is Beautiful (La Vita è bella) (1997) : Comedy|Drama|Romance|War
Elizabeth (1998) : Drama
Ponyo (Gake no ue no Ponyo) (2008) : Adventure|Animation|Children|Fantasy
Secret Life of Walter Mitty, The (2013) : Adventure|Comedy|Drama
```

Contoh output diatas dihasilkan menggunakan contoh input yang sebelumnya sudah ditampilkan. Dimana output menghasilkan 10 rekomendasi film.

## Evaluation

### Metrik Evaluasi yang Digunakan

Evaluasi dilakukan dengan pendekatan berbeda untuk berbeda algoritma:

* **Content-Based Filtering**:

  * Menggunakan **Precision** -> precision adalah jumlah item rekomendasi yang relevan. Misal, sistem memberi 5 item untuk direkomendasikan pada pengguna. Kemudian, dari 5 item itu, ada 3 yang relevan. Maka presisinya jadi 60%.
![Precision](precision.png)
Penjelasan Komponen:
    * #of recommendation that are relevant artinya jumlah item rekomendasi yang relevan
    * #of item we recommend artinya jumlah item yang direkomendasikan

* **Collaborative Filtering (Neural Network)**:

  * **Root Mean Squared Error (RMSE)**: Mengukur deviasi antara prediksi dan label sebenarnya. Semakin rendah RMSE, semakin baik prediksi model. Beberapa algoritma dikembangkan dan dibandingkan berdasarkan metrik evaluasi untuk menentukan model terbaik secara objektif.
![RMSE](rmse.png)
Penjelasan Komponen:

    * n: Jumlah total data pengamatan (jumlah prediksi).
    * y_i: Nilai aktual/real (ground truth), misalnya rating asli yang diberikan pengguna.
    * hat{y}_i: Nilai prediksi dari model (rating yang diprediksi).
    * y_i - hat{y}_i: Selisih antara nilai aktual dan prediksi, disebut juga sebagai error.
    * (y_i - hat{y}_i)^2: Mengkuadratkan error untuk memastikan nilai negatif tidak membatalkan nilai positif.
    * sum: Menjumlahkan semua squared error.
    * sqrt{}: Akar kuadrat dari hasil rata-rata error kuadrat.

  * Menggunakan **Precision** -> precision adalah jumlah item rekomendasi yang relevan. Misal, sistem memberi 5 item untuk direkomendasikan pada pengguna. Kemudian, dari 5 item itu, ada 3 yang relevan. Maka presisinya jadi 60%.
![Precision](precision.png)
Penjelasan Komponen:
    * #of recommendation that are relevant artinya jumlah item rekomendasi yang relevan
    * #of item we recommend artinya jumlah item yang direkomendasikan

### Hasil Evaluasi Model

* Penerapan Metrik Precision pada evaluasi Content Based Filtering

Dari hasil rekomendasi di atas, diketahui bahwa Final Cut, The (2004) termasuk ke dalam kategori Sci-Fi dan Thriller. Dari 5 item yang direkomendasikan, 5 item memiliki kategori Sci-Fi dan Thriller (similar). Artinya, precision sistem kita sebesar 5/5 atau 100%.

Ini sesuai dengan formula precision.
Precision = #of recommendation that are relevant/#of item we recommend.
Pada contoh rekomendasi film di atas:
Precission = 5/5.
Jadi presisinya = 100%

* Penerapan Metrik RMSE pada evaluasi Collaborative Filtering
![RMSE Model](rmse_model.png)

Grafik ini menampilkan **learning curve** untuk model rekomendasi yang diukur menggunakan **Root Mean Squared Error (RMSE)** terhadap data pelatihan (`train`) dan data pengujian (`test`) selama beberapa **epoch** (iterasi pelatihan). Berikut adalah penjelasannya:

1. **Kurva Pelatihan (biru):**

   * RMSE terus **menurun secara konsisten**, yang menunjukkan bahwa model semakin baik dalam mempelajari data pelatihan.
   * Tidak ada tanda stagnasi — artinya model terus belajar dari data.

2. **Kurva Pengujian (oranye):**

   * Awalnya RMSE menurun, mencapai titik terendah sekitar **epoch ke-3 atau ke-4**.
   * Setelah itu, RMSE **mulai naik sedikit**, yang menunjukkan **overfitting** — model terlalu menyesuaikan diri terhadap data pelatihan, dan performa pada data baru menurun.

* Penerapan Metrik Precision pada evaluasi Collaborative Filtering

Dari hasil rekomendasi di atas, diketahui bahwa userId 432 menyukai genre termasuk ke dalam kategori Drama, Horror, Romance, dan Thriller. Dari 10 item yang direkomendasikan, 8 item memiliki salah satu dari kategori Drama, Horror, Romance dan Thriller (similar). Artinya, precision sistem kita sebesar 8/10 atau 80%.

Ini sesuai dengan formula precision.
Precision = #of recommendation that are relevant/#of item we recommend.
Pada contoh rekomendasi film di atas:
Precission = 8/10.
Jadi presisinya = 80%

### Interpretasi Hasil

* **Content-Based Filtering** memberikan performa **precision terbaik (100%)**. Dalam uji coba menggunakan film *"Final Cut, The (2004)"* yang memiliki genre *Sci-Fi* dan *Thriller*, sistem merekomendasikan **5 film**, dan **semua** film tersebut mengandung genre yang sama.

  * **Precision = 5/5 = 100%**
  * Artinya, **semua film yang direkomendasikan** oleh sistem berbasis konten **relevan** terhadap genre yang dicari.

* **Collaborative Filtering** memberikan performa yang cukup baik pada metrik RMSE. Hal yang dapat diambil dari hasil RMSE adalah:
    * **Best epoch**: Sekitar epoch ke-3 hingga ke-4 adalah titik optimal karena RMSE test terendah tercapai di sini.
    * **Overfitting muncul setelah epoch ke-4**, ditandai dengan gap yang semakin besar antara kurva train dan test.

* **Collaborative Filtering** menghasilkan precision sebesar **80.00%**. Dalam contoh uji coba terhadap **userId 432**, diketahui bahwa pengguna menyukai genre *Drama*, *Horror*, *Romance*, dan *Thriller*. Sistem merekomendasikan **10 film**, dan **8 dari 10** memiliki salah satu dari genre yang disukai pengguna.

  * **Precision = 8/10 = 80%**
  * Artinya, **sebagian besar** rekomendasi dari sistem kolaboratif sudah sesuai dengan preferensi pengguna, meskipun terdapat dua film yang kurang relevan.

## Kesimpulan

* **Content-Based Filtering** unggul dalam menjaga **relevansi konten**, sangat cocok digunakan saat data pengguna sedikit atau kita ingin mempertahankan fokus pada genre tertentu.
* **Collaborative Filtering** memberikan hasil yang cukup baik dengan precision 80%, dan lebih mampu **menangkap pola kompleks** antar pengguna - cocok jika riwayat interaksi cukup lengkap.