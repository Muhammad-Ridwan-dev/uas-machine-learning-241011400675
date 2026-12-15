# UAS Machine Learning: K-Means, PCA, & Q-Learning

| | |
|---|---|
| **Nama** | Muhammad Ridwan Arifin |
| **NIM** | 241011400675 |
| **Kelas** | 05TPLM005 (Reg B) |
| **Mata kuliah** | Machine Learning |
| **`RANDOM_STATE`** | 75 (2 digit terakhir NIM) |

Seluruh jawaban ada di [`tugas_UAS.ipynb`](tugas_UAS.ipynb). Notebook sudah dijalankan (*Run All*), sehingga semua output dan grafik langsung terlihat saat dibuka di GitHub. Model dan metrik (`StandardScaler`, `KMeans`, `PCA`, `silhouette_score`, `GridWorld`, `QLearning`, `draw_grid`) diimplementasikan sendiri dengan NumPy. `scikit-learn` hanya dipakai pada soal Bonus untuk perbandingan.

## Struktur repositori

```
uas-machine-learning-241011400675/
├── README.md
├── tugas_UAS.ipynb      # notebook lengkap dengan output
├── Kopi_Data.csv        # Bagian A
├── Smartphone_Data.csv  # Bagian B
├── Maze_Map.csv         # Bagian C
├── requirements.txt
└── .gitignore
```

## Ringkasan hasil

### Bagian A: K-Means (Kopi_Data.csv, 120 pelanggan)

- Inisialisasi acak bisa terjebak di *local minimum*: dari 100 `random_state`, 75 menemukan inertia 23,691, sedangkan sisanya terjebak di 45,198 sampai 105,248. Fungsi `kmeans_best` (10 kali percobaan, ambil inertia terkecil) mengatasinya.
- **K terpilih = 4**. Elbow dan silhouette sama-sama menunjuk K=4: inertia **23,691** dan silhouette **0,6325** (tertinggi).
- Segmen pelanggan: *Jarang & hemat* (30), *Premium: jarang tapi boros* (24), *Langganan harian hemat* (35), *Reguler menengah* (31).
- Pelanggan baru P1 sampai P5 masuk ke cluster 2, 0, 1, 3, dan 1. **P5** paling meragukan (rasio jarak 0,831 antara centroid Premium dan Reguler).

### Bagian B: PCA + K-Means (Smartphone_Data.csv, 120 data, 7 fitur)

- Explained variance: PC1 **44,52%**, PC2 **34,43%**. Dua komponen menyimpan **78,95%**, dan 3 komponen dibutuhkan untuk mencapai ≥ 80% (**85,81%**).
- PC1 = "kelas spesifikasi dan harga" (Harga, RAM, Storage, Kamera). PC2 = "ukuran fisik dan baterai" (Berat, Baterai, Layar).
- **K terpilih = 4** (silhouette **0,7091**, inertia 57,985 pada ruang PCA). Dibanding K-Means pada 7 fitur penuh, hanya **3 dari 120 smartphone (2,5%)** yang dikelompokkan berbeda.
- Segmen: *Gaming / baterai jumbo* (30), *Flagship kamera* (27), *Mid-range ringkas* (33), *Entry-level* (30).
- Smartphone baru H1 sampai H4 masuk ke Entry-level, Flagship kamera, Gaming / baterai jumbo, dan Mid-range ringkas. Tanpa scaling, semua prediksi menjadi salah (PC mencapai ribuan).

### Bagian C: Q-Learning (Maze_Map.csv, 7 × 9 dengan lumpur)

- Jalur manual: lewat lumpur = 8 langkah, total reward **4**. Memutar tanpa lumpur = 10 langkah, total reward **11**.
- Random agent (1000 episode): goal 36, hole 944, time out 20.
- Training (`alpha=0.1`, `gamma=0.9`, 500 episode): rata-rata reward 50 episode pertama **-47,26**, 50 episode terakhir **9,16**. Mulai episode ke-151 agent hampir selalu mencapai G.
- **Jalur yang dipelajari: 10 langkah, total reward 11, tidak melewati lumpur**: (0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (3,2) → (4,2) → (4,1) → (4,0) → (5,0) → G.
- Eksperimen reward lumpur: -1 dan -2 → lewat lumpur (8 langkah). -5 dan -10 → memutar (10 langkah). Semuanya sesuai prediksi. Total reward kedua jalur sama pada m = -3. Karena agent memaksimalkan return berdiskon (γ = 0,9), pada 500 episode agent tetap memilih jalur memutar, tetapi dengan 3000 episode kelima `random_state` berpindah ke jalur lumpur.
- Eksperimen hyperparameter: `alpha = 0,01` gagal mencapai G dalam 500 episode, `alpha = 0,5` paling cepat belajar, dan `epsilon_decay = 0,999` membuat reward training rendah (-18,56) walaupun jalur akhirnya benar.

### Bagian D & Bonus

- Bagian D: jawaban konsep (supervised vs unsupervised vs RL, inertia vs silhouette, informasi yang hilang di PCA, exploration vs exploitation, desain reward). Ada percobaan tambahan untuk D5: dengan reward langkah +1, agent belajar berputar-putar tanpa menuju goal.
- Bonus: hasil implementasi sendiri sama dengan scikit-learn (explained variance, loading, silhouette, dan inertia). Satu-satunya selisih berasal dari default `init='k-means++'` dan `n_init='auto'` milik scikit-learn pada K-Means di data PCA (inertia 57,9872 vs 57,9853).

## Menjalankan ulang

```bash
pip install -r requirements.txt
jupyter notebook tugas_UAS.ipynb   # lalu Run All
```
