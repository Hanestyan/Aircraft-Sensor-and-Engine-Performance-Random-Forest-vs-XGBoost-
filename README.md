# Aircraft Engine Predictive Maintenance: Random Forest vs XGBoost

Eksperimen untuk memprediksi potensi kerusakan mesin pesawat dalam **30 siklus terbang ke depan** menggunakan pendekatan *Predictive Maintenance* (binary classification).

## 1. Dataset
Menggunakan dataset [Aircraft Sensor and Engine Performance (Kaggle)](https://www.kaggle.com/datasets/aadharshviswanath/aircraft-sensor-and-engine-performance) yang berbasis simulasi NASA C-MAPSS.

* **File yang digunakan:**
  * `PM_train.txt`: Data historis sensor mesin dari awal operasi hingga rusak (`20.631` baris, `26` kolom).
  * `PM_test.txt`: Data uji sensor mesin (`11.939` baris, `26` kolom).
  * `PM_truth.txt`: Nilai *Remaining Useful Life* (RUL) sebenarnya untuk data uji (`100` baris, `1` kolom).
* **Skema Fitur:** 21 kolom sensor (`s1` sampai `s21`).
* **Target (`label`):**
  * `0` (**Aman**): Sisa umur mesin (RUL) $> 30$ siklus.
  * `1` (**Akan Rusak**): Sisa umur mesin (RUL) $\le 30$ siklus.

## 2. Metodologi & Skenario Eksperimen
Dua algoritma *Ensemble Learning* diuji pada data dan fitur yang sama persis:
1. **Random Forest (`RandomForestClassifier`):** Pendekatan *Bagging* (`n_estimators=100`, `random_state=42`).
2. **XGBoost (`XGBClassifier`):** Pendekatan *Boosting* (`n_estimators=100`, `max_depth=5`, `learning_rate=0.1`, `eval_metric='logloss'`, `random_state=42`).

Evaluasi dilakukan dengan fokus pada **keselamatan penerbangan**—artinya **False Negative (`FN`)** atau mesin rusak yang gagal terdeteksi harus ditekan serendah mungkin dengan memprioritaskan metrik **Recall** melalui *Threshold Tuning* (`0.50`, `0.30`, dan `0.05`) tanpa melakukan *retraining*.

## 3. Hasil Evaluasi (Test Set: 92 Mesin)
Distribusi kelas pada data uji akhir adalah `68` mesin **Aman (0)** dan `24` mesin **Akan Rusak (1)**. Skor **ROC-AUC** yang dicapai model **XGBoost** adalah **`0.9681`**.

### Perbandingan Performa pada Kelas `Rusak (1)`

| Threshold | Model | Precision | Recall | F1-Score | Accuracy (Overall) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **0.50** (Default) | Random Forest | 0.88 | **0.62** | **0.73** | 0.88 |
| | XGBoost | **0.93** | 0.58 | 0.72 | 0.88 |
| **0.30** | Random Forest | 0.90 | 0.75 | 0.82 | 0.91 |
| | XGBoost | 0.90 | 0.75 | 0.82 | 0.91 |
| **0.05** (Sensitif) | Random Forest | **0.74** | **0.96** | **0.84** | 0.90 |
| | XGBoost | 0.73 | 0.92 | 0.81 | 0.89 |

### Detail Confusion Matrix — Random Forest
* **Threshold 0.50:** `[[66, 2], [9, 15]]` (9 mesin rusak kecolongan)
* **Threshold 0.30:** `[[66, 2], [6, 18]]` (6 mesin rusak kecolongan)
* **Threshold 0.05:** `[[60, 8], [1, 23]]` (Hanya **1** mesin rusak kecolongan)

## 4. Temuan Utama (Key Insights)
1. **Jebakan Accuracy pada Data Imbalanced:** Pada threshold default `0.50`, kedua model terlihat memiliki akurasi bagus (`88%`), padahal pada Random Forest masih terdapat **9 dari 24 mesin rusak** yang salah diprediksi aman.
2. **Dampak Threshold Tuning:** Menurunkan threshold dari `0.50` ke `0.30` memperbaiki hampir seluruh metrik tanpa menambah *False Positive*. Menurunkannya lagi ke `0.05` menghasilkan *sweet spot* keselamatan pada Random Forest dengan **Recall 96%** (hanya 1 *False Negative* dengan konsekuensi 8 alarm palsu).
3. **Random Forest vs XGBoost Tanpa Tuning Lanjutan:** Pada setelan dasar (tanpa `scale_pos_weight`), performa keduanya **identik** di threshold `0.30`, sementara Random Forest unggul tipis di threshold `0.05` (Recall `0.96` vs `0.92`).
4. **Perbedaan Distribusi Feature Importance:**
   * Kedua model kompak menempatkan **`s11`** dan **`s4`** sebagai dua sensor paling berpengaruh.
   * **XGBoost** memusatkan bobot kepentingan secara dominan pada **`s11`** (> 0.60) karena sifat perhitungan *gain* dan akses penuh ke seluruh fitur.
   * **Random Forest** membagi bobot secara lebih merata ke beberapa sensor (`s11`, `s4`, `s7`, `s12`, `s15`) akibat mekanisme *feature randomness* di tiap percabangan pohon.

## 5. Cara Menjalankan
Notebook eksperimen dipisah per model (Random Forest dan XGBoost) dengan struktur sel bertahap:
1. Import library (`pandas`, `matplotlib`, `scikit-learn`, `xgboost`) dan load file `.txt` dari `/kaggle/input`.
2. Penamaan kolom, perhitungan `RUL`, dan pembuatan label biner (`RUL <= 30`).
3. Pelatihan model (`.fit()`).
4. Evaluasi `classification_report`, `roc_auc_score`, dan uji *threshold* (`0.5`, `0.3`, `0.05`).
5. Visualisasi *Confusion Matrix*, *ROC Curve*, *Top 10 Feature Importance*, dan kurva *Precision-Recall vs Threshold*.