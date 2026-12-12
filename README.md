# Deepfake Audio Detection Using a Hybrid CRNN Architecture

<p align="center">
  <a href="#-english">🇬🇧 English</a> •
  <a href="#-türkçe">🇹🇷 Türkçe</a>
</p>

---

## 🇬🇧 English

### Overview
This project implements an end-to-end Deep Learning pipeline in **PyTorch** to distinguish **authentic human speech (`Real`)** from **AI-generated synthetic speech (`Fake`)** using a **Hybrid CRNN (2D-CNN + Bidirectional GRU + Temporal Self-Attention)** architecture.

### Dataset
- **Source:** [The Fake-or-Real (FoR) Dataset (`for-2sec` subset)](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) *(Reimao & Tzerpos, York University)*
- **Format:** Standardized 2-second `.wav` speech recordings (balanced binary classification: `0 = Real`, `1 = Fake`).
- **Splits (17,870 total samples):**
  - **Training:** `13,956` (`6,978` Real / `6,978` Fake)
  - **Validation:** `2,826` (`1,413` Real / `1,413` Fake)
  - **Testing (Held-Out Unseen Split):** `1,088` (`544` Real / `544` Fake)

### Signal Preprocessing & 3-Channel Acoustic Features
To eliminate noise-floor and silence-duration shortcuts, each audio clip undergoes:
1. **Resampling & Mono Conversion:** Standardized to **16 kHz** mono.
2. **Peak Normalization & Energy-Based VAD (`-28 dB`):** Removes leading/trailing silence and standardizes active speech to `2.0 s` (`32,000` samples).
3. **3-Channel Time-Frequency Representation `(3, 64, 126)`:**
   - **Channel 0 — Clamped Log-Mel Spectrogram (`45 dB` dynamic range)**
   - **Channel 1 — Delta ($\Delta$):** First-order temporal derivative
   - **Channel 2 — Delta-Delta ($\Delta^2$):** Second-order temporal derivative

### Model Architecture (`325,091` Trainable Parameters)
```text
3-Channel Acoustic Tensor (3, 64, 126)
   └──► 2D-CNN Backbone (3 Blocks: Conv2d + BatchNorm2d + GELU + MaxPool2d + Dropout2d)
           └──► Spectral-to-Temporal Projection (T = 31 frames)
                   └──► 2-Layer Bidirectional GRU (BiGRU)
                           └──► Temporal Self-Attention Pooling (α_t)
                                   └──► Classification Head (Real vs. Fake)
```

### Training & Regularization
- **Optimizer & Schedule:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) with `CosineAnnealingLR` over **18 epochs**.
- **Loss & Stability:** Cross-Entropy Loss with **Label Smoothing ($\epsilon = 0.05$)** and gradient clipping (`max_norm = 2.0`).
- **Augmentation (Training Only):** **SpecAugment** (frequency & time masking), circular time-shifting, and additive Gaussian noise ($\sigma = 0.08$).
- **Best Checkpoint:** Restored from **Epoch 15** (`Val Loss = 0.1439`, `Val Accuracy = 98.80%`).

### Experimental Results (Held-Out Test Set)
Eliminating noise-floor shortcut learning (baseline raw `80 dB` spectrogram: `50.00%` test accuracy, `0.3604` ROC-AUC) improved unseen test generalization to **`92.46%` accuracy** and **`0.9737` ROC-AUC**:

| Metric | Score |
| :--- | ---: |
| **Test Accuracy** | **92.46%** |
| **Macro F1-Score** | **92.46%** |
| **Fake-Class Precision** | **93.10%** |
| **Fake-Class Recall** | **91.73%** |
| **Fake-Class F1-Score** | **92.41%** |
| **Real-Class Specificity** | **93.20%** |
| **Test Cross-Entropy Loss** | **0.2773** |
| **ROC-AUC** | **0.9737** |

- **Confusion Matrix (`1,088` samples):** `TN = 507`, `FP = 37`, `TP = 499`, `FN = 45`.

### How to Run
1. Open [The Fake-or-Real (FoR) Dataset](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) on Kaggle and click **New Notebook**.
2. Import `Deepfake_Audio_Detection_CRNN.ipynb` via **File → Import Notebook**.
3. Enable a GPU accelerator (`GPU T4 x2` or `P100`) and run all cells (`SEED = 42` ensures reproducibility).

---

## 🇹🇷 Türkçe

### Proje Özeti
Bu proje, **gerçek insan sesi (`Real`)** ile **yapay zeka tarafından üretilen sentetik/klonlanmış sesleri (`Fake`)** ayırt etmek amacıyla **PyTorch** ile geliştirilmiş uçtan uca bir Derin Öğrenme (**Deepfake Ses Tespiti**) çalışmasıdır. Model olarak **Hibrit CRNN (2D-CNN + Çift Yönlü GRU + Zamansal Öz-Dikkat / Temporal Self-Attention)** mimarisi kullanılmıştır.

### Veri Seti
- **Kaynak:** [The Fake-or-Real (FoR) Veri Seti (`for-2sec` alt kümesi)](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) *(Reimao & Tzerpos, York University)*
- **Format:** 2 saniyeye standartlaştırılmış `.wav` ses kayıtları (dengeli ikili sınıflandırma: `0 = Real`, `1 = Fake`).
- **Veri Dağılımı (Toplam 17.870 kayıt):**
  - **Eğitim (Training):** `13.956` (`6.978` Gerçek / `6.978` Sahte)
  - **Doğrulama (Validation):** `2.826` (`1.413` Gerçek / `1.413` Sahte)
  - **Test (Hiç Görülmemiş Test Kümesi):** `1.088` (`544` Gerçek / `544` Sahte)

### Sinyal Ön İşleme ve 3 Kanallı Akustik Özellik Çıkarımı
Arka plan dip gürültüsü ve sessizlik süresi kısayollarını (*shortcut learning*) engellemek için her ses kaydına şu adımlar uygulanmıştır:
1. **Yeniden Örnekleme & Mono Dönüşümü:** Tüm kayıtlar **16 kHz** tek kanallı (mono) formata getirilmiştir.
2. **Genlik Normalizasyonu & Enerji Tabanlı VAD (`-28 dB`):** Konuşma başı/sonu boşlukları filtrelenerek aktif konuşma `2.0 saniyeye` (`32.000` örneklem) sabitlenmiştir.
3. **3 Kanallı Zaman-Frekans Tensörü `(3, 64, 126)`:**
   - **Kanal 0 — Dinamik Aralığı Sınırlı Log-Mel Spektrogram (`45 dB`)**
   - **Kanal 1 — Delta ($\Delta$):** 1. dereceden zamansal türev (formant hızı)
   - **Kanal 2 — Delta-Delta ($\Delta^2$):** 2. dereceden zamansal türev (akustik ivme)

### Model Mimarisi (`325.091` Eğitilebilir Parametre)
- **2D-CNN Omurgası (3 Blok):** Spektrogram üzerindeki yerel frekans ve yapay zeka vocoder izlerini çıkarır (`Conv2d`, `BatchNorm2d`, `GELU`, `MaxPool2d`, `Dropout2d`).
- **Zamansal İzdüşüm (`T = 31` çerçeve):** Frekans özelliklerini zaman dizisine dönüştürür.
- **2 Katmanlı BiGRU:** Konuşma akışını hem ileri hem geri yönde modelleyerek tonlama ve geçiş doğallığını inceler.
- **Temporal Self-Attention ($\alpha_t$) & Sınıflandırıcı:** Karar aşamasında hangi zaman dilimlerinin belirleyici olduğunu ağırlıklandırır ve görselleştirilebilir açıklanabilirlik sunar.

### Eğitim ve Düzenlileştirme (Regularization)
- **Optimizasyon:** **18 Epoch**, `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) ve `CosineAnnealingLR`.
- **Kayıp ve Kararlılık:** **Label Smoothing ($\epsilon = 0.05$)** içeren Cross-Entropy Loss ve gradyan kırpma (`max_norm = 2.0`).
- **Veri Artırma (Yalnızca Eğitimde):** **SpecAugment** (frekans ve zaman maskeleme), döngüsel zaman kaydırma (*circular time-shifting*) ve Gauss kanal gürültüsü ($\sigma = 0.08$).
- **En İyi Model (Checkpoint):** **15. Epoch** (`Val Loss = 0.1439`, `Val Accuracy = %98.80`).

### Test Kümesi Sonuçları
Ham `80 dB` spektrogram ile oluşan dip gürültüsü kısayolunun (`%50.00` test doğruluğu, `0.3604` ROC-AUC) giderilmesiyle hiç görülmemiş test kümesinde **`%92.46` doğruluk** ve **`0.9737` ROC-AUC** elde edilmiştir:

| Metrik | Sonuç |
| :--- | ---: |
| **Test Doğruluğu (Accuracy)** | **%92.46** |
| **Macro F1-Score** | **%92.46** |
| **Sahte Sınıfı Kesinliği (Precision)** | **%93.10** |
| **Sahte Sınıfı Duyarlılığı (Recall)** | **%91.73** |
| **Sahte Sınıfı F1-Score** | **%92.41** |
| **Gerçek Sınıfı Özgüllüğü (Specificity)** | **%93.20** |
| **Test Kaybı (Cross-Entropy Loss)** | **0.2773** |
| **ROC-AUC Skoru** | **0.9737** |

- **Karmaşıklık Matrisi (`1.088` test örneği):** `TN = 507`, `FP = 37`, `TP = 499`, `FN = 45`.

### Nasıl Çalıştırılır?
1. Kaggle üzerinde [The Fake-or-Real (FoR) Veri Seti](https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset) sayfasından **New Notebook** oluşturun.
2. **File → Import Notebook** menüsünden `Deepfake_Audio_Detection_CRNN.ipynb` dosyasını yükleyin.
3. Sağ panelden GPU (`GPU T4 x2` veya `P100`) açıp tüm hücreleri çalıştırın (`SEED = 42` ile tekrarlanabilirlik sağlanmıştır).
