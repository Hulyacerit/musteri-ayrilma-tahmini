# Müşteri Ayrılma (Churn) Tahmini — Temel Makine Öğrenmesi Akışı

Türkiye Yapay Zeka Akademisi, Makine Öğrenmesi dersi ara ödevi.

## Projenin Amacı

Bu proje, küçük ve anlaşılır bir sınıflandırma problemi (müşteri ayrılma /
churn tahmini) üzerinde temel bir makine öğrenmesi akışını uçtan uca
uygulamaktadır:

- Veri oluşturma (sentetik müşteri verisi, ≥100 satır)
- Veri inceleme (ilk satırlar, boyut, hedef değişken dağılımı)
- Eksik değer kontrolü ve doldurma
- Kategorik değişkenlerin One-Hot Encoding ile sayısallaştırılması
- Sayısal değişkenlerde `StandardScaler` ile ölçekleme
- Basit öznitelik üretimi (`destek_talebi_var_mi`, `abonelik_yili`)
- Train / Validation / Test bölme (stratify ile, sınıf dengesizliği korunarak)
- En az iki modelin eğitimi: **Logistic Regression** ve **KNN**
  (bonus olarak **Decision Tree** de eklendi)
- Validation sonuçlarına göre model karşılaştırması ve en iyi modelin
  test setinde değerlendirilmesi (accuracy, precision, recall, F1-score,
  confusion matrix)

## Veri Seti

Derste paylaşılan bir müşteri veri seti kullanılmadığı için, `musteri_ayrilma_tahmini.py`
içinde sabit bir rastgelelik tohumu (`random_state=42`) ile tekrarlanabilir,
600 satırlık sentetik bir müşteri veri seti üretilmektedir. Script her
çalıştırıldığında aynı veriyi ve aynı sonuçları üretir; ayrı bir veri
dosyasına ihtiyaç yoktur.

Sütunlar: `yas`, `gelir`, `abonelik_suresi`, `destek_talebi_sayisi`, `sehir`,
`uyelik_tipi`, `churn` (hedef değişken: 0 = kalır, 1 = ayrılır).

## Nasıl Çalıştırılır

```bash
# (Opsiyonel) sanal ortam oluşturma
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Bağımlılıkları kurma
pip install -r requirements.txt

# Scripti çalıştırma
python musteri_ayrilma_tahmini.py
```

Script çalıştığında tüm adımların çıktıları (veri inceleme, ön işleme,
model karşılaştırması, test metrikleri ve kısa yorum) sırasıyla konsola
yazdırılır.

## Sonuçlar ve Kısa Yorum

Veri setinde churn oranı dengesiz (~%85 kalan, ~%15 ayrılan).
Validation setinde F1-score'a göre karşılaştırma:

| Model                  | Accuracy | Precision | Recall | F1-score |
|-------------------------|----------|-----------|--------|----------|
| Logistic Regression     | 0.900    | 1.000     | 0.333  | 0.500    |
| KNN                     | 0.858    | 0.600     | 0.167  | 0.261    |
| Decision Tree (bonus)   | 0.825    | 0.400     | 0.333  | 0.364    |

Validation sonuçlarına göre en iyi F1-score'u **Logistic Regression** verdi
ve test seti üzerinde değerlendirilmek üzere seçildi. Test seti sonuçları:

- Accuracy: **0.867**
- Precision: **0.625**
- Recall: **0.278**
- F1-score: **0.385**
- Confusion Matrix:
  ```
  [[99  3]
   [13  5]]
  ```

**Yorum:** Logistic Regression, churn ile sayısal öznitelikler (abonelik
süresi, destek talebi sayısı, gelir) arasındaki ilişkinin büyük ölçüde
doğrusal olmasından avantaj sağlayarak en iyi F1-score'u elde etti. KNN,
ölçeklendirilmiş olsa bile One-Hot Encoding sonrası yüksek boyutlu uzayda
komşuluk mesafelerinin daha az ayırt edici olması nedeniyle geride kaldı;
Decision Tree ise küçük veri setinde aşırı öğrenmeye (overfitting) yatkın
olduğu için validation performansı diğerlerinin gerisinde kaldı. Genel
olarak recall değerinin düşük olması, veri setindeki sınıf dengesizliğinin
(churn=1 azınlıkta) modelin azınlık sınıfı daha az yakalamasına yol açtığını
gösteriyor; ileri bir çalışmada `class_weight='balanced'` veya
oversampling (SMOTE) gibi tekniklerle bu durum iyileştirilebilir.

## Dosya Yapısı

```
.
├── musteri_ayrilma_tahmini.py   # Ana Python dosyası (tüm akış burada)
├── requirements.txt             # Bağımlılıklar
└── README.md                    # Bu dosya
```
