"""
Musteri Ayrilma (Churn) Tahmini - Temel Makine Ogrenmesi Akisi
================================================================

Amac
----
Bu dosya, Turkiye Yapay Zeka Akademisi Makine Ogrenmesi dersi kapsamindaki
ara odev icin hazirlanmistir. Amac; veri olusturma/okuma, temel veri on
isleme (eksik deger doldurma, kategorik kodlama, olcekleme), basit bir
oznitelik uretimi, train/validation/test bolme ve en az iki siniflandirma
modelinin (Logistic Regression ve KNN, bonus olarak Decision Tree)
egitilip karsilastirilmasi adimlarini tek bir akis halinde uygulamaktir.
Hedef degisken `churn`: 0 = musteri kaliyor, 1 = musteri ayriliyor.

Kullanilan kutuphaneler
-----------------------
- numpy, pandas        : veri olusturma ve islenmesi
- scikit-learn          : on isleme (encoding, scaling), model egitimi,
                          train/validation/test bolme, metrik hesaplama

Calistirma adimlari
--------------------
1) Depoyu klonlayin / indirin.
2) (Onerilir) Bir sanal ortam olusturup aktif edin.
3) Bagimliliklari kurun:  pip install -r requirements.txt
4) Scripti calistirin:    python musteri_ayrilma_tahmini.py

Script, calistirildiginda veri setini kendi icinde rastgele (sabit seed ile
tekrarlanabilir sekilde) uretir; dis bir veri dosyasina ihtiyac yoktur.
Tum adimlarin ciktilari (veri inceleme, on isleme, model karsilastirmasi,
test metrikleri ve kisa yorum) konsola yazdirilir.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def baslik(yazi):
    print("\n" + "=" * 70)
    print(yazi)
    print("=" * 70)


# ---------------------------------------------------------------------
# 2) Veri setinin hazirlanmasi (sentetik musteri verisi uretimi)
# ---------------------------------------------------------------------
def veri_seti_olustur(n=600):
    """En az 100 satirlik basit bir musteri veri seti uretir.

    Hedef degisken (churn), bazi ozniteliklerle (dusuk abonelik suresi,
    yuksek destek talebi sayisi gibi) mantikli bir iliskiye sahip olacak
    sekilde, gurultu eklenerek olusturulur.
    """
    sehirler = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"]
    uyelik_tipleri = ["Standart", "Premium", "VIP"]

    yas = np.random.randint(18, 70, size=n)
    gelir = np.round(np.random.normal(loc=18000, scale=7000, size=n).clip(3000, 60000), 2)
    abonelik_suresi = np.random.randint(1, 60, size=n)  # ay cinsinden
    destek_talebi_sayisi = np.random.poisson(lam=2.0, size=n)
    sehir = np.random.choice(sehirler, size=n)
    uyelik_tipi = np.random.choice(uyelik_tipleri, size=n, p=[0.5, 0.35, 0.15])

    # churn olasiligini, bazi degiskenlere bagli mantikli bir skorla uretelim
    skor = (
        -0.04 * abonelik_suresi
        + 0.35 * destek_talebi_sayisi
        - 0.00006 * gelir
        + np.where(uyelik_tipi == "VIP", -1.0, 0.0)
        + np.where(uyelik_tipi == "Standart", 0.4, 0.0)
        + np.random.normal(0, 1.0, size=n)
    )
    churn_olasiligi = 1 / (1 + np.exp(-skor))
    churn = (churn_olasiligi > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "yas": yas,
            "gelir": gelir,
            "abonelik_suresi": abonelik_suresi,
            "destek_talebi_sayisi": destek_talebi_sayisi,
            "sehir": sehir,
            "uyelik_tipi": uyelik_tipi,
            "churn": churn,
        }
    )

    # Gercekci olmasi icin bazi hucrelere kasitli olarak eksik deger ekleyelim
    rastgele_index_gelir = np.random.choice(df.index, size=int(n * 0.03), replace=False)
    rastgele_index_destek = np.random.choice(df.index, size=int(n * 0.02), replace=False)
    df.loc[rastgele_index_gelir, "gelir"] = np.nan
    df.loc[rastgele_index_destek, "destek_talebi_sayisi"] = np.nan

    return df


def main():
    # -------------------------------------------------------------
    # 2) Veri setini hazirla
    # -------------------------------------------------------------
    df = veri_seti_olustur(n=600)

    # -------------------------------------------------------------
    # 3) Ilk satirlar, satir/sutun sayisi, hedef degisken dagilimi
    # -------------------------------------------------------------
    baslik("3) Veri Setine Ilk Bakis")
    print("Ilk 5 satir:")
    print(df.head())
    print(f"\nSatir sayisi: {df.shape[0]}, Sutun sayisi: {df.shape[1]}")
    print("\nHedef degisken (churn) dagilimi:")
    print(df["churn"].value_counts())
    print("\nHedef degisken (churn) yuzde dagilimi:")
    print((df["churn"].value_counts(normalize=True) * 100).round(2))

    # -------------------------------------------------------------
    # 4) Eksik deger kontrolu ve doldurma
    # -------------------------------------------------------------
    baslik("4) Eksik Deger Kontrolu")
    print("Doldurmadan once eksik deger sayilari:")
    print(df.isnull().sum())

    df["gelir"] = df["gelir"].fillna(df["gelir"].median())
    df["destek_talebi_sayisi"] = df["destek_talebi_sayisi"].fillna(
        df["destek_talebi_sayisi"].median()
    )

    print("\nDoldurmadan sonra eksik deger sayilari:")
    print(df.isnull().sum())

    # -------------------------------------------------------------
    # 7) Basit oznitelik uretimi (encoding/scaling'den once, ham
    #    sayisal sutunlardan turetilerek yapiliyor)
    # -------------------------------------------------------------
    baslik("7) Oznitelik Uretimi")
    df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
    df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)
    print("Uretilen yeni ozellikler: 'destek_talebi_var_mi', 'abonelik_yili'")
    print(df[["abonelik_suresi", "abonelik_yili", "destek_talebi_sayisi", "destek_talebi_var_mi"]].head())

    # -------------------------------------------------------------
    # 5) Kategorik degiskenleri One-Hot Encoding ile sayisallastirma
    # -------------------------------------------------------------
    baslik("5) Kategorik Degiskenlerin One-Hot Encoding ile Donusturulmesi")
    df_encoded = pd.get_dummies(df, columns=["sehir", "uyelik_tipi"], drop_first=True)
    print(f"One-Hot Encoding oncesi sutun sayisi: {df.shape[1]}")
    print(f"One-Hot Encoding sonrasi sutun sayisi: {df_encoded.shape[1]}")
    print(list(df_encoded.columns))

    # -------------------------------------------------------------
    # 8) Train / Validation / Test bolme (stratify ile)
    # -------------------------------------------------------------
    baslik("8) Train / Validation / Test Bolme")
    X = df_encoded.drop(columns=["churn"])
    y = df_encoded["churn"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp
    )

    print(f"Train boyutu: {X_train.shape[0]} satir")
    print(f"Validation boyutu: {X_val.shape[0]} satir")
    print(f"Test boyutu: {X_test.shape[0]} satir")

    # -------------------------------------------------------------
    # 6) Sayisal degiskenlerde olcekleme (sadece train ile fit edilir,
    #    ayni donusum validation/test'e uygulanir -> veri sizintisi
    #    onlenir)
    # -------------------------------------------------------------
    baslik("6) Sayisal Degiskenlerde Olcekleme (StandardScaler)")
    sayisal_sutunlar = ["yas", "gelir", "abonelik_suresi", "abonelik_yili", "destek_talebi_sayisi"]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])
    X_val_scaled[sayisal_sutunlar] = scaler.transform(X_val[sayisal_sutunlar])
    X_test_scaled[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])
    print(f"Olceklenen sutunlar: {sayisal_sutunlar}")

    # -------------------------------------------------------------
    # 9) En az 2 model egitimi: Logistic Regression, KNN
    #    (bonus: Decision Tree)
    # -------------------------------------------------------------
    baslik("9) Model Egitimi")
    modeller = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_SEED, max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree (bonus)": DecisionTreeClassifier(random_state=RANDOM_SEED, max_depth=5),
    }

    for isim, model in modeller.items():
        model.fit(X_train_scaled, y_train)
        print(f"- {isim} egitildi.")

    # -------------------------------------------------------------
    # 10) Validation sonuclarina gore model karsilastirmasi
    # -------------------------------------------------------------
    baslik("10) Validation Performans Karsilastirmasi")
    val_sonuclari = {}
    for isim, model in modeller.items():
        tahmin_val = model.predict(X_val_scaled)
        val_sonuclari[isim] = {
            "accuracy": accuracy_score(y_val, tahmin_val),
            "precision": precision_score(y_val, tahmin_val, zero_division=0),
            "recall": recall_score(y_val, tahmin_val, zero_division=0),
            "f1": f1_score(y_val, tahmin_val, zero_division=0),
        }

    val_df = pd.DataFrame(val_sonuclari).T.round(4)
    print(val_df)

    en_iyi_model_adi = val_df["f1"].idxmax()
    en_iyi_model = modeller[en_iyi_model_adi]
    print(f"\nValidation F1-score'a gore secilen model: {en_iyi_model_adi}")

    # -------------------------------------------------------------
    # 11) Secilen modelin test verisi uzerinde degerlendirilmesi
    # -------------------------------------------------------------
    baslik("11) Test Seti Performansi")
    tahmin_test = en_iyi_model.predict(X_test_scaled)

    test_accuracy = accuracy_score(y_test, tahmin_test)
    test_precision = precision_score(y_test, tahmin_test, zero_division=0)
    test_recall = recall_score(y_test, tahmin_test, zero_division=0)
    test_f1 = f1_score(y_test, tahmin_test, zero_division=0)
    cm = confusion_matrix(y_test, tahmin_test)

    print(f"Secilen model: {en_iyi_model_adi}")
    print(f"Accuracy : {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall   : {test_recall:.4f}")
    print(f"F1-score : {test_f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nSiniflandirma Raporu:")
    print(classification_report(y_test, tahmin_test, zero_division=0))

    # -------------------------------------------------------------
    # 12) Kisa yorum
    # -------------------------------------------------------------
    baslik("12) Sonuc Yorumu")
    siralama = val_df.sort_values("f1", ascending=False)
    ikinci_model_adi = siralama.index[1] if len(siralama) > 1 else None

    yorum = (
        f"Validation performansina gore en iyi sonucu '{en_iyi_model_adi}' modeli verdi "
        f"(F1-score: {val_df.loc[en_iyi_model_adi, 'f1']:.4f}). "
    )
    if ikinci_model_adi is not None:
        yorum += (
            f"'{ikinci_model_adi}' modeli ise F1-score: "
            f"{val_df.loc[ikinci_model_adi, 'f1']:.4f} ile ikinci sirada kaldi. "
        )
    yorum += (
        "Bunun olasi nedeni; Logistic Regression'un churn ile sayisal ozellikler "
        "(abonelik suresi, destek talebi sayisi, gelir) arasindaki iliskinin buyuk olcude "
        "dogrusal olmasindan avantaj saglamasi, KNN'nin ise olceklenmis olsa bile yuksek "
        "boyutlu (one-hot encoded) uzayda komsuluk mesafelerinin daha az ayirt edici "
        "olmasidir. Decision Tree ise kucuk veri setinde kolayca asiri ogrenmeye (overfitting) "
        "egilimli oldugu icin validation setinde diger modellerin gerisinde kalabilir. "
        f"Secilen '{en_iyi_model_adi}' modeli, test setinde de {test_f1:.4f} F1-score ile "
        "tutarli bir performans gostermistir."
    )
    print(yorum)


if __name__ == "__main__":
    main()
