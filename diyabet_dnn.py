# ==============================================================================
# Ders: Derin Öğrenme (Prof. Dr. Vedat TOPUZ)
# Ödev 2: Diyabet Tahmini için Derin Öğrenme (DNN) Uygulaması
# Öğrenci: Simagül Biçer (363425017) - Yapay Zeka Operatörlüğü
# Temel Alınan Kod: deep1.py
# ==============================================================================

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Sonuçların her çalıştırmada aynı çıkması için tohum sabitleme (Okul no: 363425017)
SEED = 17

def tohum_ayarla(seed=SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

def model_olustur(input_size, target_size=1, cikis_aktivasyon='sigmoid', kayip='binary_crossentropy'):
    tohum_ayarla(SEED)
    model = keras.Sequential([
        layers.Input(shape=(input_size,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(target_size, activation=cikis_aktivasyon)
    ])
    model.compile(optimizer='adam', loss=kayip, metrics=['accuracy'])
    return model

def metrikleri_hesapla(y_gercek, y_olasilik):
    y_tahmin = (y_olasilik >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_gercek, y_tahmin, labels=[0, 1]).ravel()
    acc = accuracy_score(y_gercek, y_tahmin)
    prec = precision_score(y_gercek, y_tahmin, zero_division=0)
    rec = recall_score(y_gercek, y_tahmin, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_gercek, y_tahmin, zero_division=0)
    auc = roc_auc_score(y_gercek, y_olasilik)
    return int(tn), int(fp), int(fn), int(tp), acc, prec, rec, spec, f1, auc

# Veri setini okuma
df = pd.read_csv('diabetes_prediction_dataset.csv')
epochs = 10
batch_size = 64
sonuclar = []

def deney_calistir(deney_adi, drop_first=True, scaler_kullan=True, target_size=1, cikis_akt='sigmoid', kayip='binary_crossentropy'):
    print(f"Çalıştırılıyor: {deney_adi}...")
    df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=drop_first)
    X = df_encoded.drop(columns=['diabetes']).values.astype(np.float32)
    y = df_encoded['diabetes'].values.astype(np.float32)
    input_size = X.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    if scaler_kullan:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    model = model_olustur(input_size, target_size=target_size, cikis_aktivasyon=cikis_akt, kayip=kayip)
    history = model.fit(
        X_train, y_train, epochs=epochs, batch_size=batch_size,
        validation_split=0.2, verbose=0
    )

    test_loss, _ = model.evaluate(X_test, y_test, verbose=0)
    tahmin = model.predict(X_test, verbose=0)
    y_olasilik = tahmin[:, 1] if target_size == 2 else tahmin.flatten()

    tn, fp, fn, tp, acc, prec, rec, spec, f1, auc = metrikleri_hesapla(y_test, y_olasilik)
    sonuclar.append({
        'Deney': deney_adi,
        'Oznitelik': input_size,
        'Parametre': model.count_params(),
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'Accuracy': round(acc, 4),
        'Precision': round(prec, 4),
        'Recall': round(rec, 4),
        'Specificity': round(spec, 4),
        'F1': round(f1, 4),
        'AUC': round(auc, 4),
        'Loss': round(float(test_loss), 4),
        'y_test': y_test,
        'y_olasilik': y_olasilik,
        'history': history.history
    })

# 0. Referans Model (Orijinal deep1.py)
deney_calistir("Baseline (deep1.py)")

# 1. Değişiklik: drop_first=False
deney_calistir("Deney 1: drop_first=False", drop_first=False)

# 2. Değişiklik: 5-Fold Stratified Cross Validation
print("Çalıştırılıyor: Deney 2: 5-Fold Stratified CV...")
df_encoded = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)
X_cv = df_encoded.drop(columns=['diabetes']).values.astype(np.float32)
y_cv = df_encoded['diabetes'].values.astype(np.float32)
input_size = X_cv.shape[1]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_listesi, tum_y, tum_olasilik, val_acc_list, val_loss_list = [], [], [], [], []

for fold_no, (tr_idx, te_idx) in enumerate(skf.split(X_cv, y_cv), 1):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_cv[tr_idx])
    X_te = scaler.transform(X_cv[te_idx])
    y_tr, y_te = y_cv[tr_idx], y_cv[te_idx]

    model = model_olustur(input_size)
    hist = model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=0)
    f_loss, _ = model.evaluate(X_te, y_te, verbose=0)
    f_prob = model.predict(X_te, verbose=0).flatten()

    tn, fp, fn, tp, acc, prec, rec, spec, f1, auc = metrikleri_hesapla(y_te, f_prob)
    fold_listesi.append({
        'Katman': f'Fold {fold_no}',
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'Accuracy': round(acc, 4), 'Precision': round(prec, 4),
        'Recall': round(rec, 4), 'Specificity': round(spec, 4),
        'F1': round(f1, 4), 'AUC': round(auc, 4), 'Loss': round(float(f_loss), 4)
    })
    tum_y.extend(y_te)
    tum_olasilik.extend(f_prob)
    val_acc_list.append(hist.history['val_accuracy'])
    val_loss_list.append(hist.history['val_loss'])

df_folds = pd.DataFrame(fold_listesi)
sonuclar.append({
    'Deney': 'Deney 2: 5-Fold Stratified CV',
    'Oznitelik': input_size,
    'Parametre': model.count_params(),
    'TN': int(round(df_folds['TN'].mean())),
    'FP': int(round(df_folds['FP'].mean())),
    'FN': int(round(df_folds['FN'].mean())),
    'TP': int(round(df_folds['TP'].mean())),
    'Accuracy': round(df_folds['Accuracy'].mean(), 4),
    'Precision': round(df_folds['Precision'].mean(), 4),
    'Recall': round(df_folds['Recall'].mean(), 4),
    'Specificity': round(df_folds['Specificity'].mean(), 4),
    'F1': round(df_folds['F1'].mean(), 4),
    'AUC': round(df_folds['AUC'].mean(), 4),
    'Loss': round(df_folds['Loss'].mean(), 4),
    'y_test': np.array(tum_y),
    'y_olasilik': np.array(tum_olasilik),
    'history': {'val_accuracy': np.mean(val_acc_list, axis=0), 'val_loss': np.mean(val_loss_list, axis=0)}
})

# 3. Değişiklik: StandardScaler Kaldırılması (No Scaler)
deney_calistir("Deney 3: No Scaler", scaler_kullan=False)

# 4. Değişiklik: Softmax (2 Nöronlu Doğru Kurulum ve 1 Nöronlu Hatalı Kurulum)
deney_calistir("Deney 4a: Softmax (2 Nöron)", target_size=2, cikis_akt='softmax', kayip='sparse_categorical_crossentropy')
deney_calistir("Deney 4b: Softmax (1 Nöron - Hatalı)", target_size=1, cikis_akt='softmax', kayip='binary_crossentropy')

# 5. Değişiklik: Kayıp Fonksiyonu MSE
deney_calistir("Deney 5: Loss=MSE", kayip='mse')

# Sonuç tablolarını kaydetme
sutunlar = ['Deney', 'Oznitelik', 'Parametre', 'TN', 'FP', 'FN', 'TP', 'Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC', 'Loss']
df_ozet = pd.DataFrame(sonuclar)[sutunlar]
df_ozet.to_csv('deney_sonuclari.csv', index=False)
df_folds.to_csv('fold_sonuclari.csv', index=False)
print(df_ozet.to_string(index=False))
