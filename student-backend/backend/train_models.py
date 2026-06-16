"""
Skripta za treniranje modela.
Pokreni ovo jednom prije pokretanja app.py!
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import joblib
import os

# reproducibilnost
np.random.seed(42)
tf.random.set_seed(42)

print("=== TRENIRANJE MODELA ===")
print()

# ucitavanje dataseta
df = pd.read_csv('data/student_habits_performance.csv')
print(f"Dataset ucitan: {df.shape[0]} redaka, {df.shape[1]} kolona")

# ciscenje - popuni null vrijednosti u parental_education_level
df['parental_education_level'] = df['parental_education_level'].fillna('Unknown')
print(f"Null vrijednosti popunjene.")

# kreiranje ciljne varijable za klasifikaciju iz exam_score
def kategorija(score):
    if score >= 75:
        return 'Visok'
    elif score >= 55:
        return 'Srednji'
    else:
        return 'Nizak'

df['performance_level'] = df['exam_score'].apply(kategorija)
print("Kategorije uspjeha:")
print(df['performance_level'].value_counts())

# definicija ulaznih znacajki
NUMERICKE = ['age', 'study_hours_per_day', 'social_media_hours',
             'netflix_hours', 'sleep_hours', 'attendance_percentage',
             'exercise_frequency', 'mental_health_rating']

KATEGORIJSKE = ['gender', 'part_time_job', 'diet_quality',
                'parental_education_level', 'internet_quality',
                'extracurricular_participation']

# encoding kategorijskih varijabli
print("\nKodiranje kategorijskih varijabli...")
encoders = {}
for k in KATEGORIJSKE:
    enc = LabelEncoder()
    df[k + '_enc'] = enc.fit_transform(df[k].astype(str))
    encoders[k] = enc
    print(f"  {k}: {list(enc.classes_)}")

# priprema matrica
ENC_KOLONE = [k + '_enc' for k in KATEGORIJSKE]
SVE_ZNACAJKE = NUMERICKE + ENC_KOLONE

X = df[SVE_ZNACAJKE].values
y_reg = df['exam_score'].values

label_enc = LabelEncoder()
y_clf = label_enc.fit_transform(df['performance_level'])
print(f"\nKlase za klasifikaciju: {list(label_enc.classes_)}")

# train/validation/test split - 70/15/15
print("\nDijeljenje podataka...")
X_train, X_ostalo, y_reg_train, y_reg_ostalo, y_clf_train, y_clf_ostalo = train_test_split(
    X, y_reg, y_clf, test_size=0.30, random_state=42, stratify=y_clf
)
X_val, X_test, y_reg_val, y_reg_test, y_clf_val, y_clf_test = train_test_split(
    X_ostalo, y_reg_ostalo, y_clf_ostalo, test_size=0.50, random_state=42, stratify=y_clf_ostalo
)
print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# skaliranje - fit SAMO na train skupu!
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# ================================================
# REGRESIJSKI MODEL
# ================================================
print("\n--- Treniranje regresijskog modela ---")

n_ulaza = X_train_s.shape[1]

reg_model = keras.Sequential([
    layers.Input(shape=(n_ulaza,)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
], name='reg_model')

reg_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=20, restore_best_weights=True
)

reg_history = reg_model.fit(
    X_train_s, y_reg_train,
    validation_data=(X_val_s, y_reg_val),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=0
)
print(f"  Zavrsilo u {len(reg_history.history['loss'])} epoha")

# evaluacija regresije
y_pred_reg = reg_model.predict(X_test_s, verbose=0).flatten()
mae = mean_absolute_error(y_reg_test, y_pred_reg)
mse = mean_squared_error(y_reg_test, y_pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_reg_test, y_pred_reg)

print(f"\nREGRESIJSKE METRIKE (test):")
print(f"  MAE:  {mae:.3f}")
print(f"  MSE:  {mse:.3f}")
print(f"  RMSE: {rmse:.3f}")
print(f"  R2:   {r2:.3f}")

# ================================================
# KLASIFIKACIJSKI MODEL
# ================================================
print("\n--- Treniranje klasifikacijskog modela ---")

n_klasa = len(label_enc.classes_)

clf_model = keras.Sequential([
    layers.Input(shape=(n_ulaza,)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(n_klasa, activation='softmax')
], name='clf_model')

clf_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

early_stop2 = callbacks.EarlyStopping(
    monitor='val_accuracy', patience=20, restore_best_weights=True, mode='max'
)

clf_history = clf_model.fit(
    X_train_s, y_clf_train,
    validation_data=(X_val_s, y_clf_val),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop2],
    verbose=0
)
print(f"  Zavrsilo u {len(clf_history.history['loss'])} epoha")

# evaluacija klasifikacije
y_pred_clf = np.argmax(clf_model.predict(X_test_s, verbose=0), axis=1)
acc = accuracy_score(y_clf_test, y_pred_clf)
prec = precision_score(y_clf_test, y_pred_clf, average='weighted')
rec = recall_score(y_clf_test, y_pred_clf, average='weighted')
f1 = f1_score(y_clf_test, y_pred_clf, average='weighted')
cm = confusion_matrix(y_clf_test, y_pred_clf)

print(f"\nKLASIFIKACIJSKE METRIKE (test):")
print(f"  Accuracy:  {acc:.3f}")
print(f"  Precision: {prec:.3f}")
print(f"  Recall:    {rec:.3f}")
print(f"  F1:        {f1:.3f}")

# ================================================
# SPREMANJE
# ================================================
print("\nSpremam modele i artefakte...")
os.makedirs('models', exist_ok=True)

reg_model.save('models/reg_model.h5')
clf_model.save('models/clf_model.h5')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(encoders, 'models/encoders.pkl')
joblib.dump(label_enc, 'models/label_enc.pkl')

print("Sve spremljeno!")
print("  models/reg_model.h5")
print("  models/clf_model.h5")
print("  models/scaler.pkl")
print("  models/encoders.pkl")
print("  models/label_enc.pkl")
print()
print("Gotovo! Sada pokreni: python app.py")
