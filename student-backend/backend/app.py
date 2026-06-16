from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os

app = Flask(__name__)
CORS(app)

# ucitavanje modela i artefakata
print("Ucitavam modele...")

try:
    reg_model = tf.keras.models.load_model('models/reg_model.h5')
    clf_model = tf.keras.models.load_model('models/clf_model.h5')
    scaler = joblib.load('models/scaler.pkl')
    encoders = joblib.load('models/encoders.pkl')
    label_enc = joblib.load('models/label_enc.pkl')
    print("Modeli ucitani!")
except Exception as e:
    print("GRESKA - nisi pokrenuo train_models.py!")
    print(e)
    reg_model = None
    clf_model = None
    scaler = None
    encoders = None
    label_enc = None

# ucitavanje dataseta
try:
    df = pd.read_csv('data/student_habits_performance.csv')
    print("Dataset ucitan, redaka:", len(df))
except:
    df = None
    print("Ne mogu ucitati dataset!")

# iste kolone kao u notebooku - REDOSLIJED MORA BITI ISTI
NUMERICKE = ['age', 'study_hours_per_day', 'social_media_hours',
             'netflix_hours', 'sleep_hours', 'attendance_percentage',
             'exercise_frequency', 'mental_health_rating']

KATEGORIJSKE = ['gender', 'part_time_job', 'diet_quality',
                'parental_education_level', 'internet_quality',
                'extracurricular_participation']

SVE_KOLONE = NUMERICKE + KATEGORIJSKE


def provjeri_ulaz(podaci):
    # provjera jesu li sva polja tu
    greske = []

    for k in SVE_KOLONE:
        if k not in podaci:
            greske.append(f"Nedostaje polje: {k}")

    if greske:
        return greske

    # provjera numeričkih
    try:
        age = float(podaci['age'])
        if age < 16 or age > 40:
            greske.append("Dob mora biti između 16 i 40")
    except:
        greske.append("Dob mora biti broj")

    try:
        study = float(podaci['study_hours_per_day'])
        if study < 0 or study > 24:
            greske.append("Sati ucenja moraju biti 0-24")
    except:
        greske.append("Sati ucenja moraju biti broj")

    try:
        social = float(podaci['social_media_hours'])
        if social < 0 or social > 24:
            greske.append("Sati drustvenih mreza moraju biti 0-24")
    except:
        greske.append("Sati drustvenih mreza moraju biti broj")

    try:
        netflix = float(podaci['netflix_hours'])
        if netflix < 0 or netflix > 24:
            greske.append("Sati netflixa moraju biti 0-24")
    except:
        greske.append("Sati netflixa moraju biti broj")

    try:
        sleep = float(podaci['sleep_hours'])
        if sleep < 0 or sleep > 24:
            greske.append("Sati spavanja moraju biti 0-24")
    except:
        greske.append("Sati spavanja moraju biti broj")

    # provjera da ukupni sati ne prelaze 24h
    if not greske:
        ukupno = float(podaci['study_hours_per_day']) + float(podaci['social_media_hours']) + \
                 float(podaci['netflix_hours']) + float(podaci['sleep_hours'])
        if ukupno > 24:
            greske.append(f"Ukupni sati (ucenje + drustvene mreze + netflix + spavanje) ne mogu biti veci od 24h! Trenutno: {round(ukupno, 1)}h")

    try:
        att = float(podaci['attendance_percentage'])
        if att < 0 or att > 100:
            greske.append("Pohađanje mora biti 0-100%")
    except:
        greske.append("Pohađanje mora biti broj")

    try:
        ex = float(podaci['exercise_frequency'])
        if ex < 0 or ex > 7:
            greske.append("Tjelovježba mora biti 0-7 dana tjedno")
    except:
        greske.append("Tjelovježba mora biti broj")

    try:
        mh = float(podaci['mental_health_rating'])
        if mh < 1 or mh > 10:
            greske.append("Mentalno zdravlje mora biti 1-10")
    except:
        greske.append("Mentalno zdravlje mora biti broj")

    return greske


def pripremi_ulaz(podaci):
    # isti preprocessing kao u notebooku!
    red = []

    # numeričke kolone
    for k in NUMERICKE:
        red.append(float(podaci[k]))

    # kategorijske kolone - koristimo iste encodere iz notebooka
    for k in KATEGORIJSKE:
        enc = encoders[k]
        vrijednost = podaci[k]
        # ako vrijednost nije u encoderu, uzmi prvu poznatu vrijednost
        if vrijednost not in enc.classes_:
            vrijednost = enc.classes_[0]
        kodirano = enc.transform([vrijednost])[0]
        red.append(float(kodirano))

    return np.array([red])


@app.route('/api/info', methods=['GET'])
def info_dataset():
    if df is None:
        return jsonify({'greska': 'Dataset nije dostupan'}), 500

    # distribucija razine uspjeha
    dist = df['performance_level'].value_counts().to_dict() if 'performance_level' in df.columns else {}

    # ako nema performance_level u datasetu, izracunaj ga
    df2 = df.copy()
    df2['perf'] = df2['exam_score'].apply(lambda s: 'Visok' if s >= 75 else ('Srednji' if s >= 55 else 'Nizak'))
    dist_perf = df2['perf'].value_counts().to_dict()

    odgovor = {
        'naziv': 'Student Habits & Performance Dataset',
        'opis': 'Podaci o navikama i akademskim rezultatima 1000 studenata',
        'broj_redaka': int(len(df)),
        'broj_kolona': int(len(df.columns)),
        'ciljna_reg': 'exam_score (rezultat ispita, 0-100)',
        'ciljna_clf': 'performance_level (Nizak/Srednji/Visok)',
        'kolone': [
            {'ime': 'study_hours_per_day', 'opis': 'Sati učenja dnevno', 'tip': 'Numerički'},
            {'ime': 'social_media_hours', 'opis': 'Sati na društvenim mrežama', 'tip': 'Numerički'},
            {'ime': 'netflix_hours', 'opis': 'Sati gledanja sadržaja (Netflix i sl.)', 'tip': 'Numerički'},
            {'ime': 'sleep_hours', 'opis': 'Sati spavanja', 'tip': 'Numerički'},
            {'ime': 'attendance_percentage', 'opis': 'Postotak pohađanja nastave', 'tip': 'Numerički'},
            {'ime': 'exercise_frequency', 'opis': 'Broj dana tjelovježbe tjedno (0-6)', 'tip': 'Numerički'},
            {'ime': 'mental_health_rating', 'opis': 'Ocjena mentalnog zdravlja (1-10)', 'tip': 'Numerički'},
            {'ime': 'gender', 'opis': 'Spol studenta', 'tip': 'Kategorijski'},
            {'ime': 'diet_quality', 'opis': 'Kvaliteta prehrane (Poor/Fair/Good)', 'tip': 'Kategorijski'},
            {'ime': 'part_time_job', 'opis': 'Radi li student honorarno', 'tip': 'Kategorijski'},
            {'ime': 'internet_quality', 'opis': 'Kvaliteta interneta', 'tip': 'Kategorijski'},
            {'ime': 'exam_score', 'opis': 'Rezultat ispita (0-100) - CILJNA za regresiju', 'tip': 'Numerički'},
        ],
        'statistike': {
            'exam_score': {
                'min': round(float(df['exam_score'].min()), 2),
                'max': round(float(df['exam_score'].max()), 2),
                'prosjek': round(float(df['exam_score'].mean()), 2),
                'std': round(float(df['exam_score'].std()), 2),
            },
            'study_hours': {
                'min': round(float(df['study_hours_per_day'].min()), 2),
                'max': round(float(df['study_hours_per_day'].max()), 2),
                'prosjek': round(float(df['study_hours_per_day'].mean()), 2),
            },
            'sleep_hours': {
                'min': round(float(df['sleep_hours'].min()), 2),
                'max': round(float(df['sleep_hours'].max()), 2),
                'prosjek': round(float(df['sleep_hours'].mean()), 2),
            }
        },
        'distribucija_uspjeha': dist_perf,
        'null_vrijednosti': int(df.isnull().sum().sum()),
    }
    return jsonify(odgovor)


@app.route('/api/grafovi', methods=['GET'])
def podaci_za_grafove():
    if df is None:
        return jsonify({'greska': 'Dataset nije dostupan'}), 500

    # scatter: study_hours vs exam_score (200 uzoraka)
    uzorak = df.sample(n=200, random_state=42)
    scatter_study = [
        {'x': round(float(r['study_hours_per_day']), 2), 'y': round(float(r['exam_score']), 2)}
        for _, r in uzorak.iterrows()
    ]

    scatter_sleep = [
        {'x': round(float(r['sleep_hours']), 2), 'y': round(float(r['exam_score']), 2)}
        for _, r in uzorak.iterrows()
    ]

    # distribucija ocjena u "kantama"
    kantice = {}
    for i in range(10, 110, 10):
        oznaka = f"{i-10}-{i}"
        broj = int(((df['exam_score'] >= i-10) & (df['exam_score'] < i)).sum())
        kantice[oznaka] = broj

    # kategorije uspjeha
    df2 = df.copy()
    df2['perf'] = df2['exam_score'].apply(lambda s: 'Visok' if s >= 75 else ('Srednji' if s >= 55 else 'Nizak'))
    perf_dist = df2['perf'].value_counts().to_dict()

    # prosjek ocjena po spolu
    prosjek_spol = df.groupby('gender')['exam_score'].mean().round(2).to_dict()

    # prosjek po prehrani
    prosjek_prehrana = df.groupby('diet_quality')['exam_score'].mean().round(2).to_dict()

    return jsonify({
        'scatter_study_score': scatter_study,
        'scatter_sleep_score': scatter_sleep,
        'distribucija_ocjena': kantice,
        'distribucija_uspjeha': perf_dist,
        'prosjek_po_spolu': prosjek_spol,
        'prosjek_po_prehrani': prosjek_prehrana,
    })


@app.route('/api/predikcija/regresija', methods=['POST'])
def predikcija_regresija():
    if reg_model is None:
        return jsonify({'greska': 'Model nije ucitan. Pokreni train_models.py!'}), 503

    podaci = request.get_json()
    if not podaci:
        return jsonify({'greska': 'Nisi poslao JSON podatke'}), 400

    greske = provjeri_ulaz(podaci)
    if greske:
        return jsonify({'greska': 'Neispravni podaci', 'detalji': greske}), 422

    x = pripremi_ulaz(podaci)
    x_skalirano = scaler.transform(x)

    # predikcija
    predikcija = float(reg_model.predict(x_skalirano, verbose=0)[0][0])
    predikcija = max(0.0, min(100.0, predikcija))  # ogranici na 0-100

    if predikcija >= 90:
        opis = "Odličan rezultat!"
    elif predikcija >= 75:
        opis = "Dobar rezultat"
    elif predikcija >= 55:
        opis = "Prosječan rezultat"
    else:
        opis = "Ispod prosjeka"

    return jsonify({
        'predikcija_ocjene': round(predikcija, 1),
        'opis': opis,
        'napomena': 'Rezultat je procjena na ljestvici 0-100'
    })


@app.route('/api/predikcija/klasifikacija', methods=['POST'])
def predikcija_klasifikacija():
    if clf_model is None:
        return jsonify({'greska': 'Model nije ucitan. Pokreni train_models.py!'}), 503

    podaci = request.get_json()
    if not podaci:
        return jsonify({'greska': 'Nisi poslao JSON podatke'}), 400

    greske = provjeri_ulaz(podaci)
    if greske:
        return jsonify({'greska': 'Neispravni podaci', 'detalji': greske}), 422

    x = pripremi_ulaz(podaci)
    x_skalirano = scaler.transform(x)

    # predikcija vjerovatnosti
    vjerovatnosti = clf_model.predict(x_skalirano, verbose=0)[0]
    klasa_idx = int(np.argmax(vjerovatnosti))
    klasa = label_enc.inverse_transform([klasa_idx])[0]

    # sve klase s vjerovatnoscima
    sve_klase = {}
    for i, k in enumerate(label_enc.classes_):
        sve_klase[k] = round(float(vjerovatnosti[i]) * 100, 1)

    savjeti = {
        'Nizak': 'Preporučujemo povećati sate učenja i pohađanje nastave.',
        'Srednji': 'Na dobrom ste putu! Malo više fokusa na učenje može poboljšati rezultate.',
        'Visok': 'Odlično! Nastavite s ovim navikama.'
    }

    return jsonify({
        'razina_uspjeha': klasa,
        'povjerenje_posto': round(float(np.max(vjerovatnosti)) * 100, 1),
        'sve_vjerovatnosti': sve_klase,
        'savjet': savjeti.get(klasa, '')
    })


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'radi',
        'modeli_ok': reg_model is not None and clf_model is not None
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
