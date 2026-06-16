# Student Projekt - Backend

## Pokretanje

### 1. Kreiraj virtualno okruženje i instaliraj pakete
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux

pip install -r requirements.txt
```

### 2. Treniraj modele (obavezno prvi put!)
```bash
python train_models.py
```

### 3. Pokreni Flask server
```bash
python app.py
```
Server radi na: http://localhost:5000

### 4. Otvori Jupyter notebook
```bash
jupyter notebook notebook.ipynb
```

## API rute
- GET  `/api/info`                    - informacije o datasetu
- GET  `/api/grafovi`                 - podaci za grafikone
- POST `/api/predikcija/regresija`    - predikcija ocjene
- POST `/api/predikcija/klasifikacija`- predikcija razine uspjeha

## Struktura
```
backend/
├── app.py
├── train_models.py
├── requirements.txt
├── notebook.ipynb
├── data/
│   └── student_habits_performance.csv
└── models/
    ├── reg_model.h5
    ├── clf_model.h5
    ├── scaler.pkl
    ├── encoders.pkl
    └── label_enc.pkl
```
