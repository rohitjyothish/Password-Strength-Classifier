# Password Strength Classifier (Simple README)

## 1. What is this project?
This project predicts whether a password is **Weak**, **Medium**, or **Strong**. It combines:
- Character‑level deep learning (LSTM / BiLSTM / CNN)
- Security features (entropy, dictionary match, leaked list)
- A Streamlit UI with improvement suggestions

## 2. Technologies Used (matches requirements)
- **Python**
- **TensorFlow / Keras** → LSTM, BiLSTM, CNN
- **Scikit‑learn** → Random Forest / optional XGBoost baseline
- **NLTK** → word similarity (Jaro‑Winkler)
- **Streamlit** → user interface
- **Pillow** → used by the PDF presentation builder script

## 3. Dataset
- **Kaggle Password Strength Dataset** (primary target)
- **RockYou (ethically filtered)** can be used instead

Expected CSV format:
- `password`
- `strength` (0/1/2 or weak/medium/strong)

Files in this repo:
- `data/raw/password_strength.csv` (downloaded source)
- `data/processed/password_strength_clean.csv` (cleaned, comma‑safe)
- `data/sample_passwords.csv` (tiny demo sample)

## 4. How the model works (simple)
1. **Character Sequence**: Password → sequence of characters
2. **Deep Model**: LSTM / BiLSTM / CNN learns patterns
3. **Security Features**: length, digits, symbols, entropy, leaked check, dictionary similarity
4. **Prediction**: Weak / Medium / Strong
5. **Suggestions**: If weak/medium, tips are shown to improve
6. **Override Rule**: If leaked/dictionary match is high → force **weak**

## 5. How to run
### Train the deep model (full dataset)
```bash
python3 -m src.train_dl --data data/processed/password_strength_clean.csv --model bilstm --epochs 3 --batch-size 128
```

### Train with the tiny sample (fast demo)
```bash
python3 -m src.train_dl --data data/sample_passwords.csv --model bilstm --epochs 5
```

### Train the baseline model (RF / XGBoost)
```bash
python3 -m src.train_sklearn --data data/processed/password_strength_clean.csv --model rf
# For XGBoost (if installed)
python3 -m src.train_sklearn --data data/processed/password_strength_clean.csv --model xgb
```

### Start the UI
```bash
streamlit run app.py
```

### Predict from CLI
```bash
python3 -m src.predict --password "password" --model-type dl --suggest
```

### One‑click scripts
- Linux/Mac: `./run.sh`
- Windows: `run_windows.bat`

## 6. Files to know
- `app.py` → Streamlit UI
- `src/train_dl.py` → train LSTM/BiLSTM/CNN
- `src/train_sklearn.py` → Random Forest / XGBoost baseline
- `src/features.py` → feature extraction + NLTK similarity + override
- `src/suggestions.py` → password improvement tips
- `src/predict.py` → CLI prediction
- `scripts/prepare_dataset.py` → cleans CSV with commas
- `scripts/build_presentation.py` → builds presentation PDF

## 7. Sample Results
- `password` → Weak
- `L0ng#Phrase*With$Mix3dCase` → Strong

## 8. Ethics Note
This project is for education/research. Do not use leaked data without permission.
