# House Price Prediction System

End-to-end **regression** web app: predict house prices (or any numeric target) from tabular features using **scikit-learn** and a **Streamlit** UI with **Plotly** charts.

**Stack:** Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly  

**Models:** Linear Regression (LR) · Decision Tree (DT) · Random Forest (RF)

---

## Features

| Feature | Description |
|--------|-------------|
| **Offline training** | `python src/train_model.py` → cleans data, trains 3 models, saves `models/model.pkl` |
| **In-app CSV upload** | Upload any CSV, pick **target** + **feature columns** (feature extraction), assign numeric/categorical or **auto-detect**, train with adjustable **train/test split** |
| **Metrics** | Test-set **R²**, **MSE**, **RMSE**, **MAE** + short explanation of model capacity |
| **UI** | Dark mode, prediction card, price vs area (default schema), feature importance, distribution charts |
| **Sample data** | If `data/dataset.csv` is missing, it is **auto-generated** so the project runs immediately |

---

## Requirements

- **Python 3.10+** (tested on 3.11)
- Dependencies in `requirements.txt`

---

## Quick start

```bash
# Clone or copy the project, then:
cd house-price-prediction

# Windows PowerShell: use hyphenated folder name (not house_price_prediction)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
python src/train_model.py
streamlit run app/app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Project layout

```
house-price-prediction/
├── app/
│   └── app.py                 # Streamlit UI
├── data/
│   └── dataset.csv            # Training data (created if missing)
├── models/
│   ├── .gitkeep               # Keeps folder in git when .pkl is ignored
│   └── model.pkl              # Trained pipelines (generated — see .gitignore)
├── src/
│   ├── data_preprocessing.py  # Cleaning, IQR, preprocessors (fixed + dynamic)
│   ├── train_model.py         # train_and_save, train_from_dataframe
│   └── predict.py             # Load artifact, predict, feature importance
├── requirements.txt
├── README.md                  # This file
├── PROJECT_COMPLETE_GUIDE.md  # Full technical guide
└── .gitignore
```

---

## Training (command line)

```bash
python src/train_model.py
```

1. Ensures `data/dataset.csv` exists (synthetic sample if needed)  
2. Cleans data (missing values, duplicates, invalid rows, IQR on numeric features)  
3. Trains **LR**, **DT**, **RF** with preprocessing pipelines  
4. Prints comparison (**R²**, **MSE**, **RMSE**, **MAE**)  
5. Saves **all three** fitted pipelines + metadata to **`models/model.pkl`**

---

## Streamlit app

```bash
streamlit run app/app.py
```

### Built-in model (`models/model.pkl`)

- If `model.pkl` exists, the app loads it by default.  
- Default dataset schema: features `area_sqft`, `bedrooms`, `bathrooms`, `location` → target `price`.

### Upload CSV inside the app

1. Open **“Upload CSV, select features, train & score (train/test split)”**.  
2. Choose **target** column and **feature** columns (all other columns are ignored).  
3. Split features into **Numeric** (scaled) and **Categorical** (one-hot), or use **Auto-detect**.  
4. Set **test fraction** (e.g. 20%).  
5. Click **Train** → session model is used for predictions until you **Clear session model** in the sidebar.

### Sidebar

- **Dark mode** · **Model** (LR / DT / RF) · **Plot theme**  
- If your trained features match the default house schema, you get the original sliders/dropdowns; otherwise inputs are **generated** from your feature list.

---

## Documentation

| File | Purpose |
|------|---------|
| **README.md** | Overview, install, run, layout |
| **PROJECT_COMPLETE_GUIDE.md** | Dataset spec, formulas, workflow, every module, algorithms, artifact schema, metrics, roadmap |

---

## Git

This repo includes a **`.gitignore`** suited for Python, virtualenvs, `__pycache__`, local secrets, and **`models/*.pkl`** (regenerate with `train_model.py`).  

`models/.gitkeep` keeps the `models/` directory in version control when no pickle is committed.

```bash
git init
git add .
git commit -m "Initial commit"
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Cannot find path ... house_price_prediction` | Folder is **`house-price-prediction`** (hyphens). |
| App says no model | Run `python src/train_model.py` **or** train from the **Upload CSV** expander. |
| Streamlit slider / widget warnings | The app snaps **Area** to `step=10` and validates min/max; refresh after updating data. |

---

## License

Use and modify freely for learning and portfolios. Add a license file if you redistribute.
