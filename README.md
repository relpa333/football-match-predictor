# football-match-predictor

Machine learning pipeline for club football match prediction using historical match data (2000-2025) from Hugging Face (`jason1966/adamgbor_club-football-match-data-2000-2025`).

## What is in here

- `mac_tahmin_egitimi.py`: Downloads `Matches.csv` via `hf_hub_download` and reads it with `pandas.read_csv`, builds rolling 5-match team features (shots, shots on target, shot accuracy, etc.), and trains gradient-boosted models.
- `mac_tahmin_colab.ipynb`: Notebook version for running training on Google Colab.
- `calistir.ps1`: Windows PowerShell helper that creates `.venv`, installs `requirements.txt`, and launches training.
- `requirements.txt`: `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `optuna`, `datasets`, `joblib`.

## Why `hf_hub_download` instead of `load_dataset`

In the raw CSV (230,557 rows, 48 columns), the match time column starts empty and only contains strings like `19:30:00` later in the file (past row 70,000). Hugging Face `datasets`/PyArrow inferred it as `double` and crashed during cast. Loading through `hf_hub_download` + `pandas.read_csv` avoids that issue.

## Running locally (Windows PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\calistir.ps1
```

After the first setup, run training directly using the existing venv:

```powershell
.\.venv\Scripts\python.exe .\mac_tahmin_egitimi.py
```

## Notes

- Datasets (`*.csv`, `*.parquet`), trained model artifacts (`*.pkl`, `*.joblib`), `.venv/`, and `catboost_info/` are gitignored.
- No live betting integration; this is an offline modeling experiment.