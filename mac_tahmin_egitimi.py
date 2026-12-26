"""
Gelişmiş Yüksek Hacimli Futbol Tahmin Sistemi (1X2 + 2.5 Üst/Alt + KG Var)
---------------------------------------------------------------------------
Özellikler:
  - ~475.000+ maçlık Club Football Match Data (2000-2025/26, 42 lig)
  - Sıfır veri sızıntısı (leakage-free) vektörel özellik mühendisliği:
      * Genel + Ev/Deplasman özelinde kayan ortalamalar ve EMA
      * Elo farkı, form farkı, dinlenme günü, şut/gol verimliliği
      * Bahis oranlarından marjdan arındırılmış (vig-free) piyasa olasılıkları
  - Optuna ile otomatik LightGBM hiperparametre optimizasyonu
  - 3'lü Ensemble Stacking (LightGBM + XGBoost + CatBoost) + Olasılık Kalibrasyonu
  - 3 Hedef: Maç Sonucu (1X2), 2.5 Üst/Alt, Karşılıklı Gol (KG Var)
  - Test setinde RPS, Log-Loss, ROC-AUC ve Value-Bet ROI simülasyonu

Kurulum (Colab / Yerel):
    pip install pandas numpy scikit-learn lightgbm xgboost catboost optuna datasets joblib
"""

# %% [1] Kütüphaneler ve Yapılandırma
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

import lightgbm as lgb
import xgboost as xgb

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
OPTUNA_TRIALS = 25  # 0 yapılırsa Optuna atlanır, hızlı mod çalışır
ARTIFACT_DIR = Path("model_artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


# %% [2] Yüksek Hacimli Veri Yükleme (~475.000 Maç)
def load_high_volume_dataset(local_csv_path: str | None = None) -> pd.DataFrame:
    if local_csv_path and os.path.exists(local_csv_path):
        print(f"Yerel dosyadan yükleniyor: {local_csv_path}")
        df = pd.read_csv(local_csv_path, low_memory=False)
    else:
        from huggingface_hub import hf_hub_download

        print("Hugging Face'den ~475.000 maçlık veri seti indiriliyor...")
        csv_path = hf_hub_download(
            repo_id="jason1966/adamgbor_club-football-match-data-2000-2025",
            filename="Matches.csv",
            repo_type="dataset",
        )
        df = pd.read_csv(csv_path, low_memory=False)

    print(f"Toplam ham maç sayısı: {len(df):,} | Sütun sayısı: {df.shape[1]}")
    return df


# %% [3] Sızıntısız & Vektörel Özellik Mühendisliği
def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df["MatchDate"] = pd.to_datetime(df["MatchDate"], errors="coerce")
    df["FTHome"] = pd.to_numeric(df.get("FTHome"), errors="coerce")
    df["FTAway"] = pd.to_numeric(df.get("FTAway"), errors="coerce")

    df = df.dropna(subset=["MatchDate", "HomeTeam", "AwayTeam", "FTResult", "FTHome", "FTAway"])
    df = df[df["FTResult"].isin(["H", "D", "A"])].sort_values("MatchDate").reset_index(drop=True)

    # 3 Tahmin Hedefi
    df["target_1x2"] = df["FTResult"].map({"H": 0, "D": 1, "A": 2})
    df["target_over25"] = ((df["FTHome"] + df["FTAway"]) > 2.5).astype(int)
    df["target_btts"] = ((df["FTHome"] > 0) & (df["FTAway"] > 0)).astype(int)

    # Uzun format: her takımın geçmiş maç serisi
    home_records = pd.DataFrame({
        "match_idx": df.index,
        "MatchDate": df["MatchDate"],
        "Team": df["HomeTeam"],
        "is_home": 1,
        "goals_for": df["FTHome"],
        "goals_against": df["FTAway"],
        "shots_for": pd.to_numeric(df.get("HomeShots"), errors="coerce"),
        "shots_target": pd.to_numeric(df.get("HomeTarget"), errors="coerce"),
        "corners": pd.to_numeric(df.get("HomeCorners"), errors="coerce"),
        "points": np.where(df["FTResult"] == "H", 3, np.where(df["FTResult"] == "D", 1, 0)),
        "over25": df["target_over25"],
        "btts": df["target_btts"],
    })

    away_records = pd.DataFrame({
        "match_idx": df.index,
        "MatchDate": df["MatchDate"],
        "Team": df["AwayTeam"],
        "is_home": 0,
        "goals_for": df["FTAway"],
        "goals_against": df["FTHome"],
        "shots_for": pd.to_numeric(df.get("AwayShots"), errors="coerce"),
        "shots_target": pd.to_numeric(df.get("AwayTarget"), errors="coerce"),
        "corners": pd.to_numeric(df.get("AwayCorners"), errors="coerce"),
        "points": np.where(df["FTResult"] == "A", 3, np.where(df["FTResult"] == "D", 1, 0)),
        "over25": df["target_over25"],
        "btts": df["target_btts"],
    })

    team_df = pd.concat([home_records, away_records], ignore_index=True)
    team_df = team_df.sort_values(["Team", "MatchDate", "match_idx"]).reset_index(drop=True)

    # Dinlenme günü
    team_df["rest_days"] = (
        team_df.groupby("Team")["MatchDate"].diff().dt.days.clip(0, 30).fillna(7)
    )

    # Genel kayan ortalamalar + EMA (shift(1) ile sıfır sızıntı)
    stat_cols = [
        "goals_for", "goals_against", "shots_for",
        "shots_target", "corners", "points", "over25", "btts",
    ]
    for window in (5, 10):
        rolled = (
            team_df.groupby("Team")[stat_cols]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        )
        rolled.columns = [f"{c}_roll{window}" for c in stat_cols]
        team_df = pd.concat([team_df, rolled], axis=1)

    ema_cols = ["goals_for", "goals_against", "points"]
    ema = (
        team_df.groupby("Team")[ema_cols]
        .transform(lambda s: s.shift(1).ewm(span=5, min_periods=1).mean())
    )
    ema.columns = [f"{c}_ema5" for c in ema_cols]
    team_df = pd.concat([team_df, ema], axis=1)

    # Ev/Deplasman özelinde son 5 maç formu (takımın sadece iç saha veya sadece dış saha performansı)
    venue_cols = ["goals_for", "goals_against", "points"]
    venue_rolled = (
        team_df.groupby(["Team", "is_home"])[venue_cols]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    )
    venue_rolled.columns = [f"{c}_venue_roll5" for c in venue_cols]
    team_df = pd.concat([team_df, venue_rolled], axis=1)

    # Ev sahibi ve deplasman özelliklerini ana tabloya birleştir
    feat_names = [
        c for c in team_df.columns
        if ("_roll" in c or "_ema" in c or c == "rest_days")
    ]
    home_feats = team_df[team_df["is_home"] == 1].set_index("match_idx")[feat_names]
    home_feats.columns = [f"home_{c}" for c in home_feats.columns]

    away_feats = team_df[team_df["is_home"] == 0].set_index("match_idx")[feat_names]
    away_feats.columns = [f"away_{c}" for c in away_feats.columns]

    df = df.join(home_feats).join(away_feats)

    # Elo, Form ve Etkileşim Özellikleri
    for col in ["HomeElo", "AwayElo", "Form3Home", "Form5Home", "Form3Away", "Form5Away"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if {"HomeElo", "AwayElo"}.issubset(df.columns):
        df["elo_diff"] = df["HomeElo"] - df["AwayElo"]
        df["elo_sum"] = df["HomeElo"] + df["AwayElo"]
        df["elo_expected_home"] = 1.0 / (1.0 + 10.0 ** (-df["elo_diff"] / 400.0))
    if {"Form5Home", "Form5Away"}.issubset(df.columns):
        df["form5_diff"] = df["Form5Home"] - df["Form5Away"]
    if {"Form3Home", "Form3Away"}.issubset(df.columns):
        df["form3_diff"] = df["Form3Home"] - df["Form3Away"]

    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]
    df["goal_diff_roll5"] = (df["home_goals_for_roll5"] - df["home_goals_against_roll5"]) - (
        df["away_goals_for_roll5"] - df["away_goals_against_roll5"]
    )
    df["expected_total_goals"] = (
        df["home_goals_for_ema5"] + df["away_goals_against_roll5"]
        + df["away_goals_for_ema5"] + df["home_goals_against_roll5"]
    ) / 2.0
    df["points_diff_roll10"] = df["home_points_roll10"] - df["away_points_roll10"]
    df["home_shot_acc_roll5"] = df["home_shots_target_roll5"] / (df["home_shots_for_roll5"] + 1e-5)
    df["away_shot_acc_roll5"] = df["away_shots_target_roll5"] / (df["away_shots_for_roll5"] + 1e-5)

    # Piyasa oranlarından vig-free olasılıklar
    if {"OddHome", "OddDraw", "OddAway"}.issubset(df.columns):
        for c in ["OddHome", "OddDraw", "OddAway"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        inv_sum = (1.0 / df["OddHome"]) + (1.0 / df["OddDraw"]) + (1.0 / df["OddAway"])
        df["mkt_prob_home"] = (1.0 / df["OddHome"]) / inv_sum
        df["mkt_prob_draw"] = (1.0 / df["OddDraw"]) / inv_sum
        df["mkt_prob_away"] = (1.0 / df["OddAway"]) / inv_sum

    if {"Over25", "Under25"}.issubset(df.columns):
        for c in ["Over25", "Under25"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        inv_ou = (1.0 / df["Over25"]) + (1.0 / df["Under25"])
        df["mkt_prob_over25"] = (1.0 / df["Over25"]) / inv_ou

    if "Division" in df.columns:
        df["division_code"] = df["Division"].astype("category").cat.codes

    exclude = {
        "MatchDate", "MatchTime", "HomeTeam", "AwayTeam", "Division",
        "FTHome", "FTAway", "FTResult", "HTHome", "HTAway", "HTResult",
        "HomeShots", "AwayShots", "HomeTarget", "AwayTarget",
        "HomeFouls", "AwayFouls", "HomeCorners", "AwayCorners",
        "HomeYellow", "AwayYellow", "HomeRed", "AwayRed",
        "target_1x2", "target_over25", "target_btts",
        "OddHome", "OddDraw", "OddAway", "MaxHome", "MaxDraw", "MaxAway",
        "Over25", "Under25", "MaxOver25", "MaxUnder25", "HandiSize", "HandiHome", "HandiAway",
    }
    feature_cols = [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]
    print(f"Üretilen sızıntısız özellik sayısı: {len(feature_cols)}")
    return df, feature_cols


# %% [4] Metrikler ve Value-Bet ROI Simülasyonu
def ranked_probability_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_onehot = np.eye(3)[y_true]
    cum_prob = np.cumsum(y_prob, axis=1)
    cum_true = np.cumsum(y_onehot, axis=1)
    return float(np.mean(np.sum((cum_prob[:, :2] - cum_true[:, :2]) ** 2, axis=1) / 2.0))


def simulate_value_roi(
    test_df: pd.DataFrame, probs: np.ndarray, edge_threshold: float = 0.05
) -> None:
    """Model olasılığı piyasa oranından belirli bir marj kadar yüksekse flat-stake ROI hesaplar."""
    if not {"OddHome", "OddDraw", "OddAway"}.issubset(test_df.columns):
        return

    odds = test_df[["OddHome", "OddDraw", "OddAway"]].values
    y_true = test_df["target_1x2"].values
    valid = np.all(np.isfinite(odds) & (odds > 1.01), axis=1)
    if valid.sum() == 0:
        return

    probs_v, odds_v, y_v = probs[valid], odds[valid], y_true[valid]
    expected_val = probs_v * odds_v - 1.0
    best_side = np.argmax(expected_val, axis=1)
    best_ev = expected_val[np.arange(len(probs_v)), best_side]

    bet_mask = best_ev > edge_threshold
    if bet_mask.sum() == 0:
        print(f"Value-Bet (EV > {edge_threshold:.0%}): Eşleşen maç bulunamadı.")
        return

    won = (best_side[bet_mask] == y_v[bet_mask])
    returns = np.where(won, odds_v[bet_mask, best_side[bet_mask]] - 1.0, -1.0)
    roi = returns.mean() * 100.0
    print(
        f"Value-Bet Simülasyonu (EV > {edge_threshold:.0%}) -> "
        f"Maç: {bet_mask.sum():,} | Kazanma: {won.mean():.1%} | Net ROI: {roi:+.2f}%"
    )


# %% [5] Optuna ile LightGBM Hiperparametre Optimizasyonu
def tune_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    is_multiclass: bool,
    n_trials: int = OPTUNA_TRIALS,
) -> dict:
    base_params = {
        "objective": "multiclass" if is_multiclass else "binary",
        "n_estimators": 2000,
        "learning_rate": 0.025,
        "num_leaves": 63,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    if is_multiclass:
        base_params["num_class"] = 3

    if not HAS_OPTUNA or n_trials <= 0:
        return base_params

    print(f"Optuna ile {n_trials} denemelik hiperparametre araması başlıyor...")

    def objective(trial: "optuna.Trial") -> float:
        params = {
            **base_params,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        probs = model.predict_proba(X_val)
        return log_loss(y_val, probs)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Optuna En İyi Doğrulama Log-Loss: {study.best_value:.4f}")
    return {**base_params, **study.best_params}


# %% [6] Tek Bir Hedef İçin 3'lü Ensemble + Kalibrasyon Eğitimi
def fit_target_ensemble(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    target_name: str,
    is_multiclass: bool = False,
    tune_trials: int = OPTUNA_TRIALS,
) -> tuple[dict, np.ndarray]:
    print(f"\n{'=' * 65}\nHEDEF EĞİTİLİYOR: {target_name}\n{'=' * 65}")

    lgb_params = tune_lgbm(X_train, y_train, X_val, y_val, is_multiclass, tune_trials)
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )

    xgb_params = {
        "objective": "multi:softprob" if is_multiclass else "binary:logistic",
        "n_estimators": 2000,
        "learning_rate": 0.025,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "tree_method": "hist",
        "early_stopping_rounds": 75,
        "eval_metric": "mlogloss" if is_multiclass else "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if is_multiclass:
        xgb_params["num_class"] = 3

    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    models = {"lgb": lgb_model, "xgb": xgb_model}

    if HAS_CATBOOST:
        cb_model = CatBoostClassifier(
            loss_function="MultiClass" if is_multiclass else "Logloss",
            iterations=2000,
            learning_rate=0.03,
            depth=6,
            random_seed=RANDOM_STATE,
            verbose=False,
        )
        cb_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=75)
        models["catboost"] = cb_model

    val_preds = [m.predict_proba(X_val) for m in models.values()]
    test_preds = [m.predict_proba(X_test) for m in models.values()]

    meta_model = CalibratedClassifierCV(
        LogisticRegression(max_iter=1000, C=1.0),
        method="isotonic" if is_multiclass else "sigmoid",
        cv=TimeSeriesSplit(n_splits=5),
    )
    meta_model.fit(np.hstack(val_preds), y_val)

    final_probs = meta_model.predict_proba(np.hstack(test_preds))
    final_cls = np.argmax(final_probs, axis=1)

    if is_multiclass:
        print(
            f"ENSEMBLE ({target_name}) | Log-Loss: {log_loss(y_test, final_probs):.4f} "
            f"| RPS: {ranked_probability_score(y_test, final_probs):.4f} "
            f"| Acc: {accuracy_score(y_test, final_cls):.4f}"
        )
        print(classification_report(y_test, final_cls, target_names=["Ev Sahibi", "Beraberlik", "Deplasman"]))
    else:
        auc = roc_auc_score(y_test, final_probs[:, 1])
        print(
            f"ENSEMBLE ({target_name}) | Log-Loss: {log_loss(y_test, final_probs):.4f} "
            f"| ROC-AUC: {auc:.4f} | Acc: {accuracy_score(y_test, final_cls):.4f}"
        )

    # En önemli 10 özelliği göster (LightGBM üzerinden)
    imp = pd.Series(lgb_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("En Etkili İlk 10 Özellik:")
    for feat, score in imp.head(10).items():
        print(f"  - {feat}: {score}")

    return {"models": models, "meta_model": meta_model}, final_probs


# %% [7] Tüm Hedefleri Eğiten Ana Akış
def run_full_training(df: pd.DataFrame, feature_cols: list[str]) -> dict:
    n = len(df)
    train_end = int(n * 0.75)
    val_end = int(n * 0.875)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    medians = train_df[feature_cols].median()
    X_train = train_df[feature_cols].fillna(medians)
    X_val = val_df[feature_cols].fillna(medians)
    X_test = test_df[feature_cols].fillna(medians)

    print(
        f"\nKronolojik Bölümleme -> Eğitim: {len(X_train):,} | "
        f"Doğrulama: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # 1. Maç Sonucu (1X2) - Optuna tam arama
    ens_1x2, probs_1x2 = fit_target_ensemble(
        X_train, train_df["target_1x2"].values,
        X_val, val_df["target_1x2"].values,
        X_test, test_df["target_1x2"].values,
        target_name="1X2 Maç Sonucu",
        is_multiclass=True,
        tune_trials=OPTUNA_TRIALS,
    )
    simulate_value_roi(test_df, probs_1x2, edge_threshold=0.05)

    # 2. 2.5 Üst / Alt
    ens_o25, _ = fit_target_ensemble(
        X_train, train_df["target_over25"].values,
        X_val, val_df["target_over25"].values,
        X_test, test_df["target_over25"].values,
        target_name="2.5 Üst / Alt",
        is_multiclass=False,
        tune_trials=max(0, OPTUNA_TRIALS // 2),
    )

    # 3. Karşılıklı Gol Var (KG Var / BTTS)
    ens_btts, _ = fit_target_ensemble(
        X_train, train_df["target_btts"].values,
        X_val, val_df["target_btts"].values,
        X_test, test_df["target_btts"].values,
        target_name="KG Var (BTTS)",
        is_multiclass=False,
        tune_trials=max(0, OPTUNA_TRIALS // 2),
    )

    bundle = {
        "1x2": ens_1x2,
        "over25": ens_o25,
        "btts": ens_btts,
        "feature_cols": feature_cols,
        "medians": medians,
    }
    out_path = ARTIFACT_DIR / "football_full_suite.joblib"
    joblib.dump(bundle, out_path)
    print(f"\nTüm modeller kaydedildi: {out_path}")
    return bundle


# %% [8] Tekil Maç İçin Tüm Tahminleri Üretme
def predict_match_suite(bundle: dict, match_features: dict) -> dict[str, dict[str, float]]:
    row = pd.DataFrame([match_features])[bundle["feature_cols"]].fillna(bundle["medians"])

    def _infer(target_key: str) -> np.ndarray:
        sub = bundle[target_key]
        base = np.hstack([m.predict_proba(row) for m in sub["models"].values()])
        return sub["meta_model"].predict_proba(base)[0]

    p_1x2 = _infer("1x2")
    p_o25 = _infer("over25")
    p_btts = _infer("btts")

    return {
        "Maç Sonucu (1X2)": {
            "Ev Sahibi (1)": round(float(p_1x2[0]) * 100, 2),
            "Beraberlik (X)": round(float(p_1x2[1]) * 100, 2),
            "Deplasman (2)": round(float(p_1x2[2]) * 100, 2),
        },
        "2.5 Gol": {
            "2.5 Alt": round(float(p_o25[0]) * 100, 2),
            "2.5 Üst": round(float(p_o25[1]) * 100, 2),
        },
        "Karşılıklı Gol": {
            "KG Yok": round(float(p_btts[0]) * 100, 2),
            "KG Var": round(float(p_btts[1]) * 100, 2),
        },
    }


if __name__ == "__main__":
    raw_df = load_high_volume_dataset()
    feat_df, features = build_features(raw_df)
    trained_bundle = run_full_training(feat_df, features)