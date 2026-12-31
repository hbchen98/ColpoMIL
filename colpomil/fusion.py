import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _clipped_logit(prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), eps, 1.0 - eps)
    return logit(p)


class PlattScaler:
    def __init__(self):
        self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

    def fit(self, probs: np.ndarray, y_bin: np.ndarray):
        x = _clipped_logit(probs).reshape(-1, 1)
        self.model.fit(x, np.asarray(y_bin, dtype=int))
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        x = _clipped_logit(probs).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1]


class MultimodalClinicalFusion:
    def __init__(self, c_grid=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0), n_splits: int = 5):
        self.c_grid = tuple(c_grid)
        self.n_splits = n_splits
        self.best_c = 1.0
        self.pipeline = None

    def _build_frame(self, image_probs: np.ndarray, clin_df: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(index=range(len(image_probs)))
        df["img_logit"] = _clipped_logit(image_probs)
        age = pd.to_numeric(clin_df["age"], errors="coerce")
        age = age.where((age >= 15) & (age <= 95), np.nan)
        df["age"] = age.values
        df["age_missing"] = age.isna().astype(float).values
        for col in ("hpv", "tct", "tz_type"):
            vals = clin_df[col].fillna("Unknown").astype(str).values if col in clin_df.columns else np.full(len(df), "Unknown")
            df[col] = vals
        return df

    def _make_pipeline(self, c_val: float) -> Pipeline:
        num_cols = ["img_logit", "age", "age_missing"]
        cat_cols = ["hpv", "tct", "tz_type"]
        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    num_cols,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_cols,
                ),
            ]
        )
        return Pipeline(
            [
                ("pre", pre),
                ("clf", LogisticRegression(C=c_val, penalty="l2", solver="lbfgs", max_iter=2000)),
            ]
        )

    def fit(self, val_image_probs: np.ndarray, val_clin_df: pd.DataFrame, val_y_bin: np.ndarray, val_patient_ids: np.ndarray):
        x_val = self._build_frame(val_image_probs, val_clin_df)
        y_val = np.asarray(val_y_bin, dtype=int)
        groups = np.asarray(val_patient_ids)
        gkf = GroupKFold(n_splits=self.n_splits)

        best_auc = -1.0
        best_c = self.c_grid[0]
        for c_val in self.c_grid:
            oof = np.zeros(len(y_val), dtype=float)
            for tr_i, va_i in gkf.split(x_val, y_val, groups):
                pipe = self._make_pipeline(c_val)
                pipe.fit(x_val.iloc[tr_i], y_val[tr_i])
                oof[va_i] = pipe.predict_proba(x_val.iloc[va_i])[:, 1]
            auc = float(roc_auc_score(y_val, oof))
            if auc > best_auc:
                best_auc = auc
                best_c = c_val

        self.best_c = float(best_c)
        self.pipeline = self._make_pipeline(self.best_c)
        self.pipeline.fit(x_val, y_val)
        return self

    def predict_proba(self, image_probs: np.ndarray, clin_df: pd.DataFrame) -> np.ndarray:
        x = self._build_frame(image_probs, clin_df)
        return self.pipeline.predict_proba(x)[:, 1]


def decision_curve_analysis(y_bin: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> dict:
    y = np.asarray(y_bin, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = float(len(y))
    prev = float(y.mean())
    nb_model, nb_all = [], []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        pred = p >= pt
        tp = float(((pred == 1) & (y == 1)).sum())
        fp = float(((pred == 1) & (y == 0)).sum())
        nb_model.append(tp / n - (fp / n) * w)
        nb_all.append(prev - (1.0 - prev) * w)
    return {
        "thresholds": [float(t) for t in thresholds],
        "net_benefit_model": nb_model,
        "net_benefit_all": nb_all,
    }


def net_biopsies_avoided_per_100(y_bin: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    y = np.asarray(y_bin, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = float(len(y))
    prev = float(y.mean())
    w = threshold / (1.0 - threshold)
    pred = p >= threshold
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    nb_model = tp / n - (fp / n) * w
    nb_all = prev - (1.0 - prev) * w
    return float(100.0 * (nb_model - nb_all) * (1.0 - threshold) / threshold)


def evaluate_operating_thresholds(
    y_grade: np.ndarray,
    hsil_plus_probs: np.ndarray,
    thresholds=(0.10, 0.15, 0.20, 0.25),
) -> dict:
    y_grade = np.asarray(y_grade, dtype=int)
    y_h = (y_grade >= 2).astype(int)
    y_c = (y_grade == 3).astype(int)
    p = np.asarray(hsil_plus_probs, dtype=float)
    out = {}
    for thr in thresholds:
        ref = p >= thr
        tp = int(((ref == 1) & (y_h == 1)).sum())
        fn = int(((ref == 0) & (y_h == 1)).sum())
        tn = int(((ref == 0) & (y_h == 0)).sum())
        fp = int(((ref == 1) & (y_h == 0)).sum())
        missed_c = int(((ref == 0) & (y_c == 1)).sum())
        out[f"{thr:.2f}"] = {
            "sensitivity": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "referral_rate": round(float(ref.mean()), 4),
            "missed_hsil_plus": fn,
            "total_hsil_plus": int(y_h.sum()),
            "missed_cancer": missed_c,
            "total_cancer": int(y_c.sum()),
            "net_biopsies_avoided_per_100": round(net_biopsies_avoided_per_100(y_h, p, thr), 2),
        }
    return out
