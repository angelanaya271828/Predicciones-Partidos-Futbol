"""Compara las probabilidades de tu modelo contra las del mercado (log-loss y RPS)."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

DATASET_PATH = Path(config.DATASET_PATH)
FEATURES_PATH = Path(config.PROCESSED_FEATURES_DATASET_PATH)
ANALYSIS_DIR = Path("respaldo_mlflow/analisis")
MODELS = ["logistic_regression", "xgboost"]

KEYS = ["date", "home_team", "away_team"]
PROBS = ["p_H", "p_D", "p_A"]
# AJUSTA si tus predicciones usan otros nombres
ALIASES = {
    "p_H": ["p_H", "prob_H", "proba_H", "p_home", "prob_home", "proba_home", "prob_local"],
    "p_D": ["p_D", "prob_D", "proba_D", "p_draw", "prob_draw", "proba_draw", "prob_empate"],
    "p_A": ["p_A", "prob_A", "proba_A", "p_away", "prob_away", "proba_away", "prob_visitante"],
}
ID_CANDIDATES = ["match_id", "id_partido", "partido_id"]
RESULT = "FTR"                           # valores H, D, A

# Se usa la primera fuente con los tres momios disponibles en cada partido
SOURCES = {
    "cierre": ["AvgC", "PSC"],
    "pre_cierre": ["Avg", "BbAv", "PS"],
}
PINNACLE_STALE = pd.Timestamp("2025-07-23")


def market_probs(df, prefixes):
    probs = pd.DataFrame(np.nan, index=df.index, columns=["p_H", "p_D", "p_A"])
    for prefix in prefixes:
        cols = [prefix + c for c in "HDA"]
        if not set(cols) <= set(df.columns):
            continue
        odds = df[cols].apply(pd.to_numeric, errors="coerce")
        valid = (odds > 1).all(axis=1) & probs["p_H"].isna()
        if prefix.startswith("PS"):
            valid &= df["date"] < PINNACLE_STALE
        inv = 1 / odds[valid]
        probs.loc[valid] = inv.div(inv.sum(axis=1), axis=0).to_numpy()
    return probs


def log_loss_rows(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))


def rps_rows(p, y):
    obs = np.eye(3)[y]
    diff = np.cumsum(p, axis=1) - np.cumsum(obs, axis=1)
    return (diff[:, :2] ** 2).sum(axis=1) / 2


def bootstrap_ci(diff, blocks, n=5000, seed=42):
    """IC 95% de la diferencia media, remuestreando semanas completas."""
    g = pd.DataFrame({"d": diff, "b": blocks}).groupby("b")["d"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.percentile(s[idx].sum(axis=1) / c[idx].sum(axis=1), [2.5, 97.5])


def load_preds(model):
    path = ANALYSIS_DIR / f"predicciones_test_{model}.parquet"
    preds = pd.read_parquet(path).reset_index()
    for target, names in ALIASES.items():
        found = next((c for c in names if c in preds.columns), None)
        if found is None:
            raise SystemExit(f"{path.name}: no encuentro {target}. Columnas: {list(preds.columns)}")
        preds = preds.rename(columns={found: target})

    if not set(KEYS) <= set(preds.columns):
        # Recupera fecha y equipos desde el dataset procesado mediante un id
        feats = pd.read_parquet(FEATURES_PATH).reset_index()
        key = next((c for c in ID_CANDIDATES if c in preds and c in feats), None)
        if key is None or not set(KEYS) <= set(feats.columns):
            raise SystemExit(f"{path.name}: no puedo identificar los partidos.\n"
                             f"Predicciones: {list(preds.columns)}\n"
                             f"Features: {list(feats.columns)}")
        have = [c for c in KEYS if c in preds]
        preds = preds.drop(columns=have).merge(feats[[key] + KEYS], on=key,
                                              how="left", validate="one_to_one")
    preds = preds[KEYS + PROBS].copy()
    preds["date"] = pd.to_datetime(preds["date"]).dt.normalize()
    assert np.allclose(preds[PROBS].sum(axis=1), 1, atol=1e-3), "Las probabilidades no suman 1"
    return preds


def main():
    raw = pd.read_parquet(DATASET_PATH)
    # Si Date es texto dd/mm/yyyy, usa pd.to_datetime(..., dayfirst=True)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()

    preds = {m: load_preds(m) for m in MODELS}
    data = {}
    for m, p in preds.items():
        data[m] = p.merge(raw, on=KEYS, how="left", validate="one_to_one",
                          suffixes=("_modelo", ""), indicator=True)
        print(f"{m}: {len(p)} partidos de test, "
              f"{(data[m]['_merge'] != 'both').sum()} sin cruce")

    for source, prefixes in SOURCES.items():
        # Solo partidos presentes en TODOS los modelos y con momios y resultado
        valid = []
        for d in data.values():
            ok = market_probs(d, prefixes)["p_H"].notna() & d[RESULT].isin(list("HDA"))
            valid.append(pd.MultiIndex.from_frame(d.loc[ok, KEYS]))
        common = valid[0]
        for idx in valid[1:]:
            common = common.intersection(idx)
        if common.empty:
            print(f"\n[{source}] sin momios")
            continue

        print(f"\n[{source}] partidos comparados: {len(common)}")
        for m, d in data.items():
            part = d.set_index(KEYS, drop=False).loc[common].reset_index(drop=True)
            y = part[RESULT].map({"H": 0, "D": 1, "A": 2}).to_numpy(dtype=int)
            pm = part[[c + "_modelo" if c + "_modelo" in part else c for c in PROBS]].to_numpy(float)
            pk = market_probs(part, prefixes).to_numpy()
            ll_m, ll_k = log_loss_rows(pm, y), log_loss_rows(pk, y)
            weeks = part["date"].dt.to_period("W").astype(str).to_numpy()
            lo, hi = bootstrap_ci(ll_m - ll_k, weeks)
            print(f"  {m}")
            print(f"    log-loss  modelo {ll_m.mean():.4f}  mercado {ll_k.mean():.4f}")
            print(f"    RPS       modelo {rps_rows(pm, y).mean():.4f}  "
                  f"mercado {rps_rows(pk, y).mean():.4f}")
            print(f"    modelo - mercado: {(ll_m - ll_k).mean():+.4f}  "
                  f"IC95% [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()