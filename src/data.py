from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEED, TARGET, DROP = 42, "label", ["id", "attack_cat"]

def load_raw(dedup: bool = True) -> pd.DataFrame:
    files = ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"]
    df = pd.concat([pd.read_csv(RAW / f) for f in files], ignore_index=True)
    if dedup:
        feat = [c for c in df.columns if c not in ("id", "attack_cat", "label")]
        df = df.drop_duplicates(subset=feat + ["label"])      # exact duplicates
        df = df.drop_duplicates(subset=feat, keep=False)      # same features, conflicting labels
    return df.reset_index(drop=True)

def split(df, test_size=0.2):
    X, y = df.drop(columns=DROP + [TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def kmeans_undersample(X, y, class_label, n_keep, n_clusters=100, seed=42):
    """Return row indices that keep `n_keep` rows of `class_label` (X dense and scaled)."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(y == class_label)
    if n_keep >= len(idx):
        return np.arange(len(y))
    km = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, batch_size=4096,
                         random_state=seed).fit(X[idx])
    kept = []
    for c in range(n_clusters):
        members = idx[km.labels_ == c]
        quota = min(len(members), max(1, round(n_keep * len(members) / len(idx))))
        kept.append(rng.choice(members, size=quota, replace=False))
    others = np.flatnonzero(y != class_label)
    return np.sort(np.concatenate([others, *kept]))