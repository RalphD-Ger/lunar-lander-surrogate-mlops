from typing import List, Tuple
import numpy as np
import pandas as pd
from nannyml import UnivariateDriftCalculator
from nannyml.thresholds import ConstantThreshold
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min

OBS_COLS = [f"obs_{i}" for i in range(8)]
FEATURE_COLS = OBS_COLS + ["a"]


def transitions_to_dataframe(X: np.ndarray) -> pd.DataFrame:
    """
    Convert raw transition array (N, 12) into a labeled DataFrame.
    """
    df = pd.DataFrame(X[:, :8], columns=OBS_COLS)
    df["a"] = np.argmax(X[:, 8:], axis=1)
    return df


def reduce_dataset_kmeans(
    X: np.ndarray,
    Y: np.ndarray,
    n_clusters: int = 15_000,
    batch_size: int = 4096,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reduce dataset size via MiniBatchKMeans by selecting real samples closest to centroids.
    """
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, batch_size=batch_size, random_state=random_state
    ).fit(X)
    closest_idx, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X)
    return X[closest_idx], Y[closest_idx]


def compare_distributions(
    df_ref: pd.DataFrame,
    df_target: pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLS,
) -> pd.DataFrame:
    """
    Compute Wasserstein distance (EMD) and KS statistic per feature.
    """
    rows = []
    for col in feature_cols:
        emd = wasserstein_distance(df_ref[col], df_target[col])
        ks = ks_2samp(df_ref[col], df_target[col]).statistic
        rows.append({"feature": col, "emd": round(emd, 4), "ks": round(ks, 4)})
    return pd.DataFrame(rows)


def run_nannyml_drift_check(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLS,
    threshold: float = 0.05,
):
    """
    Run univariate Wasserstein drift detection using NannyML.
    """
    ct = ConstantThreshold(lower=None, upper=threshold)
    calc = UnivariateDriftCalculator(
        column_names=feature_cols,
        continuous_methods=["wasserstein"],
        thresholds={"wasserstein": ct},
        chunk_size=len(production_df),
    )
    calc.fit(reference_df)
    return calc.calculate(production_df)