import json
import time
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from src.config import CLUSTERING_FEATURES, PRODUCED_DIR, RANDOM_STATE
from src.outlier_scaling import _fit_transform_log1p_robust

TYPOLOGY_HIGH_SPEED_METRO = "High-Speed Metro"
TYPOLOGY_CONGESTED_URBAN = "Congested Urban"
TYPOLOGY_ADEQUATE_SEMI_URBAN = "Adequate Access (Unmapped-BTS / Semi-Urban)"
TYPOLOGY_HIGH_LATENCY_RURAL = "High-Latency Rural / Transitional"
TYPOLOGY_POPULATED_BLANKSPOT = "Populated Blankspot / Critical Deficit"
TYPOLOGY_UNMAPPED_SMALL_KOTA = "Unmapped Small Kota (<36 km2)"

SILHOUETTE_SAMPLE_CAP = 5000


def _silhouette_safe(X: np.ndarray, labels: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2 or len(X) < 3:
        return None
    # ponytail: sample_size=5000 keeps multi-model H3 sweeps ~15s vs ~300s full O(N^2).
    if len(X) > SILHOUETTE_SAMPLE_CAP:
        return round(float(silhouette_score(X, labels, sample_size=SILHOUETTE_SAMPLE_CAP, random_state=RANDOM_STATE)), 4)
    return round(float(silhouette_score(X, labels)), 4)


def _eval_partition(X: np.ndarray, labels: np.ndarray) -> dict:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return {"silhouette": None, "dbi": None, "chi": None}
    return {
        "silhouette": _silhouette_safe(X, labels),
        "dbi": round(float(davies_bouldin_score(X, labels)), 4),
        "chi": round(float(calinski_harabasz_score(X, labels)), 2),
    }


def _fit_fuzzy_cmeans(
    X: np.ndarray,
    n_clusters: int,
    m: float = 2.0,
    max_iter: int = 200,
    tol: float = 1e-5,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    u = rng.dirichlet(np.ones(n_clusters), size=n)
    power = 2.0 / (m - 1.0)
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        u_m = u ** m
        centers = (u_m.T @ X) / np.fmax(u_m.sum(axis=0)[:, None], 1e-12)
        dist = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        dist = np.fmax(dist, 1e-10)
        ratio = dist[:, :, None] / dist[:, None, :]
        u_new = 1.0 / (ratio ** power).sum(axis=2)
        if np.max(np.abs(u_new - u)) < tol:
            u = u_new
            break
        u = u_new
    fpc = float((u ** 2).sum() / n)
    return u, centers, fpc, n_iter


def _run_kmeans_sweep(X: np.ndarray, k_range: range) -> tuple[list[dict], np.ndarray]:
    records = []
    labels_k4 = None
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        row = {"k": k, "inertia": round(float(km.inertia_), 2), **_eval_partition(X, labels)}
        records.append(row)
        if k == 4:
            labels_k4 = labels
    assert labels_k4 is not None
    return records, labels_k4


def _run_gmm_sweep(
    X: np.ndarray,
    k_range: range,
) -> tuple[list[dict], int, np.ndarray, np.ndarray, np.ndarray]:
    records = []
    labels_k4 = probs_k4 = entropy_k4 = None
    for k in k_range:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=3,
            reg_covar=1e-4,
            random_state=RANDOM_STATE,
        )
        labels = gmm.fit_predict(X)
        probs = gmm.predict_proba(X)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        row = {
            "k": k,
            "bic": round(float(gmm.bic(X)), 2),
            "aic": round(float(gmm.aic(X)), 2),
            "mean_entropy": round(float(entropy.mean()), 4),
            "mean_max_posterior": round(float(probs.max(axis=1).mean()), 4),
            **_eval_partition(X, labels),
        }
        records.append(row)
        if k == 4:
            labels_k4 = labels
            probs_k4 = probs
            entropy_k4 = entropy
    bic_opt_k = min(records, key=lambda r: r["bic"])["k"]
    assert labels_k4 is not None and probs_k4 is not None and entropy_k4 is not None
    return records, bic_opt_k, labels_k4, probs_k4, entropy_k4


def _run_fcm_sweep(X: np.ndarray, k_range: range) -> tuple[list[dict], np.ndarray, np.ndarray]:
    records = []
    u_k4 = labels_k4 = None
    for k in k_range:
        u, _, fpc, n_iter = _fit_fuzzy_cmeans(X, n_clusters=k, m=2.0, max_iter=200, tol=1e-5, random_state=RANDOM_STATE)
        labels = u.argmax(axis=1)
        max_u = u.max(axis=1)
        row = {
            "k": k,
            "fpc": round(fpc, 4),
            "n_iter": n_iter,
            "transitional_lt_065_count": int((max_u < 0.65).sum()),
            "transitional_lt_065_pct": round(float((max_u < 0.65).mean() * 100.0), 2),
            **_eval_partition(X, labels),
        }
        records.append(row)
        if k == 4:
            u_k4 = u
            labels_k4 = labels
    assert u_k4 is not None and labels_k4 is not None
    return records, u_k4, labels_k4


def _run_hdbscan_grid(X: np.ndarray, l2_anomaly_flag: np.ndarray) -> tuple[list[dict], dict, np.ndarray]:
    grid = []
    candidates = []
    l2_total = int(l2_anomaly_flag.sum())

    for mcs in (50, 100, 200, 400):
        for ms in (10, 25, 50):
            clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, gen_min_span_tree=True)
            labels = clusterer.fit_predict(X)
            non_noise_mask = labels != -1
            n_clusters = len(set(labels) - {-1})
            noise_count = int((~non_noise_mask).sum())
            noise_pct = round(float(noise_count / len(labels) * 100.0), 2)
            dbcv = round(float(clusterer.relative_validity_), 4)

            non_noise_metrics = (
                _eval_partition(X[non_noise_mask], labels[non_noise_mask])
                if n_clusters >= 2 and int(non_noise_mask.sum()) >= 3
                else {"silhouette": None, "dbi": None, "chi": None}
            )
            overlap_count = int(((labels == -1) & (l2_anomaly_flag == 1)).sum())
            entry = {
                "min_cluster_size": mcs,
                "min_samples": ms,
                "n_clusters": n_clusters,
                "noise_count": noise_count,
                "noise_pct": noise_pct,
                "dbcv": dbcv,
                "silhouette_non_noise": non_noise_metrics["silhouette"],
                "dbi_non_noise": non_noise_metrics["dbi"],
                "chi_non_noise": non_noise_metrics["chi"],
                "l2_overlap_count": overlap_count,
                "l2_overlap_pct": round(float(overlap_count / l2_total * 100.0), 2) if l2_total else 0.0,
                "noise_l2_precision_pct": round(float(overlap_count / noise_count * 100.0), 2) if noise_count else 0.0,
            }
            grid.append(entry)
            if n_clusters >= 2 and noise_pct < 60.0:
                candidates.append((entry, labels))

    all_gt_90_noise = all(r["noise_pct"] > 90.0 for r in grid)
    if candidates:
        best_entry, best_labels = max(
            candidates,
            key=lambda item: (item[0]["dbcv"], -item[0]["noise_pct"], -item[0]["min_cluster_size"]),
        )
    else:
        best_entry = max(grid, key=lambda r: r["dbcv"])
        best_labels = hdbscan.HDBSCAN(
            min_cluster_size=best_entry["min_cluster_size"],
            min_samples=best_entry["min_samples"],
            gen_min_span_tree=True,
        ).fit_predict(X)

    summary = {
        "grid": grid,
        "all_collapsed_gt_90pct_noise": all_gt_90_noise,
        "selected": best_entry,
    }
    return grid, summary, best_labels


def _cluster_size_summary(labels: np.ndarray) -> dict:
    total = len(labels)
    counts = pd.Series(labels).value_counts().sort_index()
    pcts = {str(int(k)): round(float(v / total * 100.0), 2) for k, v in counts.items()}
    min_pct = min(pcts.values())
    max_pct = max(pcts.values())
    return {
        "cluster_counts": {str(int(k)): int(v) for k, v in counts.items()},
        "cluster_pcts": pcts,
        "min_cluster_pct": min_pct,
        "max_cluster_pct": max_pct,
        "has_degenerate_cluster": bool(min_pct < 1.0 or max_pct > 85.0),
    }


def _select_primary_k4_model(
    level_label: str,
    km_sweep: list[dict],
    gmm_sweep: list[dict],
    km4_labels: np.ndarray,
    gmm4_labels: np.ndarray,
    full_sil_km4: float | None = None,
    full_sil_gmm4: float | None = None,
) -> tuple[str, np.ndarray, str, dict]:
    """Select primary k=4 model objectively from validity metrics and cluster balance."""
    km4_row = next(r for r in km_sweep if r["k"] == 4)
    gmm4_row = next(r for r in gmm_sweep if r["k"] == 4)
    km_sil = full_sil_km4 if full_sil_km4 is not None else km4_row["silhouette"]
    gmm_sil = full_sil_gmm4 if full_sil_gmm4 is not None else gmm4_row["silhouette"]
    km_dbi, gmm_dbi = km4_row["dbi"], gmm4_row["dbi"]
    km_chi, gmm_chi = km4_row["chi"], gmm4_row["chi"]

    km_sizes = _cluster_size_summary(km4_labels)
    gmm_sizes = _cluster_size_summary(gmm4_labels)

    if km_sizes["has_degenerate_cluster"] != gmm_sizes["has_degenerate_cluster"]:
        choose_km = not km_sizes["has_degenerate_cluster"]
    else:
        km_wins = int(km_sil > gmm_sil) + int(km_dbi < gmm_dbi) + int(km_chi > gmm_chi)
        choose_km = km_wins >= 2

    if choose_km:
        primary_model = "kmeans_k4"
        primary_labels = km4_labels
    else:
        primary_model = "gmm_k4"
        primary_labels = gmm4_labels

    km_deg_note = "yes" if km_sizes["has_degenerate_cluster"] else "no"
    gmm_deg_note = "yes" if gmm_sizes["has_degenerate_cluster"] else "no"
    rationale = (
        f"{level_label} primary={primary_model}: "
        f"KMeans k=4 (Silhouette={km_sil:.4f}, DBI={km_dbi:.4f}, CHI={km_chi:.2f}, "
        f"sizes={km_sizes['min_cluster_pct']:.2f}%..{km_sizes['max_cluster_pct']:.2f}%, degenerate={km_deg_note}) vs "
        f"GMM k=4 (Silhouette={gmm_sil:.4f}, DBI={gmm_dbi:.4f}, CHI={gmm_chi:.2f}, "
        f"sizes={gmm_sizes['min_cluster_pct']:.2f}%..{gmm_sizes['max_cluster_pct']:.2f}%, degenerate={gmm_deg_note})."
    )
    comparison = {
        "kmeans_k4": {
            "silhouette": km_sil,
            "dbi": km_dbi,
            "chi": km_chi,
            **km_sizes,
        },
        "gmm_k4": {
            "silhouette": gmm_sil,
            "dbi": gmm_dbi,
            "chi": gmm_chi,
            **gmm_sizes,
        },
    }
    return primary_model, primary_labels, rationale, comparison


def _assign_operational_typologies(df_raw: pd.DataFrame, labels: np.ndarray) -> tuple[dict[int, str], dict[str, dict]]:
    is_h3 = "target_underperforming" in df_raw.columns
    cols = [
        "avg_d_mbps",
        "avg_u_mbps",
        "avg_lat_ms",
        "has_bts",
        "bts_density_per_km2",
        "dist_nearest_bts_km",
        "population_total",
        "is_urban",
        "target_underperforming" if is_h3 else "underperforming_rate",
    ]
    work = df_raw[cols].copy()
    work["_cluster"] = labels

    grouped = work.groupby("_cluster")
    counts = grouped.size()
    medians = grouped[
        [
            "avg_d_mbps",
            "avg_u_mbps",
            "avg_lat_ms",
            "bts_density_per_km2",
            "dist_nearest_bts_km",
            "population_total",
        ]
    ].median()
    pct_has_bts = grouped["has_bts"].mean() * 100.0
    pct_urban = grouped["is_urban"].mean() * 100.0
    underperf_pct = (
        grouped["target_underperforming"].mean() * 100.0
        if is_h3
        else grouped["underperforming_rate"].median() * 100.0
    )

    stats = medians.copy()
    stats["pct_has_bts"] = pct_has_bts
    stats["pct_urban"] = pct_urban
    stats["underperforming_rate"] = underperf_pct

    remaining = list(stats.index)
    assert len(remaining) == 4, f"Expected 4 clusters, got {len(remaining)}"

    # a) Blankspot / Critical Deficit: lowest median download speed, highest latency / underperforming rate.
    blankspot_id = int(
        min(
            remaining,
            key=lambda c: (
                stats.loc[c, "avg_d_mbps"],
                -stats.loc[c, "avg_lat_ms"],
                -stats.loc[c, "underperforming_rate"],
            ),
        )
    )
    remaining.remove(blankspot_id)

    # b) Infrastructure Hub: highest composite rank of pct_has_bts, median_bts_density_per_km2, median_avg_d_mbps, median_population_total.
    metro_rank = (
        stats.loc[remaining, "pct_has_bts"].rank(ascending=True)
        + stats.loc[remaining, "bts_density_per_km2"].rank(ascending=True)
        + stats.loc[remaining, "avg_d_mbps"].rank(ascending=True)
        + stats.loc[remaining, "population_total"].rank(ascending=True)
    )
    metro_id = int(metro_rank.idxmax())
    remaining.remove(metro_id)

    # c) Remaining 2 middle clusters: check anti-mismatch urban congestion criteria on the higher-pop/higher-urban cluster.
    higher_pop_id = int(
        max(
            remaining,
            key=lambda c: (stats.loc[c, "population_total"], stats.loc[c, "pct_urban"]),
        )
    )
    other_id = int([c for c in remaining if c != higher_pop_id][0])

    hp_urban = float(stats.loc[higher_pop_id, "pct_urban"])
    hp_up = float(stats.loc[higher_pop_id, "underperforming_rate"])
    hp_lat = float(stats.loc[higher_pop_id, "avg_lat_ms"])
    hp_dl = float(stats.loc[higher_pop_id, "avg_d_mbps"])
    meets_congested_urban = hp_urban >= 50.0 and (hp_up >= 20.0 or hp_lat >= 50.0 or hp_dl < 25.0)

    if meets_congested_urban:
        id_to_name = {
            metro_id: TYPOLOGY_HIGH_SPEED_METRO,
            higher_pop_id: TYPOLOGY_CONGESTED_URBAN,
            other_id: TYPOLOGY_HIGH_LATENCY_RURAL,
            blankspot_id: TYPOLOGY_POPULATED_BLANKSPOT,
        }
    else:
        healthier_id = int(
            max(
                remaining,
                key=lambda c: (
                    stats.loc[c, "avg_d_mbps"],
                    stats.loc[c, "population_total"],
                    -stats.loc[c, "avg_lat_ms"],
                ),
            )
        )
        slower_id = int([c for c in remaining if c != healthier_id][0])
        id_to_name = {
            metro_id: TYPOLOGY_HIGH_SPEED_METRO,
            healthier_id: TYPOLOGY_ADEQUATE_SEMI_URBAN,
            slower_id: TYPOLOGY_HIGH_LATENCY_RURAL,
            blankspot_id: TYPOLOGY_POPULATED_BLANKSPOT,
        }
    assert len(set(id_to_name.values())) == 4

    profiles = {}
    for cid, tname in id_to_name.items():
        row = stats.loc[cid]
        profiles[tname] = {
            "cluster_id": int(cid),
            "count": int(counts.loc[cid]),
            "pct": round(float(counts.loc[cid] / len(work) * 100.0), 2),
            "median_avg_d_mbps": round(float(row["avg_d_mbps"]), 2),
            "median_avg_u_mbps": round(float(row["avg_u_mbps"]), 2),
            "median_avg_lat_ms": round(float(row["avg_lat_ms"]), 2),
            "median_bts_density_per_km2": round(float(row["bts_density_per_km2"]), 4),
            "median_dist_nearest_bts_km": round(float(row["dist_nearest_bts_km"]), 2),
            "median_population_total": round(float(row["population_total"]), 1),
            "pct_has_bts": round(float(row["pct_has_bts"]), 2),
            "pct_urban": round(float(row["pct_urban"]), 2),
            "underperforming_rate": round(float(row["underperforming_rate"]), 2),
        }

    # d) Explicit anti-mismatch guard for Congested Urban.
    if TYPOLOGY_CONGESTED_URBAN in profiles:
        cu = profiles[TYPOLOGY_CONGESTED_URBAN]
        assert cu["pct_urban"] >= 50.0 and (
            cu["underperforming_rate"] >= 20.0
            or cu["median_avg_d_mbps"] < 30.0
            or cu["median_avg_lat_ms"] >= 50.0
        ), f"Congested Urban anti-mismatch assertion failed: {cu}"

    return id_to_name, profiles


def _compute_pca_2d(X: np.ndarray) -> tuple[np.ndarray, list[float]]:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    var_ratio = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    return coords, var_ratio


def run_clustering_benchmark(
    produced_dir: Path = PRODUCED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run H3 and Kab/Kota clustering benchmarks, PCA 2D, and typology assignment."""
    t_start = time.perf_counter()
    produced_dir = Path(produced_dir)

    h3_meas = pd.read_parquet(produced_dir / "dataset_h3_measured.parquet").reset_index(drop=True)
    h3_scaled = pd.read_parquet(produced_dir / "dataset_h3_scaled.parquet")
    h3_scaled_meas = h3_scaled.loc[h3_scaled["is_measured_ookla"] == 1].reset_index(drop=True)
    assert (h3_meas["h3_index"].values == h3_scaled_meas["h3_index"].values).all(), "H3 index mismatch"

    clust_cols = [f"clust_{c}" for c in CLUSTERING_FEATURES]
    X_h3 = h3_scaled_meas[clust_cols].to_numpy(dtype=float)
    assert np.isnan(X_h3).sum() == 0

    h3_km_sweep, h3_km4 = _run_kmeans_sweep(X_h3, range(2, 9))
    _, h3_hdbscan_summary, h3_hdb_labels = _run_hdbscan_grid(X_h3, h3_meas["is_anomaly_consensus"].to_numpy())
    h3_gmm_sweep, h3_gmm_bic_k, h3_gmm4, h3_gmm4_probs, h3_gmm4_ent = _run_gmm_sweep(X_h3, range(2, 9))
    h3_fcm_sweep, h3_fcm4_u, h3_fcm4 = _run_fcm_sweep(X_h3, range(2, 7))
    h3_pca_coords, h3_pca_var = _compute_pca_2d(X_h3)

    h3_full_sil_km4 = round(float(silhouette_score(X_h3, h3_km4)), 4)
    h3_full_sil_gmm4 = round(float(silhouette_score(X_h3, h3_gmm4)), 4)

    h3_primary_model, h3_primary_labels, h3_primary_rationale, h3_k4_comparison = _select_primary_k4_model(
        "H3",
        h3_km_sweep,
        h3_gmm_sweep,
        h3_km4,
        h3_gmm4,
        full_sil_km4=h3_full_sil_km4,
        full_sil_gmm4=h3_full_sil_gmm4,
    )
    h3_id_to_typ, h3_typ_profiles = _assign_operational_typologies(h3_meas, h3_primary_labels)

    h3_out_cols = [
        "h3_index",
        "adm1_pcode",
        "adm1_name",
        "adm2_pcode",
        "adm2_name",
        "pulau",
        "is_urban",
        "is_kota",
        "target_underperforming",
        "is_anomaly_consensus",
        *CLUSTERING_FEATURES,
    ]
    h3_out = h3_meas[h3_out_cols].copy()
    h3_out["cluster_kmeans_k4"] = h3_km4
    h3_out["cluster_gmm_k4"] = h3_gmm4
    h3_out["cluster_hdbscan"] = h3_hdb_labels
    h3_out["cluster_fcm_k4"] = h3_fcm4
    for idx in range(4):
        h3_out[f"fcm_u_cluster_{idx}"] = np.round(h3_fcm4_u[:, idx], 6)
    h3_fcm4_max_u = h3_fcm4_u.max(axis=1)
    h3_out["fcm_max_u"] = np.round(h3_fcm4_max_u, 6)
    h3_out["gmm_max_prob"] = np.round(h3_gmm4_probs.max(axis=1), 6)
    h3_out["gmm_entropy"] = np.round(h3_gmm4_ent, 6)
    h3_out["primary_cluster_id"] = h3_primary_labels
    h3_out["operational_typology"] = h3_out["primary_cluster_id"].map(h3_id_to_typ)
    h3_out["pca_1"] = np.round(h3_pca_coords[:, 0], 6)
    h3_out["pca_2"] = np.round(h3_pca_coords[:, 1], 6)

    kab = pd.read_parquet(produced_dir / "dataset_kabkota_final.parquet").reset_index(drop=True)
    meas_mask = kab["measured_h3_count"] > 0
    kab_meas = kab.loc[meas_mask].copy().reset_index(drop=True)
    assert int(kab_meas[CLUSTERING_FEATURES].isna().sum().sum()) == 0

    kab_rob_df, kab_rob_meta = _fit_transform_log1p_robust(
        kab_meas, CLUSTERING_FEATURES, standardize_continuous=True
    )
    X_kab = kab_rob_df.to_numpy(dtype=float)
    assert np.isnan(X_kab).sum() == 0

    kab_km_sweep, kab_km4 = _run_kmeans_sweep(X_kab, range(2, 9))
    kab_gmm_sweep, kab_gmm_bic_k, kab_gmm4, kab_gmm4_probs, kab_gmm4_ent = _run_gmm_sweep(X_kab, range(2, 9))
    kab_fcm_sweep, kab_fcm4_u, kab_fcm4 = _run_fcm_sweep(X_kab, range(2, 7))
    kab_pca_coords, kab_pca_var = _compute_pca_2d(X_kab)

    kab_primary_model, kab_primary_labels, kab_primary_rationale, kab_k4_comparison = _select_primary_k4_model(
        "Kab/Kota",
        kab_km_sweep,
        kab_gmm_sweep,
        kab_km4,
        kab_gmm4,
    )
    kab_id_to_typ, kab_typ_profiles = _assign_operational_typologies(kab_meas, kab_primary_labels)

    kab_out_cols = [
        "adm2_pcode",
        "adm2_name",
        "adm1_pcode",
        "adm1_name",
        "pulau",
        "is_kota",
        "is_jawa",
        "is_urban",
        "area_sqkm",
        "h3_cell_count",
        "measured_h3_count",
        "populated_mnar_h3_count",
        "underperforming_rate",
        "anomaly_consensus_count",
        *CLUSTERING_FEATURES,
    ]
    kab_out = kab[kab_out_cols].copy()
    for col in ("cluster_kmeans_k4", "cluster_gmm_k4", "cluster_fcm_k4", "primary_cluster_id", "is_transitional_fcm"):
        kab_out[col] = pd.Series(pd.NA, index=kab_out.index, dtype="Int64")
    for col in ("fcm_u_cluster_0", "fcm_u_cluster_1", "fcm_u_cluster_2", "fcm_u_cluster_3", "fcm_max_u", "gmm_max_prob", "gmm_entropy", "pca_1", "pca_2"):
        kab_out[col] = np.nan
    kab_out["operational_typology"] = TYPOLOGY_UNMAPPED_SMALL_KOTA

    kab_out.loc[meas_mask, "cluster_kmeans_k4"] = kab_km4
    kab_out.loc[meas_mask, "cluster_gmm_k4"] = kab_gmm4
    kab_out.loc[meas_mask, "cluster_fcm_k4"] = kab_fcm4
    kab_fcm4_max_u = kab_fcm4_u.max(axis=1)
    for idx in range(4):
        kab_out.loc[meas_mask, f"fcm_u_cluster_{idx}"] = np.round(kab_fcm4_u[:, idx], 6)
    kab_out.loc[meas_mask, "fcm_max_u"] = np.round(kab_fcm4_max_u, 6)
    kab_out.loc[meas_mask, "is_transitional_fcm"] = (kab_fcm4_max_u < 0.65).astype(int)
    kab_out.loc[meas_mask, "gmm_max_prob"] = np.round(kab_gmm4_probs.max(axis=1), 6)
    kab_out.loc[meas_mask, "gmm_entropy"] = np.round(kab_gmm4_ent, 6)
    kab_out.loc[meas_mask, "primary_cluster_id"] = kab_primary_labels
    kab_out.loc[meas_mask, "operational_typology"] = pd.Series(kab_primary_labels).map(kab_id_to_typ).values
    kab_out.loc[meas_mask, "pca_1"] = np.round(kab_pca_coords[:, 0], 6)
    kab_out.loc[meas_mask, "pca_2"] = np.round(kab_pca_coords[:, 1], 6)

    h3_out.to_parquet(produced_dir / "clustering_h3_results.parquet", engine="pyarrow", index=False)
    h3_out.to_csv(produced_dir / "clustering_h3_results.csv", index=False)
    kab_out.to_parquet(produced_dir / "clustering_kabkota_results.parquet", engine="pyarrow", index=False)
    kab_out.to_csv(produced_dir / "clustering_kabkota_results.csv", index=False)

    unmapped_kab = kab.loc[~meas_mask, ["adm2_pcode", "adm2_name", "area_sqkm", "h3_cell_count"]].to_dict(orient="records")
    metrics = {
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "h3": {
            "n_rows": int(len(h3_out)),
            "features_used": clust_cols,
            "silhouette_note": f"sample_size={SILHOUETTE_SAMPLE_CAP} used in sweeps; exact full silhouette_k4 computed separately",
            "full_silhouette_k4": {"kmeans": h3_full_sil_km4, "gmm": h3_full_sil_gmm4},
            "kmeans_sweep": h3_km_sweep,
            "hdbscan": h3_hdbscan_summary,
            "gmm": {"sweep": h3_gmm_sweep, "bic_optimal_k": h3_gmm_bic_k},
            "fcm": {
                "m": 2.0,
                "sweep": h3_fcm_sweep,
                "transitional_threshold_max_u": 0.65,
                "transitional_k4_count": int((h3_fcm4_max_u < 0.65).sum()),
                "transitional_k4_pct": round(float((h3_fcm4_max_u < 0.65).mean() * 100.0), 2),
            },
            "pca_2d": {"explained_variance_ratio": h3_pca_var, "cumulative_variance": round(sum(h3_pca_var), 4)},
            "k4_comparison": h3_k4_comparison,
            "primary_model": h3_primary_model,
            "primary_rationale": h3_primary_rationale,
            "typology_profiles": h3_typ_profiles,
        },
        "kabkota": {
            "n_total": int(len(kab_out)),
            "n_measured": int(meas_mask.sum()),
            "n_unmapped_small_kota": int((~meas_mask).sum()),
            "unmapped_small_kota": unmapped_kab,
            "scaling": {
                "pipeline": "log1p_skew_gt_1 + robust_iqr_or_std_fallback + standardize_continuous (binary passthrough)",
                "note": "Continuous features are log1p/robust-scaled then standardized (ddof=0 std=1.0); binary has_bts stays {0.0, 1.0}, matching H3 clust_* identically.",
                "log1p_robust_meta": kab_rob_meta,
            },
            "kmeans_sweep": kab_km_sweep,
            "gmm": {"sweep": kab_gmm_sweep, "bic_optimal_k": kab_gmm_bic_k},
            "fcm": {
                "m": 2.0,
                "sweep": kab_fcm_sweep,
                "transitional_threshold_max_u": 0.65,
                "transitional_k4_count": int((kab_fcm4_max_u < 0.65).sum()),
                "transitional_k4_pct": round(float((kab_fcm4_max_u < 0.65).mean() * 100.0), 2),
            },
            "pca_2d": {"explained_variance_ratio": kab_pca_var, "cumulative_variance": round(sum(kab_pca_var), 4)},
            "k4_comparison": kab_k4_comparison,
            "primary_model": kab_primary_model,
            "primary_rationale": kab_primary_rationale,
            "typology_profiles": kab_typ_profiles,
        },
    }
    (produced_dir / "clustering_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return h3_out, kab_out, metrics


if __name__ == "__main__":
    _, _, summary = run_clustering_benchmark()
    print(json.dumps(summary, indent=2))
