import json
from pathlib import Path

import folium
import geopandas as gpd
import h3
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from shapely import Polygon, make_valid, set_precision

from src.config import EDA_FIGURES_DIR, PRODUCED_DIR, REFINED_DIR

ZOOM_REGIONS_5 = {
    "jabodetabek": {
        "label": "1. Jabodetabek (Metropolitan dan Kongesti)",
        "short_label": "Jabodetabek",
        "filename": "fig09a_jabodetabek.png",
        "legend_loc": "upper left",
        "adm2_names": [
            "Kota Jakarta Pusat",
            "Kota Jakarta Selatan",
            "Kota Jakarta Timur",
            "Kota Jakarta Barat",
            "Kota Jakarta Utara",
            "Kota Bekasi",
            "Bekasi",
            "Kota Tangerang",
            "Kota Tangerang Selatan",
            "Tangerang",
            "Kota Depok",
            "Kota Bogor",
            "Bogor",
        ],
    },
    "surabaya_madura": {
        "label": "2. Surabaya dan Madura (Gerbangkertosusila)",
        "short_label": "Surabaya dan Madura",
        "filename": "fig09b_surabaya_madura.png",
        "legend_loc": "upper right",
        "adm2_names": [
            "Kota Surabaya",
            "Sidoarjo",
            "Gresik",
            "Bangkalan",
            "Sampang",
            "Pamekasan",
            "Sumenep",
            "Mojokerto",
            "Lamongan",
        ],
    },
    "bali": {
        "label": "3. Pulau Bali (Pulau Utuh dan Anomali)",
        "short_label": "Pulau Bali",
        "filename": "fig09c_bali.png",
        "legend_loc": "lower left",
        "adm1_pcode": "ID51",
    },
    "kaltim_ikn": {
        "label": "4. Kalimantan Timur (Balikpapan, Samarinda, IKN)",
        "short_label": "Kalimantan Timur dan IKN",
        "filename": "fig09d_kalimantan_timur.png",
        "legend_loc": "upper right",
        "adm2_names": [
            "Kota Balikpapan",
            "Kota Samarinda",
            "Penajam Paser Utara",
            "Kutai Kartanegara",
        ],
    },
    "papua_jayapura_pegunungan": {
        "label": "5. Papua (Jayapura hingga Pegunungan/Yalimo)",
        "short_label": "Papua (Jayapura-Pegunungan)",
        "filename": "fig09e_papua.png",
        "legend_loc": "lower left",
        "adm2_names": [
            "Kota Jayapura",
            "Jayapura",
            "Keerom",
            "Sarmi",
            "Yalimo",
            "Jayawijaya",
        ],
    },
}

CLUSTER_PALETTE = [
    "#0F766E",
    "#2563EB",
    "#D97706",
    "#DC2626",
    "#7C3AED",
    "#059669",
]


def select_zoom_region_mask(df: pd.DataFrame, region_key: str) -> pd.Series:
    """Return boolean mask selecting rows belonging to one of the 5 focus regions."""
    spec = ZOOM_REGIONS_5[region_key]
    if "adm1_pcode" in spec:
        return df["adm1_pcode"] == spec["adm1_pcode"]
    return df["adm2_name"].isin(spec["adm2_names"])


def h3_cells_to_polygons(h3_indices: pd.Series | list[str]) -> list[Polygon]:
    """Convert H3 v4 cell indices into EPSG:4326 Shapely Polygons (lon, lat)."""
    polys: list[Polygon] = []
    for cell in h3_indices:
        boundary = h3.cell_to_boundary(str(cell))
        # h3 v4 returns (lat, lon) tuples; Shapely/GeoJSON requires (lon, lat).
        polys.append(Polygon([(lon, lat) for lat, lon in boundary]))
    return polys


def _to_geodataframe_from_h3(df: pd.DataFrame) -> gpd.GeoDataFrame:
    work = df.drop(columns=["geometry"], errors="ignore").copy()
    return gpd.GeoDataFrame(work, geometry=h3_cells_to_polygons(work["h3_index"]), crs="EPSG:4326")


def export_all_produced_csvs(produced_dir: Path = PRODUCED_DIR) -> dict:
    """Export produced H3 Parquet datasets to CSV alongside existing Kab/Kota CSV."""
    produced_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("dataset_h3_full.parquet", "dataset_h3_full.csv"),
        ("dataset_h3_measured.parquet", "dataset_h3_measured.csv"),
        ("dataset_h3_scaled.parquet", "dataset_h3_scaled.csv"),
    ]
    summary = {}
    for pq_name, csv_name in targets:
        pq_path = produced_dir / pq_name
        csv_path = produced_dir / csv_name
        df = pd.read_parquet(pq_path)
        df.to_csv(csv_path, index=False)
        summary[csv_name] = {
            "path": str(csv_path),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
        }
    return summary


def _sanitize_gdf_for_export(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    for col in out.columns:
        if col == "geometry":
            continue
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype(str)
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(int)
    return out


def export_geospatial_layers(
    h3_full: pd.DataFrame,
    kabkota: pd.DataFrame,
    anomaly_audit: pd.DataFrame,
    admin2_gdf: gpd.GeoDataFrame,
    maps_dir: Path = PRODUCED_DIR / "maps",
) -> dict:
    """Export H3 polygons, Kab/Kota boundaries, and L2 consensus anomalies to GPKG/GeoJSON."""
    maps_dir.mkdir(parents=True, exist_ok=True)

    h3_gdf = _sanitize_gdf_for_export(_to_geodataframe_from_h3(h3_full))
    h3_gpkg_path = maps_dir / "dataset_h3_full.gpkg"
    h3_gdf.to_file(h3_gpkg_path, layer="h3_full", driver="GPKG", engine="pyogrio")

    kab_clean = kabkota.drop(columns=["geometry"], errors="ignore").copy()
    kab_geom = admin2_gdf[["adm2_pcode", "geometry"]].merge(
        kab_clean, on="adm2_pcode", how="right", validate="one_to_one"
    )
    kab_gdf = _sanitize_gdf_for_export(gpd.GeoDataFrame(kab_geom, geometry="geometry", crs="EPSG:4326"))
    # Repair COD-AB ring self-intersections (e.g., ID1407, ID1708, ID3305) before vector export.
    kab_gdf["geometry"] = make_valid(kab_gdf.geometry.values)
    kab_gpkg_path = maps_dir / "dataset_kabkota_final.gpkg"
    kab_gdf.to_file(kab_gpkg_path, layer="kabkota", driver="GPKG", engine="pyogrio")

    kab_simp = kab_gdf.copy()
    kab_simp["geometry"] = make_valid(kab_simp.geometry.simplify(0.01, preserve_topology=True).values)
    kab_geojson_path = maps_dir / "dataset_kabkota_final.geojson"
    kab_simp.to_file(kab_geojson_path, driver="GeoJSON", engine="pyogrio")

    anom_gdf = _sanitize_gdf_for_export(_to_geodataframe_from_h3(anomaly_audit))
    anom_geojson_path = maps_dir / "anomali_jaringan_audit.geojson"
    anom_gdf.to_file(anom_geojson_path, driver="GeoJSON", engine="pyogrio")

    outputs = {
        "dataset_h3_full.gpkg": h3_gpkg_path,
        "dataset_kabkota_final.gpkg": kab_gpkg_path,
        "dataset_kabkota_final.geojson": kab_geojson_path,
        "anomali_jaringan_audit.geojson": anom_geojson_path,
    }
    counts = {
        "dataset_h3_full.gpkg": len(h3_gdf),
        "dataset_kabkota_final.gpkg": len(kab_gdf),
        "dataset_kabkota_final.geojson": len(kab_simp),
        "anomali_jaringan_audit.geojson": len(anom_gdf),
    }
    return {
        name: {
            "path": str(path),
            "features": int(counts[name]),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        }
        for name, path in outputs.items()
    }


def _compute_region_bounds(region_gdf: gpd.GeoDataFrame, pad_ratio: float = 0.08) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = region_gdf.total_bounds
    dx = max(maxx - minx, 0.15)
    dy = max(maxy - miny, 0.15)
    return (
        minx - dx * pad_ratio,
        miny - dy * pad_ratio,
        maxx + dx * pad_ratio,
        maxy + dy * pad_ratio,
    )


def _detect_modeling_column(df: pd.DataFrame, color_col: str | None) -> tuple[str, bool]:
    if color_col is not None and color_col in df.columns:
        is_cat = not pd.api.types.is_float_dtype(df[color_col]) and df[color_col].nunique(dropna=True) <= 8
        return color_col, is_cat
    for cand, is_cat in [
        ("cluster_label", True),
        ("cluster_name", True),
        ("cluster", True),
        ("risk_prob_underperforming", False),
        ("pred_prob", False),
    ]:
        if cand in df.columns:
            return cand, is_cat
    raise ValueError("Mode 'modeling' membutuhkan kolom klaster atau probabilitas risiko pada h3_full.")


def _draw_single_region_ax(
    ax: plt.Axes,
    region_key: str,
    region_h3: gpd.GeoDataFrame,
    admin2_gdf: gpd.GeoDataFrame,
    mode: str,
    cmap_obj,
    norm_obj,
    mod_col: str | None,
    mod_is_cat: bool,
    cat_map: dict,
) -> dict:
    spec = ZOOM_REGIONS_5[region_key]
    minx, miny, maxx, maxy = _compute_region_bounds(region_h3)
    mid_lat = 0.5 * (miny + maxy)

    ax.set_facecolor("#EAF2F8")
    context_adm = admin2_gdf.cx[minx:maxx, miny:maxy]
    focus_mask = select_zoom_region_mask(context_adm, region_key)

    outside_adm = context_adm[~focus_mask]
    focus_adm = context_adm[focus_mask]
    if not outside_adm.empty:
        outside_adm.plot(ax=ax, facecolor="#E8ECEF", edgecolor="#94A3B8", linewidth=0.5, zorder=1)
    if not focus_adm.empty:
        focus_adm.plot(ax=ax, facecolor="#F8FAFC", edgecolor="#475569", linewidth=0.85, zorder=2)

    mnar_gdf = region_h3[region_h3["is_populated_mnar"] == 1]
    meas_gdf = region_h3[region_h3["is_measured_ookla"] == 1]

    if mode == "wrangling":
        if not mnar_gdf.empty:
            mnar_gdf.plot(
                ax=ax,
                facecolor="#E68A00",
                edgecolor="#9A5B00",
                linewidth=0.35,
                alpha=0.85,
                zorder=3,
            )
        if not meas_gdf.empty:
            meas_gdf.plot(
                ax=ax,
                column="avg_d_mbps",
                cmap=cmap_obj,
                norm=norm_obj,
                edgecolor="#1E293B",
                linewidth=0.28,
                alpha=0.92,
                zorder=4,
            )
        under_gdf = meas_gdf[meas_gdf["avg_d_mbps"] < 20.0]
        if not under_gdf.empty:
            under_gdf.plot(
                ax=ax,
                facecolor="none",
                edgecolor="#DC2626",
                linewidth=1.05,
                zorder=5,
            )
    else:
        assert mod_col is not None
        if mod_is_cat:
            if not mnar_gdf.empty and mnar_gdf[mod_col].isna().all():
                mnar_gdf.plot(
                    ax=ax,
                    facecolor="#CBD5E1",
                    edgecolor="#64748B",
                    linewidth=0.3,
                    alpha=0.7,
                    zorder=3,
                )
            for val, color in cat_map.items():
                sub = region_h3[region_h3[mod_col] == val]
                if not sub.empty:
                    sub.plot(
                        ax=ax,
                        facecolor=color,
                        edgecolor="#1E293B",
                        linewidth=0.3,
                        alpha=0.9,
                        zorder=4,
                    )
        else:
            valid = region_h3[region_h3[mod_col].notna()]
            missing = region_h3[region_h3[mod_col].isna()]
            if not missing.empty:
                missing.plot(
                    ax=ax,
                    facecolor="#CBD5E1",
                    edgecolor="#64748B",
                    linewidth=0.3,
                    alpha=0.65,
                    zorder=3,
                )
            if not valid.empty:
                valid.plot(
                    ax=ax,
                    column=mod_col,
                    cmap=cmap_obj,
                    norm=norm_obj,
                    edgecolor="#1E293B",
                    linewidth=0.28,
                    alpha=0.92,
                    zorder=4,
                )

    bts_gdf = region_h3[region_h3["has_bts"] == 1]
    if not bts_gdf.empty:
        ax.scatter(
            bts_gdf["center_lon"],
            bts_gdf["center_lat"],
            s=11,
            c="#0F172A",
            edgecolors="#FFFFFF",
            linewidths=0.45,
            zorder=6,
        )

    anom_gdf = region_h3[region_h3["is_anomaly_consensus"] == 1]
    if not anom_gdf.empty:
        ax.scatter(
            anom_gdf["center_lon"],
            anom_gdf["center_lat"],
            s=65,
            marker="^",
            c="#E11D48",
            edgecolors="#FFFFFF",
            linewidths=0.7,
            zorder=7,
        )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mid_lat)))
    ax.grid(True, linestyle="--", linewidth=0.4, color="#94A3B8", alpha=0.45, zorder=0)
    ax.tick_params(labelsize=8, colors="#334155")

    n_total = len(region_h3)
    n_meas = int((region_h3["is_measured_ookla"] == 1).sum())
    n_mnar = int((region_h3["is_populated_mnar"] == 1).sum())
    n_under = int((region_h3["target_underperforming"] == 1).sum())
    n_bts = int((region_h3["has_bts"] == 1).sum())
    n_anom = int((region_h3["is_anomaly_consensus"] == 1).sum())

    subtitle = f"Total: {n_total} sel | Terukur: {n_meas} | MNAR: {n_mnar} | Anomali: {n_anom}"
    ax.set_title(f"{spec['label']}\n{subtitle}", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)

    return {
        "region": spec["short_label"],
        "total": n_total,
        "measured": n_meas,
        "mnar": n_mnar,
        "underperforming": n_under,
        "bts": n_bts,
        "anomaly": n_anom,
    }


def _wrangling_legend_handles() -> list:
    return [
        mpatches.Patch(facecolor="#E68A00", edgecolor="#9A5B00", label="Blankspot MNAR Berpenghuni (Tanpa Uji Ookla)"),
        mpatches.Patch(facecolor="none", edgecolor="#DC2626", linewidth=1.2, label="Terukur Underperforming (< 20 Mbps)"),
        mpatches.Patch(facecolor="#F8FAFC", edgecolor="#475569", linewidth=0.9, label="Batas Administrasi Kab/Kota Fokus"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F172A", markeredgecolor="#FFFFFF", markersize=6, label="Sel H3 dengan Infrastruktur BTS (has_bts = 1)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#E11D48", markeredgecolor="#FFFFFF", markersize=8, label="Anomali Konsensus Lapis 2 (IForest dan LOF)"),
    ]


def plot_h3_zoom_5regions(
    h3_full: pd.DataFrame,
    admin2_gdf: gpd.GeoDataFrame,
    out_dir: Path = EDA_FIGURES_DIR,
    mode: str = "wrangling",
    color_col: str | None = None,
    composite_filename: str | None = None,
) -> dict:
    """Render 5 representative H3 zoom maps (both 2x3 composite and individual PNGs)."""
    if mode not in {"wrangling", "modeling"}:
        raise ValueError(f"Unsupported mode: {mode}")

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"]})

    mod_col: str | None = None
    mod_is_cat = False
    cat_map: dict = {}

    if mode == "wrangling":
        cmap_obj = plt.get_cmap("YlGnBu")
        norm_obj = mcolors.Normalize(vmin=0.0, vmax=90.0)
        cbar_label = "Kecepatan Unduh Rata-rata Terukur (Mbps)"
    else:
        mod_col, mod_is_cat = _detect_modeling_column(h3_full, color_col)
        if mod_is_cat:
            cats = sorted(h3_full[mod_col].dropna().unique().tolist(), key=str)
            cat_map = {c: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i, c in enumerate(cats)}
            cmap_obj, norm_obj, cbar_label = None, None, ""
        else:
            cmap_obj = plt.get_cmap("YlOrRd")
            norm_obj = mcolors.Normalize(vmin=0.0, vmax=1.0)
            cbar_label = "Probabilitas Risiko Underperforming (Nowcasting)"

    region_gdfs: dict[str, gpd.GeoDataFrame] = {}
    for key in ZOOM_REGIONS_5:
        sub_df = h3_full[select_zoom_region_mask(h3_full, key)].copy()
        region_gdfs[key] = _to_geodataframe_from_h3(sub_df)

    # 1. Composite 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(19, 12.2), facecolor="#FFFFFF")
    ax_list = axes.flatten()
    region_stats = []
    for idx, key in enumerate(ZOOM_REGIONS_5):
        st = _draw_single_region_ax(
            ax_list[idx],
            key,
            region_gdfs[key],
            admin2_gdf,
            mode,
            cmap_obj,
            norm_obj,
            mod_col,
            mod_is_cat,
            cat_map,
        )
        region_stats.append(st)
        ax_list[idx].set_xlabel("Garis Bujur (BT)", fontsize=8.5, color="#334155")
        ax_list[idx].set_ylabel("Garis Lintang (LU/LS)", fontsize=8.5, color="#334155")

    # 6th slot: shared legend, colorbar, and summary metrics table
    panel = ax_list[5]
    panel.set_facecolor("#F8FAFC")
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.0)

    if mode == "wrangling":
        handles = _wrangling_legend_handles()
    elif mod_is_cat:
        handles = [
            mpatches.Patch(facecolor=col, edgecolor="#1E293B", label=f"Klaster: {val}")
            for val, col in cat_map.items()
        ]
        handles.extend(_wrangling_legend_handles()[2:])
    else:
        handles = [
            mpatches.Patch(facecolor="#CBD5E1", edgecolor="#64748B", label="Nilai Risiko Tidak Tersedia"),
            *_wrangling_legend_handles()[2:],
        ]

    panel.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.96),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.8,
        title="Keterangan Simbol Spasial",
        title_fontsize=9.5,
    )

    if cmap_obj is not None and norm_obj is not None:
        cax = panel.inset_axes([0.05, 0.44, 0.90, 0.05])
        sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max" if mode == "wrangling" else "neither")
        cbar.set_label(cbar_label, fontsize=9, fontweight="bold", color="#0F172A")
        cbar.ax.tick_params(labelsize=8.5)

    lines = ["Ringkasan 5 Wilayah Fokus (Total 2.413 Sel H3):", "Wilayah | Total | Terukur | MNAR | <20 Mbps | BTS | Anomali"]
    for st in region_stats:
        lines.append(
            f"{st['region']}: {st['total']} | {st['measured']} | {st['mnar']} | {st['underperforming']} | {st['bts']} | {st['anomaly']}"
        )
    panel.text(
        0.04,
        0.04,
        "\n".join(lines),
        transform=panel.transAxes,
        fontsize=8.2,
        family="monospace",
        color="#1E293B",
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF", edgecolor="#CBD5E1"),
    )

    main_title = (
        "Peta Zoom Heksagonal H3 Res-6 pada 5 Wilayah Representatif Indonesia (Tahap Data Wrangling)"
        if mode == "wrangling"
        else f"Peta Zoom Heksagonal H3 Res-6 pada 5 Wilayah Representatif Indonesia ({mod_col})"
    )
    fig.suptitle(main_title, fontsize=14, fontweight="bold", color="#0F172A", y=0.98)
    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.955])

    comp_name = composite_filename or (
        "fig09_h3_zoom_5regions_wrangling.png"
        if mode == "wrangling"
        else "fig_h3_zoom_5regions_modeling.png"
    )
    comp_path = out_dir / comp_name
    fig.savefig(comp_path, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Individual crisp PNGs for each of the 5 regions
    saved_files = {"composite": str(comp_path), "regions": {}}
    for idx, key in enumerate(ZOOM_REGIONS_5):
        spec = ZOOM_REGIONS_5[key]
        fig_i, ax_i = plt.subplots(figsize=(9.6, 7.6), facecolor="#FFFFFF")
        _draw_single_region_ax(
            ax_i,
            key,
            region_gdfs[key],
            admin2_gdf,
            mode,
            cmap_obj,
            norm_obj,
            mod_col,
            mod_is_cat,
            cat_map,
        )
        ax_i.set_xlabel("Garis Bujur (BT)", fontsize=9.5, color="#334155")
        ax_i.set_ylabel("Garis Lintang (LU/LS)", fontsize=9.5, color="#334155")

        if mode == "wrangling":
            ind_handles = _wrangling_legend_handles()
        elif mod_is_cat:
            ind_handles = [
                mpatches.Patch(facecolor=col, edgecolor="#1E293B", label=f"Klaster: {val}")
                for val, col in cat_map.items()
            ]
            ind_handles.extend(_wrangling_legend_handles()[2:])
        else:
            ind_handles = _wrangling_legend_handles()[2:]

        ax_i.legend(
            handles=ind_handles,
            loc=spec.get("legend_loc", "lower left"),
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            fontsize=8.0,
            framealpha=0.93,
        )
        if cmap_obj is not None and norm_obj is not None:
            sm_i = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm_obj)
            sm_i.set_array([])
            cbar_i = fig_i.colorbar(
                sm_i,
                ax=ax_i,
                fraction=0.036,
                pad=0.03,
                extend="max" if mode == "wrangling" else "neither",
            )
            cbar_i.set_label(cbar_label, fontsize=9, color="#0F172A")
            cbar_i.ax.tick_params(labelsize=8.5)

        fig_i.tight_layout()
        ind_name = spec["filename"] if mode == "wrangling" else spec["filename"].replace(".png", f"_{mode}.png")
        ind_path = out_dir / ind_name
        fig_i.savefig(ind_path, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig_i)
        saved_files["regions"][key] = str(ind_path)

    return saved_files


def _round_gdf_coords(gdf: gpd.GeoDataFrame, grid_size: float = 1e-4) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["geometry"] = set_precision(out.geometry.values, grid_size=grid_size)
    return out


_TOOLTIP_ALIASES = {
    "adm2_name": "Kabupaten/Kota",
    "adm1_name": "Provinsi",
    "avg_d_mbps": "Unduh (Mbps)",
    "avg_lat_ms": "Latensi (ms)",
    "bts_count": "Jumlah BTS",
    "population_total": "Populasi",
    "mnar_cell_ratio": "Rasio MNAR",
    "underperforming_rate": "Rasio Underperforming",
    "anomaly_consensus_count": "Anomali Lapis 2",
    "cluster_label": "Tipologi Klaster",
    "cluster": "ID Klaster",
    "risk_prob_underperforming": "Prob. Risiko",
    "pred_underperforming_rate": "Rasio Pred. Underperforming",
    "pred_underperforming": "Pred. Underperforming",
    "h3_index": "Indeks H3 Res-6",
    "is_populated_mnar": "Status MNAR",
    "target_underperforming": "Status Underperforming",
    "anomaly_category": "Kategori Anomali",
    "iforest_score": "Skor IForest",
    "lof_score": "Skor LOF",
}


def _kab_speed_fill(val) -> str:
    if val is None or pd.isna(val):
        return "#cfd6d0"
    v = float(val)
    if v < 15.0:
        return "#c4452b"
    if v < 25.0:
        return "#d48c29"
    if v < 40.0:
        return "#84907f"
    if v < 55.0:
        return "#3f6b52"
    return "#1d4230"


def _inject_san_rita_chrome(
    fmap: folium.Map,
    region_bounds: dict[str, list[list[float]]],
    metrics_counts: dict[str, int],
) -> None:
    """Inject San Rita ('DESIGN (green sage).md') chrome, 0px geometry, and live controls."""
    map_var = fmap.get_name()
    n_kab = f"{metrics_counts['kabkota']:,}".replace(",", ".")
    n_h3_total = f"{metrics_counts['h3_total']:,}".replace(",", ".")
    n_h3_focus = f"{metrics_counts['h3_focus']:,}".replace(",", ".")
    n_anom = f"{metrics_counts['anomalies']:,}".replace(",", ".")

    head_html = """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
      :root {
        --color-highlighter-mint: #e2ffcc;
        --color-sage-stone: #84907f;
        --color-carbon-ink: #161b13;
        --color-forest-charcoal: #2d3329;
        --color-topo-gray: #dde2e4;
        --color-pure-black: #000000;
        --font-display: 'Bebas Neue', 'Anton', 'Impact', ui-sans-serif, system-ui, sans-serif;
        --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        --font-serif-accent: 'Times New Roman', Times, serif;
      }

      html, body {
        margin: 0;
        padding: 0;
        width: 100%;
        height: 100%;
        background: var(--color-topo-gray);
        color: var(--color-forest-charcoal);
        font-family: var(--font-mono);
      }

      .leaflet-container {
        background: var(--color-topo-gray) !important;
        font-family: var(--font-mono) !important;
      }

      /* Strict 0px corners and zero shadows on all Leaflet native controls */
      .leaflet-bar,
      .leaflet-control-layers,
      .leaflet-control-zoom a,
      .leaflet-tooltip,
      .leaflet-popup-content-wrapper,
      .leaflet-popup-tip,
      .sr-panel,
      .sr-btn,
      .sr-swatch,
      .sr-coord-bar {
        border-radius: 0px !important;
        box-shadow: none !important;
      }

      .leaflet-top {
        top: 66px !important;
      }

      .leaflet-bottom.leaflet-right {
        bottom: 42px !important;
      }

      .leaflet-control-zoom,
      .leaflet-control-layers {
        border: 1px solid var(--color-forest-charcoal) !important;
        background: var(--color-topo-gray) !important;
        color: var(--color-forest-charcoal) !important;
        font-family: var(--font-mono) !important;
        font-size: 11px !important;
        letter-spacing: -0.01em !important;
      }

      .leaflet-control-zoom a {
        background: var(--color-topo-gray) !important;
        color: var(--color-forest-charcoal) !important;
        border-bottom: 1px solid var(--color-forest-charcoal) !important;
        width: 32px !important;
        height: 32px !important;
        line-height: 30px !important;
      }

      .leaflet-control-zoom a:last-child {
        border-bottom: none !important;
      }

      .leaflet-control-zoom a:hover,
      .leaflet-control-zoom a:focus-visible {
        background: var(--color-carbon-ink) !important;
        color: var(--color-highlighter-mint) !important;
      }

      .leaflet-control-layers-expanded {
        padding: 10px 12px !important;
      }

      .leaflet-control-layers-separator {
        border-top: 1px solid var(--color-sage-stone) !important;
        margin: 6px 0 !important;
      }

      .leaflet-tooltip {
        background: var(--color-carbon-ink) !important;
        color: var(--color-highlighter-mint) !important;
        border: 1px solid var(--color-sage-stone) !important;
        font-family: var(--font-mono) !important;
        font-size: 11px !important;
        line-height: 1.25 !important;
        letter-spacing: -0.01em !important;
        padding: 8px 10px !important;
      }

      .leaflet-tooltip th {
        color: var(--color-sage-stone) !important;
        font-weight: 400 !important;
        text-align: left !important;
        padding-right: 10px !important;
      }

      .leaflet-tooltip td {
        color: var(--color-highlighter-mint) !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums !important;
      }

      .leaflet-control-attribution,
      .leaflet-control-scale-line {
        background: rgba(221, 226, 228, 0.94) !important;
        color: var(--color-forest-charcoal) !important;
        font-family: var(--font-mono) !important;
        font-size: 10px !important;
        border: 1px solid var(--color-forest-charcoal) !important;
        border-radius: 0px !important;
        box-shadow: none !important;
      }

      /* Top Carbon Ink Header */
      .sr-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        z-index: 1100;
        min-height: 58px;
        background: var(--color-carbon-ink);
        border-bottom: 1px solid var(--color-forest-charcoal);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        padding: 6px 16px;
        box-sizing: border-box;
      }

      .sr-brand {
        display: flex;
        flex-direction: column;
        justify-content: center;
        flex-shrink: 0;
      }

      .sr-wordmark {
        font-family: var(--font-display);
        font-size: 40px;
        font-weight: 400;
        line-height: 0.90;
        color: var(--color-highlighter-mint);
        letter-spacing: 0.01em;
        margin: 0;
      }

      .sr-subcaption {
        font-family: var(--font-mono);
        font-size: 10px;
        line-height: 1.20;
        letter-spacing: -0.01em;
        color: var(--color-sage-stone);
        text-transform: uppercase;
        margin-top: 2px;
      }

      .sr-nav {
        display: flex;
        align-items: center;
        gap: 6px;
        overflow-x: auto;
        scrollbar-width: none;
      }

      .sr-nav::-webkit-scrollbar {
        display: none;
      }

      .sr-btn {
        background: transparent;
        color: var(--color-topo-gray);
        border: 1px solid var(--color-sage-stone);
        font-family: var(--font-mono);
        font-size: 10px;
        font-weight: 700;
        line-height: 1.20;
        letter-spacing: -0.01em;
        text-transform: uppercase;
        padding: 9px 12px;
        min-height: 36px;
        cursor: pointer;
        white-space: nowrap;
        transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
      }

      .sr-btn:hover {
        border-color: var(--color-highlighter-mint);
        color: var(--color-highlighter-mint);
      }

      .sr-btn[aria-pressed="true"],
      .sr-btn-toggle[aria-expanded="true"] {
        background: var(--color-forest-charcoal);
        border-color: var(--color-highlighter-mint);
        color: var(--color-highlighter-mint);
      }

      .sr-btn:focus-visible {
        outline: 2px solid var(--color-highlighter-mint);
        outline-offset: 2px;
      }

      /* Field-Guide Legend Panel */
      .sr-panel {
        position: fixed;
        left: 12px;
        bottom: 12px;
        z-index: 1050;
        width: 312px;
        max-height: calc(100vh - 96px);
        overflow-y: auto;
        background: var(--color-topo-gray);
        color: var(--color-forest-charcoal);
        border: 1px solid var(--color-forest-charcoal);
        font-family: var(--font-mono);
      }

      .sr-panel[data-collapsed="true"] .sr-panel-body {
        display: none;
      }

      .sr-panel-head {
        background: var(--color-carbon-ink);
        color: var(--color-highlighter-mint);
        padding: 10px 12px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid var(--color-forest-charcoal);
      }

      .sr-panel-title {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: -0.01em;
        text-transform: uppercase;
        margin: 0;
      }

      .sr-panel-mini-btn {
        background: transparent;
        border: 1px solid var(--color-sage-stone);
        color: var(--color-highlighter-mint);
        font-family: var(--font-mono);
        font-size: 10px;
        font-weight: 700;
        padding: 3px 8px;
        cursor: pointer;
        border-radius: 0px;
      }

      .sr-panel-mini-btn:focus-visible {
        outline: 2px solid var(--color-highlighter-mint);
        outline-offset: 2px;
      }

      .sr-panel-body {
        padding: 12px;
      }

      .sr-stats {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px;
        margin-bottom: 12px;
      }

      .sr-stat-cell {
        border: 1px solid var(--color-sage-stone);
        padding: 6px 8px;
        background: var(--color-topo-gray);
      }

      .sr-stat-val {
        display: block;
        font-size: 14px;
        font-weight: 700;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
        color: var(--color-carbon-ink);
      }

      .sr-stat-lbl {
        display: block;
        font-size: 10px;
        line-height: 1.20;
        text-transform: uppercase;
        color: var(--color-forest-charcoal);
        margin-top: 2px;
      }

      .sr-sec-lbl {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: -0.01em;
        text-transform: uppercase;
        color: var(--color-carbon-ink);
        border-bottom: 1px solid var(--color-sage-stone);
        padding-bottom: 3px;
        margin: 10px 0 6px 0;
      }

      .sr-legend-row {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 11px;
        line-height: 1.25;
        margin-bottom: 4px;
        color: var(--color-forest-charcoal);
      }

      .sr-swatch {
        width: 12px;
        height: 12px;
        flex-shrink: 0;
        border: 1px solid var(--color-carbon-ink);
      }

      .sr-source {
        font-family: var(--font-serif-accent);
        font-size: 12px;
        line-height: 1.25;
        color: var(--color-forest-charcoal);
        border-top: 1px solid var(--color-sage-stone);
        margin-top: 10px;
        padding-top: 8px;
      }

      .sr-coord-bar {
        position: fixed;
        right: 12px;
        bottom: 16px;
        z-index: 1050;
        background: var(--color-carbon-ink);
        color: var(--color-highlighter-mint);
        border: 1px solid var(--color-forest-charcoal);
        padding: 5px 10px;
        font-family: var(--font-mono);
        font-size: 10px;
        font-weight: 700;
        letter-spacing: -0.01em;
        font-variant-numeric: tabular-nums;
      }

      @media (prefers-reduced-motion: reduce) {
        .sr-btn {
          transition: none !important;
        }
      }

      @media (max-width: 768px) {
        .sr-header {
          flex-direction: column;
          align-items: stretch;
          gap: 8px;
          padding: 8px 10px;
        }
        .sr-wordmark {
          font-size: 30px;
        }
        .sr-btn {
          min-height: 44px;
          padding: 10px 12px;
        }
        .leaflet-top {
          top: 118px !important;
        }
        .sr-panel {
          width: calc(100vw - 24px);
          left: 12px;
          bottom: 44px;
        }
        .sr-coord-bar {
          right: 12px;
          bottom: 12px;
        }
      }
    </style>
    """
    fmap.get_root().header.add_child(folium.Element(head_html))

    body_html = f"""
    <header class="sr-header" role="banner">
      <div class="sr-brand">
        <div class="sr-wordmark">ATLAS TELEKOM ID</div>
        <div class="sr-subcaption">UBER H3 RES-6 (R SUDUT 3,82 KM | LUAS 37,98 KM2) | 514 KAB/KOTA | KELOMPOK 2</div>
      </div>
      <nav class="sr-nav" aria-label="Navigasi wilayah fokus">
        <button type="button" class="sr-btn" data-region="nasional" aria-pressed="true">NASIONAL</button>
        <button type="button" class="sr-btn" data-region="jabodetabek" aria-pressed="false">JABODETABEK</button>
        <button type="button" class="sr-btn" data-region="surabaya_madura" aria-pressed="false">SURABAYA-MADURA</button>
        <button type="button" class="sr-btn" data-region="bali" aria-pressed="false">BALI</button>
        <button type="button" class="sr-btn" data-region="kaltim_ikn" aria-pressed="false">KALTIM / IKN</button>
        <button type="button" class="sr-btn" data-region="papua_jayapura_pegunungan" aria-pressed="false">PAPUA</button>
        <button type="button" class="sr-btn sr-btn-toggle" id="sr-toggle-guide" aria-expanded="true" aria-controls="sr-guide-panel">PANDUAN</button>
      </nav>
    </header>

    <aside class="sr-panel" id="sr-guide-panel" data-collapsed="false" aria-label="Ringkasan Data dan Legenda Peta">
      <div class="sr-panel-head">
        <h2 class="sr-panel-title">Panduan Lapangan &amp; Legenda</h2>
        <button type="button" class="sr-panel-mini-btn" id="sr-panel-collapse-btn" aria-label="Tutup atau buka panduan">TUTUP</button>
      </div>
      <div class="sr-panel-body">
        <div class="sr-stats">
          <div class="sr-stat-cell">
            <span class="sr-stat-val">{n_kab}</span>
            <span class="sr-stat-lbl">Kabupaten / Kota</span>
          </div>
          <div class="sr-stat-cell">
            <span class="sr-stat-val">{n_h3_total}</span>
            <span class="sr-stat-lbl">Total Sel H3 Res-6</span>
          </div>
          <div class="sr-stat-cell">
            <span class="sr-stat-val">{n_h3_focus}</span>
            <span class="sr-stat-lbl">Sel H3 5 Wilayah Zoom</span>
          </div>
          <div class="sr-stat-cell">
            <span class="sr-stat-val">{n_anom}</span>
            <span class="sr-stat-lbl">Anomali Lapis 2</span>
          </div>
        </div>

        <div class="sr-sec-lbl">Unduh Kab/Kota (Mbps)</div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#c4452b"></span><span>&lt; 15 Mbps (Kritis)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#d48c29"></span><span>15 - 25 Mbps (Rentan)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#84907f"></span><span>25 - 40 Mbps (Menengah)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#3f6b52"></span><span>40 - 55 Mbps (Baik)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#1d4230"></span><span>&ge; 55 Mbps (Tinggi)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#cfd6d0"></span><span>Kota Kecil (&lt;36 km2) Tidak Terpetakan</span></div>

        <div class="sr-sec-lbl">Sel Heksagon H3 Res-6 &amp; Anomali</div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#2f6f52"></span><span>Terukur Memadai (&ge; 20 Mbps)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#c93b2b"></span><span>Underperforming (&lt; 20 Mbps / &gt; 100 ms)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#d4821a"></span><span>Berpenghuni Tanpa Uji Ookla (MNAR)</span></div>
        <div class="sr-legend-row"><span class="sr-swatch" style="background:#e11d48"></span><span>Anomali Konsensus Lapis 2 (IF &cap; LOF)</span></div>

        <div class="sr-source">
          Sumber: Ookla Speedtest 2025-2026, OpenCelliD MCC 510, Kontur Population, BPS 2025, HDX COD-AB.
        </div>
      </div>
    </aside>

    <div class="sr-coord-bar" id="sr-coord-bar" aria-live="polite">LAT -2.5000 | LON 118.0000 | Z5</div>
    """
    fmap.get_root().html.add_child(folium.Element(body_html))

    bounds_json = json.dumps(region_bounds)
    script_html = f"""
    (function() {{
      var regionBounds = {bounds_json};
      function initSanRitaControls() {{
        var mapObj = typeof {map_var} !== "undefined" ? {map_var} : window["{map_var}"];
        if (!mapObj) return;

        var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        var navButtons = document.querySelectorAll(".sr-nav .sr-btn[data-region]");
        navButtons.forEach(function(btn) {{
          btn.addEventListener("click", function() {{
            var key = btn.getAttribute("data-region");
            navButtons.forEach(function(b) {{ b.setAttribute("aria-pressed", "false"); }});
            btn.setAttribute("aria-pressed", "true");
            if (key === "nasional") {{
              mapObj.flyTo([-2.5, 118.0], 5, {{ animate: !reduceMotion, duration: 0.7 }});
            }} else if (regionBounds[key]) {{
              mapObj.flyToBounds(regionBounds[key], {{ padding: [48, 48], animate: !reduceMotion, duration: 0.7 }});
            }}
          }});
        }});

        var panel = document.getElementById("sr-guide-panel");
        var topToggle = document.getElementById("sr-toggle-guide");
        var innerToggle = document.getElementById("sr-panel-collapse-btn");
        function setCollapsed(collapsed) {{
          panel.setAttribute("data-collapsed", collapsed ? "true" : "false");
          topToggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
          innerToggle.textContent = collapsed ? "BUKA" : "TUTUP";
        }}
        if (window.innerWidth <= 768) {{
          setCollapsed(true);
        }}
        function togglePanel() {{
          var isCollapsed = panel.getAttribute("data-collapsed") === "true";
          setCollapsed(!isCollapsed);
        }}
        topToggle.addEventListener("click", togglePanel);
        innerToggle.addEventListener("click", togglePanel);

        var coordBar = document.getElementById("sr-coord-bar");
        var lastLat = -2.5, lastLon = 118.0;
        function updateCoordBar() {{
          coordBar.textContent = "LAT " + lastLat.toFixed(4) + " | LON " + lastLon.toFixed(4) + " | Z" + mapObj.getZoom();
        }}
        mapObj.on("mousemove", function(e) {{
          lastLat = e.latlng.lat;
          lastLon = e.latlng.lng;
          updateCoordBar();
        }});
        mapObj.on("zoomend", updateCoordBar);
        mapObj.on("baselayerchange", function(e) {{
          var container = mapObj.getContainer();
          if (e && e.name && e.name.toLowerCase().indexOf("dark") !== -1) {{
            container.style.setProperty("background", "#161b13", "important");
          }} else {{
            container.style.setProperty("background", "#dde2e4", "important");
          }}
        }});
      }}

      if (document.readyState === "complete") {{
        initSanRitaControls();
      }} else {{
        window.addEventListener("load", initSanRitaControls);
      }}
    }})();
    """
    fmap.get_root().script.add_child(folium.Element(script_html))


def build_interactive_folium_map(
    h3_full: pd.DataFrame,
    kabkota: pd.DataFrame,
    anomaly_audit: pd.DataFrame,
    admin2_gdf: gpd.GeoDataFrame,
    out_html: Path = PRODUCED_DIR / "maps" / "peta_interaktif_telecom_h3.html",
) -> dict:
    """Build interactive Folium HTML map with watermark-free Esri basemaps and San Rita styling (<15 MB)."""
    out_html.parent.mkdir(parents=True, exist_ok=True)

    fmap = folium.Map(
        location=[-2.5, 118.0],
        zoom_start=5,
        tiles=None,
        prefer_canvas=True,
        zoom_control=True,
        control_scale=True,
    )

    # Esri ArcGIS tiles work directly over file:/// without API-key watermarks.
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Esri Light Gray (Topo Terang)",
        max_zoom=16,
        show=True,
    ).add_to(fmap)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors",
        name="Esri Dark Gray (Carbon Ink)",
        max_zoom=16,
        show=False,
    ).add_to(fmap)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri, Maxar, Earthstar Geographics",
        name="Esri Satelit (World Imagery)",
        max_zoom=17,
        show=False,
    ).add_to(fmap)

    # Layer 1: 514 simplified Kab/Kota polygons
    kab_base_cols = [
        "adm2_pcode",
        "adm2_name",
        "adm1_name",
        "avg_d_mbps",
        "avg_lat_ms",
        "bts_count",
        "population_total",
        "mnar_cell_ratio",
        "underperforming_rate",
        "anomaly_consensus_count",
    ]
    extra_kab = [c for c in ("cluster_label", "risk_prob_underperforming", "pred_underperforming_rate") if c in kabkota.columns]
    kab_sel = kabkota[[c for c in kab_base_cols + extra_kab if c in kabkota.columns]].copy()
    kab_geo = admin2_gdf[["adm2_pcode", "geometry"]].merge(kab_sel, on="adm2_pcode", how="right")
    kab_gdf = gpd.GeoDataFrame(kab_geo, geometry="geometry", crs="EPSG:4326")
    kab_gdf["geometry"] = kab_gdf.geometry.simplify(0.01, preserve_topology=True)
    kab_gdf = _round_gdf_coords(_sanitize_gdf_for_export(kab_gdf), grid_size=1e-4)

    def _kab_style(feature):
        val = feature["properties"].get("avg_d_mbps")
        return {
            "fillColor": _kab_speed_fill(val),
            "color": "#2d3329",
            "weight": 0.75,
            "fillOpacity": 0.60,
        }

    kab_tooltip_fields = [c for c in ["adm2_name", "adm1_name", "avg_d_mbps", "avg_lat_ms", "bts_count", "population_total", "mnar_cell_ratio", "underperforming_rate", *extra_kab] if c in kab_gdf.columns]
    kab_tooltip_aliases = [_TOOLTIP_ALIASES.get(c, c) for c in kab_tooltip_fields]
    folium.GeoJson(
        data=json.loads(kab_gdf.to_json()),
        name="Kabupaten/Kota (514 Wilayah)",
        style_function=_kab_style,
        tooltip=folium.GeoJsonTooltip(fields=kab_tooltip_fields, aliases=kab_tooltip_aliases, localize=True),
    ).add_to(fmap)

    # Layer 2: H3 Res-6 polygons across the 5 zoom regions
    focus_mask = pd.Series(False, index=h3_full.index)
    for key in ZOOM_REGIONS_5:
        focus_mask = focus_mask | select_zoom_region_mask(h3_full, key)
    h3_focus_cols = [
        "h3_index",
        "adm1_pcode",
        "adm2_name",
        "adm1_name",
        "is_measured_ookla",
        "is_populated_mnar",
        "avg_d_mbps",
        "avg_lat_ms",
        "bts_count",
        "population_total",
        "target_underperforming",
        "is_anomaly_consensus",
    ]
    extra_h3 = [c for c in ("cluster_label", "cluster", "risk_prob_underperforming", "pred_underperforming") if c in h3_full.columns]
    h3_focus = h3_full.loc[focus_mask, [c for c in h3_focus_cols + extra_h3 if c in h3_full.columns]].copy()
    h3_focus_gdf = _round_gdf_coords(_sanitize_gdf_for_export(_to_geodataframe_from_h3(h3_focus)), grid_size=1e-4)

    region_bounds: dict[str, list[list[float]]] = {}
    for key in ZOOM_REGIONS_5:
        rmask = select_zoom_region_mask(h3_focus_gdf, key)
        sub_gdf = h3_focus_gdf.loc[rmask]
        if len(sub_gdf) > 0:
            minx, miny, maxx, maxy = sub_gdf.total_bounds
            region_bounds[key] = [[round(float(miny), 4), round(float(minx), 4)], [round(float(maxy), 4), round(float(maxx), 4)]]

    h3_focus_export = h3_focus_gdf.drop(columns=["adm1_pcode"])

    def _h3_style(feature):
        props = feature["properties"]
        if props.get("is_populated_mnar") == 1:
            return {"fillColor": "#d4821a", "color": "#6b3e06", "weight": 0.6, "fillOpacity": 0.72}
        if props.get("target_underperforming") == 1:
            return {"fillColor": "#c93b2b", "color": "#6e1810", "weight": 0.8, "fillOpacity": 0.76}
        return {"fillColor": "#2f6f52", "color": "#161b13", "weight": 0.5, "fillOpacity": 0.68}

    h3_tooltip_fields = [c for c in ["h3_index", "adm2_name", "avg_d_mbps", "avg_lat_ms", "bts_count", "population_total", "is_populated_mnar", "target_underperforming", *extra_h3] if c in h3_focus_export.columns]
    h3_tooltip_aliases = [_TOOLTIP_ALIASES.get(c, c) for c in h3_tooltip_fields]
    folium.GeoJson(
        data=json.loads(h3_focus_export.to_json()),
        name=f"Grid H3 Res-6 ({len(h3_focus_export)} Sel pada 5 Wilayah)",
        style_function=_h3_style,
        tooltip=folium.GeoJsonTooltip(fields=h3_tooltip_fields, aliases=h3_tooltip_aliases, localize=True),
    ).add_to(fmap)

    # Layer 3: Layer 2 consensus anomaly polygons
    anom_gdf = _round_gdf_coords(_sanitize_gdf_for_export(_to_geodataframe_from_h3(anomaly_audit)), grid_size=1e-4)
    anom_tooltip_fields = [c for c in ["h3_index", "adm2_name", "adm1_name", "anomaly_category", "avg_d_mbps", "avg_lat_ms", "bts_count", "population_total", "iforest_score", "lof_score"] if c in anom_gdf.columns]
    anom_tooltip_aliases = [_TOOLTIP_ALIASES.get(c, c) for c in anom_tooltip_fields]
    folium.GeoJson(
        data=json.loads(anom_gdf.to_json()),
        name=f"Anomali Konsensus Lapis 2 ({len(anom_gdf)} Sel)",
        style_function=lambda _: {"fillColor": "#e11d48", "color": "#161b13", "weight": 1.5, "fillOpacity": 0.88},
        tooltip=folium.GeoJsonTooltip(fields=anom_tooltip_fields, aliases=anom_tooltip_aliases, localize=True),
    ).add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    _inject_san_rita_chrome(
        fmap,
        region_bounds=region_bounds,
        metrics_counts={
            "kabkota": int(len(kab_gdf)),
            "h3_total": int(len(h3_full)),
            "h3_focus": int(len(h3_focus_export)),
            "anomalies": int(len(anom_gdf)),
        },
    )
    fmap.save(str(out_html))

    return {
        "path": str(out_html),
        "kabkota_features": int(len(kab_gdf)),
        "h3_focus_features": int(len(h3_focus_export)),
        "anomaly_features": int(len(anom_gdf)),
        "size_mb": round(out_html.stat().st_size / (1024 * 1024), 2),
    }


def main() -> dict:
    """Run CSV exports, base GPKG/GeoJSON geospatial exports, and 5-region wrangling zoom PNGs."""
    csv_summary = export_all_produced_csvs(PRODUCED_DIR)

    h3_full = pd.read_parquet(PRODUCED_DIR / "dataset_h3_full.parquet")
    kabkota = pd.read_parquet(PRODUCED_DIR / "dataset_kabkota_final.parquet")
    anomaly_audit = pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv")
    admin2_gdf = gpd.read_parquet(REFINED_DIR / "codab_admin2_514.parquet")

    maps_summary = export_geospatial_layers(
        h3_full, kabkota, anomaly_audit, admin2_gdf, PRODUCED_DIR / "maps"
    )
    figures_summary = plot_h3_zoom_5regions(
        h3_full, admin2_gdf, EDA_FIGURES_DIR, mode="wrangling"
    )

    result = {
        "csv_exports": csv_summary,
        "geospatial_maps": maps_summary,
        "zoom_figures": figures_summary,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
