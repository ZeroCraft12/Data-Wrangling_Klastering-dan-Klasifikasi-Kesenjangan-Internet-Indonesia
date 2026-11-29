import base64
import gzip
import html
import json
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely import set_precision

from src.audit_anomalies import build_anomaly_audit_records
from src.config import PRODUCED_DIR, REFINED_DIR
from src.mapping import ZOOM_REGIONS_5, select_zoom_region_mask

_ATLAS_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Atlas Telekom ID | 47.888 Sel Uber H3 Res-6 Indonesia</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --color-highlighter-mint: #e2ffcc;
      --color-sage-stone: #84907f;
      --color-carbon-ink: #161b13;
      --color-forest-charcoal: #2d3329;
      --color-topo-gray: #dde2e4;
      --color-pure-black: #000000;
      --font-display: 'Bebas Neue', 'Anton', 'Arial Narrow', Impact, ui-sans-serif, sans-serif;
      --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --font-serif-accent: 'Times New Roman', Times, serif;
    }

    *, *::before, *::after {
      box-sizing: border-box;
      border-radius: 0px !important;
      box-shadow: none !important;
    }

    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: var(--color-topo-gray);
      color: var(--color-forest-charcoal);
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.25;
      letter-spacing: -0.01em;
    }

    #atlas-canvas {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      display: block;
      cursor: grab;
      touch-action: none;
    }

    #atlas-canvas:active {
      cursor: grabbing;
    }

    /* Top Carbon Ink Header */
    .sr-header {
      position: fixed;
      top: 0;
      left: 0;
      right: 0;
      z-index: 100;
      background: var(--color-carbon-ink);
      border-bottom: 1px solid var(--color-forest-charcoal);
      padding: 8px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }

    .sr-brand {
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
    }

    .sr-wordmark {
      font-family: var(--font-display);
      font-size: 40px;
      font-weight: 400;
      line-height: 0.90;
      color: var(--color-highlighter-mint);
      margin: 0;
      letter-spacing: 0.01em;
    }

    .sr-subcaption {
      font-size: 10px;
      color: var(--color-sage-stone);
      text-transform: uppercase;
      margin-top: 2px;
    }

    .sr-header-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      min-width: 0;
      flex: 1;
      justify-content: flex-end;
    }

    .sr-search-wrap {
      position: relative;
      width: 240px;
      flex-shrink: 1;
    }

    .sr-search-input {
      width: 100%;
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      border: 1px solid var(--color-sage-stone);
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 8px 10px;
      min-height: 36px;
      outline: none;
    }

    .sr-search-input::placeholder {
      color: var(--color-sage-stone);
    }

    .sr-search-input:focus {
      border-color: var(--color-highlighter-mint);
    }

    .sr-search-results {
      position: absolute;
      top: 100%;
      left: 0;
      right: 0;
      max-height: 260px;
      overflow-y: auto;
      background: var(--color-carbon-ink);
      border: 1px solid var(--color-highlighter-mint);
      border-top: none;
      z-index: 200;
      display: none;
    }

    .sr-search-results[data-open="true"] {
      display: block;
    }

    .sr-search-item {
      width: 100%;
      text-align: left;
      background: transparent;
      border: none;
      border-bottom: 1px solid var(--color-forest-charcoal);
      color: var(--color-topo-gray);
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 8px 10px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }

    .sr-search-item:hover,
    .sr-search-item:focus-visible {
      background: var(--color-forest-charcoal);
      color: var(--color-highlighter-mint);
      outline: none;
    }

    .sr-search-tag {
      color: var(--color-sage-stone);
      font-size: 10px;
      text-transform: uppercase;
      flex-shrink: 0;
    }

    .sr-nav {
      display: flex;
      align-items: center;
      gap: 5px;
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
      text-transform: uppercase;
      padding: 8px 10px;
      min-height: 36px;
      cursor: pointer;
      white-space: nowrap;
    }

    .sr-btn:hover {
      border-color: var(--color-highlighter-mint);
      color: var(--color-highlighter-mint);
    }

    .sr-btn[aria-pressed="true"],
    .sr-btn[aria-expanded="true"] {
      background: var(--color-forest-charcoal);
      border-color: var(--color-highlighter-mint);
      color: var(--color-highlighter-mint);
    }

    .sr-btn:focus-visible,
    .sr-mini-btn:focus-visible,
    .sr-mode-btn:focus-visible,
    .sr-zoom-btn:focus-visible {
      outline: 2px solid var(--color-highlighter-mint);
      outline-offset: 2px;
    }

    /* Top-Left Mode + Layer Control Strip */
    .sr-controls {
      position: fixed;
      top: 76px;
      left: 12px;
      z-index: 90;
      width: 318px;
      background: var(--color-topo-gray);
      border: 1px solid var(--color-forest-charcoal);
      color: var(--color-forest-charcoal);
    }

    .sr-controls[data-collapsed="true"] .sr-controls-body {
      display: none;
    }

    .sr-bar-head {
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      padding: 8px 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--color-forest-charcoal);
    }

    .sr-bar-title {
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      margin: 0;
    }

    .sr-mini-btn {
      background: transparent;
      border: 1px solid var(--color-sage-stone);
      color: var(--color-highlighter-mint);
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 700;
      padding: 3px 8px;
      cursor: pointer;
      text-transform: uppercase;
    }

    .sr-controls-body {
      padding: 10px;
    }

    .sr-sec-lbl {
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      color: var(--color-carbon-ink);
      border-bottom: 1px solid var(--color-sage-stone);
      padding-bottom: 3px;
      margin: 8px 0 6px 0;
    }

    .sr-sec-lbl:first-child {
      margin-top: 0;
    }

    .sr-mode-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px;
    }

    .sr-mode-btn {
      background: transparent;
      border: 1px solid var(--color-forest-charcoal);
      color: var(--color-forest-charcoal);
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      padding: 7px 6px;
      text-align: left;
      cursor: pointer;
    }

    .sr-mode-btn[aria-pressed="true"] {
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      border-color: var(--color-carbon-ink);
    }

    .sr-select {
      width: 100%;
      background: var(--color-topo-gray);
      color: var(--color-carbon-ink);
      border: 1px solid var(--color-forest-charcoal);
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 6px 8px;
      cursor: pointer;
    }

    .sr-check-list {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 4px 8px;
      margin-top: 4px;
    }

    .sr-check-lbl {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 10px;
      cursor: pointer;
      color: var(--color-forest-charcoal);
    }

    .sr-range-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-top: 6px;
      font-size: 10px;
    }

    .sr-range-row input[type="range"] {
      flex: 1;
      accent-color: var(--color-carbon-ink);
      cursor: pointer;
    }

    /* Bottom-Left Legend + Real H3 Dimensions */
    .sr-legend {
      position: fixed;
      left: 12px;
      bottom: 12px;
      z-index: 90;
      width: 318px;
      max-height: calc(100vh - 340px);
      overflow-y: auto;
      background: var(--color-topo-gray);
      border: 1px solid var(--color-forest-charcoal);
      color: var(--color-forest-charcoal);
    }

    .sr-legend[data-collapsed="true"] .sr-legend-body {
      display: none;
    }

    .sr-legend-body {
      padding: 10px;
    }

    .sr-stats {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 5px;
      margin-bottom: 8px;
    }

    .sr-stat-cell {
      border: 1px solid var(--color-sage-stone);
      padding: 5px 7px;
    }

    .sr-stat-val {
      display: block;
      font-size: 13px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--color-carbon-ink);
    }

    .sr-stat-lbl {
      display: block;
      font-size: 9px;
      text-transform: uppercase;
      color: var(--color-forest-charcoal);
    }

    .sr-legend-row {
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 10.5px;
      margin-bottom: 3px;
    }

    .sr-swatch {
      width: 12px;
      height: 12px;
      border: 1px solid var(--color-carbon-ink);
      flex-shrink: 0;
    }

    .sr-h3-geom-box {
      border: 1px solid var(--color-forest-charcoal);
      background: #d3dad6;
      padding: 7px 8px;
      margin-top: 8px;
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .sr-h3-geom-text {
      font-size: 10px;
      line-height: 1.30;
      color: var(--color-carbon-ink);
      font-variant-numeric: tabular-nums;
    }

    .sr-source {
      font-family: var(--font-serif-accent);
      font-size: 11.5px;
      color: var(--color-forest-charcoal);
      border-top: 1px solid var(--color-sage-stone);
      margin-top: 8px;
      padding-top: 6px;
    }

    /* Right Cell Inspector & Anomaly Directory Drawer */
    .sr-drawer {
      position: fixed;
      top: 76px;
      right: 12px;
      z-index: 95;
      width: 348px;
      max-height: calc(100vh - 150px);
      overflow-y: auto;
      background: var(--color-topo-gray);
      border: 1px solid var(--color-forest-charcoal);
      color: var(--color-forest-charcoal);
      display: none;
    }

    .sr-drawer[data-open="true"] {
      display: block;
    }

    .sr-drawer-body {
      padding: 10px 12px;
    }

    .sr-kv-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
      margin-bottom: 8px;
    }

    .sr-kv {
      border: 1px solid var(--color-sage-stone);
      padding: 5px 7px;
    }

    .sr-k {
      display: block;
      font-size: 9px;
      text-transform: uppercase;
      color: var(--color-forest-charcoal);
    }

    .sr-v {
      display: block;
      font-size: 12px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--color-carbon-ink);
      word-break: break-word;
    }

    .sr-anom-card {
      background: var(--color-carbon-ink);
      color: var(--color-topo-gray);
      border: 1px solid var(--color-carbon-ink);
      padding: 9px 10px;
      margin-top: 8px;
    }

    .sr-anom-title {
      color: var(--color-highlighter-mint);
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      margin-bottom: 4px;
    }

    .sr-anom-item {
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid var(--color-sage-stone);
      padding: 7px 8px;
      margin-bottom: 5px;
      cursor: pointer;
      font-family: var(--font-mono);
      font-size: 10px;
      color: var(--color-carbon-ink);
    }

    .sr-anom-item:hover {
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
    }

    /* Top-Right Zoom Buttons */
    .sr-zoom-stack {
      position: fixed;
      top: 76px;
      right: 12px;
      z-index: 88;
      display: flex;
      flex-direction: column;
      border: 1px solid var(--color-forest-charcoal);
      background: var(--color-topo-gray);
    }

    .sr-zoom-btn {
      width: 34px;
      height: 34px;
      background: var(--color-topo-gray);
      color: var(--color-forest-charcoal);
      border: none;
      border-bottom: 1px solid var(--color-forest-charcoal);
      font-family: var(--font-mono);
      font-size: 16px;
      font-weight: 700;
      cursor: pointer;
    }

    .sr-zoom-btn:last-child {
      border-bottom: none;
    }

    .sr-zoom-btn:hover {
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
    }

    /* Bottom-Right Live Metric Scale Bar & Coordinate Readout */
    .sr-bottom-right {
      position: fixed;
      right: 12px;
      bottom: 12px;
      z-index: 90;
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 6px;
    }

    .sr-scale-card {
      background: var(--color-topo-gray);
      border: 1px solid var(--color-forest-charcoal);
      padding: 6px 9px;
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 4px;
    }

    .sr-scale-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      width: 100%;
      gap: 10px;
      font-size: 10px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--color-carbon-ink);
    }

    .sr-scale-bar {
      height: 7px;
      border: 1px solid var(--color-carbon-ink);
      display: flex;
      background: var(--color-topo-gray);
    }

    .sr-scale-seg-dark {
      width: 50%;
      height: 100%;
      background: var(--color-carbon-ink);
    }

    .sr-scale-seg-mint {
      width: 50%;
      height: 100%;
      background: var(--color-highlighter-mint);
    }

    .sr-coord-bar {
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      border: 1px solid var(--color-forest-charcoal);
      padding: 6px 10px;
      font-size: 10px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }

    /* Floating Hover Tooltip */
    .sr-tooltip {
      position: fixed;
      z-index: 150;
      pointer-events: none;
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      border: 1px solid var(--color-sage-stone);
      padding: 7px 9px;
      font-size: 10.5px;
      line-height: 1.30;
      max-width: 280px;
      display: none;
      font-variant-numeric: tabular-nums;
    }

    .sr-loading {
      position: fixed;
      inset: 0;
      z-index: 500;
      background: var(--color-carbon-ink);
      color: var(--color-highlighter-mint);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 8px;
      font-size: 12px;
      text-transform: uppercase;
    }

    @media (max-width: 900px) {
      .sr-wordmark {
        font-size: 30px;
      }
      .sr-search-wrap {
        width: 100%;
        order: 2;
      }
      .sr-controls {
        top: 126px;
        width: calc(100vw - 24px);
      }
      .sr-legend {
        width: calc(100vw - 24px);
        bottom: 66px;
      }
      .sr-drawer {
        top: 126px;
        right: 12px;
        width: calc(100vw - 24px);
      }
      .sr-zoom-stack {
        top: 126px;
      }
      .sr-btn {
        min-height: 44px;
      }
    }
  </style>
</head>
<body>
  <div class="sr-loading" id="sr-loading">
    <div style="font-family: var(--font-display); font-size: 40px; line-height: 0.9;">ATLAS TELEKOM ID</div>
    <div>MEMUAT 47.888 POLIGON H3 RES-6 &amp; 514 BATAS KAB/KOTA...</div>
  </div>

  <canvas id="atlas-canvas" aria-label="Peta interaktif jaringan telekomunikasi Indonesia Uber H3 Resolusi 6"></canvas>

  <header class="sr-header" role="banner">
    <div class="sr-brand">
      <h1 class="sr-wordmark">ATLAS TELEKOM ID</h1>
      <div class="sr-subcaption">47.888 SEL H3 RES-6 | R SUDUT 3,82 KM (LUAS 37,98 KM2) | 514 KAB/KOTA | KELOMPOK 2</div>
    </div>
    <div class="sr-header-right">
      <div class="sr-search-wrap">
        <input type="text" id="sr-search" class="sr-search-input" placeholder="Cari Kab/Kota atau Provinsi..." aria-label="Cari Kabupaten, Kota, atau Provinsi" autocomplete="off" />
        <div id="sr-search-results" class="sr-search-results" role="listbox"></div>
      </div>
      <nav class="sr-nav" aria-label="Navigasi wilayah fokus">
        <button type="button" class="sr-btn" data-region="nasional" aria-pressed="true">NASIONAL</button>
        <button type="button" class="sr-btn" data-region="jabodetabek" aria-pressed="false">JABODETABEK</button>
        <button type="button" class="sr-btn" data-region="surabaya_madura" aria-pressed="false">SURABAYA-MADURA</button>
        <button type="button" class="sr-btn" data-region="bali" aria-pressed="false">BALI</button>
        <button type="button" class="sr-btn" data-region="kaltim_ikn" aria-pressed="false">KALTIM / IKN</button>
        <button type="button" class="sr-btn" data-region="papua_jayapura_pegunungan" aria-pressed="false">PAPUA</button>
        <button type="button" class="sr-btn" id="sr-open-anomalies">139 ANOMALI</button>
      </nav>
    </div>
  </header>

  <section class="sr-controls" id="sr-controls-panel" data-collapsed="false" aria-label="Mode warna dan lapisan peta">
    <div class="sr-bar-head">
      <h2 class="sr-bar-title">Mode Visualisasi &amp; Lapisan</h2>
      <button type="button" class="sr-mini-btn" id="sr-controls-toggle">TUTUP</button>
    </div>
    <div class="sr-controls-body">
      <div class="sr-sec-lbl">Mode Warna 47.888 Sel H3</div>
      <div class="sr-mode-grid">
        <button type="button" class="sr-mode-btn" data-mode="status" aria-pressed="true">1. Status QoS &amp; MNAR</button>
        <button type="button" class="sr-mode-btn" data-mode="speed" aria-pressed="false">2. Kecepatan Unduh</button>
        <button type="button" class="sr-mode-btn" data-mode="typology" aria-pressed="false">3. Tipologi Klaster</button>
        <button type="button" class="sr-mode-btn" data-mode="risk" aria-pressed="false">4. Risiko Terkalibrasi</button>
      </div>

      <div class="sr-sec-lbl">Peta Dasar (Nol Watermark)</div>
      <select id="sr-basemap-select" class="sr-select" aria-label="Pilih peta dasar">
        <option value="vec_light" selected>Vektor Topo Terang (100% Offline)</option>
        <option value="vec_dark">Vektor Carbon Ink (100% Offline)</option>
        <option value="esri_light">Esri Light Gray (Online)</option>
        <option value="esri_dark">Esri Dark Gray (Online)</option>
        <option value="esri_sat">Esri Satelit Imagery (Online)</option>
      </select>

      <div class="sr-sec-lbl">Lapisan Aktif</div>
      <div class="sr-check-list">
        <label class="sr-check-lbl"><input type="checkbox" id="chk-h3" checked /><span>47.888 Sel H3</span></label>
        <label class="sr-check-lbl"><input type="checkbox" id="chk-kab" checked /><span>514 Batas Kab/Kota</span></label>
        <label class="sr-check-lbl"><input type="checkbox" id="chk-anom" checked /><span>139 Anomali L2</span></label>
        <label class="sr-check-lbl"><input type="checkbox" id="chk-grid" checked /><span>Grid Koordinat</span></label>
      </div>
      <div class="sr-range-row">
        <span>OPASITAS H3: <strong id="lbl-opacity">80%</strong></span>
        <input type="range" id="rng-opacity" min="25" max="100" value="80" aria-label="Opasitas heksagon H3" />
      </div>
    </div>
  </section>

  <aside class="sr-legend" id="sr-legend-panel" data-collapsed="false" aria-label="Legenda dan dimensi riil H3">
    <div class="sr-bar-head">
      <h2 class="sr-bar-title">Legenda &amp; Skala Riil H3</h2>
      <button type="button" class="sr-mini-btn" id="sr-legend-toggle">TUTUP</button>
    </div>
    <div class="sr-legend-body">
      <div class="sr-stats">
        <div class="sr-stat-cell"><span class="sr-stat-val">47.888</span><span class="sr-stat-lbl">Total Sel H3 Res-6</span></div>
        <div class="sr-stat-cell"><span class="sr-stat-val">21.117 / 26.768</span><span class="sr-stat-lbl">Terukur / MNAR</span></div>
        <div class="sr-stat-cell"><span class="sr-stat-val">514</span><span class="sr-stat-lbl">Kabupaten / Kota</span></div>
        <div class="sr-stat-cell"><span class="sr-stat-val">139</span><span class="sr-stat-lbl">Anomali Lapis 2</span></div>
      </div>

      <div class="sr-sec-lbl" id="sr-legend-mode-title">Status QoS &amp; MNAR</div>
      <div id="sr-legend-items"></div>

      <div class="sr-h3-geom-box">
        <svg width="56" height="52" viewBox="0 0 60 56" aria-hidden="true" style="flex-shrink:0">
          <polygon points="16,4 44,4 56,28 44,52 16,52 4,28" fill="#161b13" stroke="#2d3329" stroke-width="1.5"/>
          <line x1="30" y1="28" x2="56" y2="28" stroke="#e2ffcc" stroke-width="1.6"/>
          <line x1="30" y1="28" x2="30" y2="4" stroke="#84907f" stroke-width="1.2" stroke-dasharray="2,2"/>
          <circle cx="30" cy="28" r="2.2" fill="#e2ffcc"/>
        </svg>
        <div class="sr-h3-geom-text">
          <strong>DIMENSI RIIL UBER H3 RES-6 (INDONESIA):</strong><br/>
          Radius sudut (R = sisi): <strong>3,82 km</strong> (3,47-4,08 km)<br/>
          Radius sisi datar (r): <strong>3,31 km</strong> | Diameter: <strong>~7,65 km</strong><br/>
          Luas heksagon median: <strong>37,98 km2</strong> (rata-rata 38,22)
        </div>
      </div>

      <div class="sr-source">
        Sumber: Ookla Speedtest 2025-2026, OpenCelliD MCC 510, Kontur Population, BPS 2025, HDX COD-AB.
      </div>
    </div>
  </aside>

  <div class="sr-zoom-stack" id="sr-zoom-stack">
    <button type="button" class="sr-zoom-btn" id="btn-zoom-in" aria-label="Perbesar peta">+</button>
    <button type="button" class="sr-zoom-btn" id="btn-zoom-out" aria-label="Perkecil peta">-</button>
    <button type="button" class="sr-zoom-btn" id="btn-zoom-reset" aria-label="Reset tampilan nasional" style="font-size:11px">ID</button>
  </div>

  <aside class="sr-drawer" id="sr-drawer" data-open="false" aria-label="Inspeksi detail sel H3 dan daftar anomali">
    <div class="sr-bar-head">
      <h2 class="sr-bar-title" id="sr-drawer-title">Inspeksi Sel H3</h2>
      <button type="button" class="sr-mini-btn" id="sr-drawer-close">TUTUP (ESC)</button>
    </div>
    <div class="sr-drawer-body" id="sr-drawer-body"></div>
  </aside>

  <div class="sr-bottom-right">
    <div class="sr-scale-card">
      <div class="sr-scale-top">
        <span id="sr-scale-label">200 km</span>
        <span style="color:#2d3329;font-weight:400">1 H3 &approx; 7,65 km</span>
      </div>
      <div class="sr-scale-bar" id="sr-scale-bar" style="width:120px">
        <div class="sr-scale-seg-dark"></div>
        <div class="sr-scale-seg-mint"></div>
      </div>
    </div>
    <div class="sr-coord-bar" id="sr-coord-bar" aria-live="polite">LAT -2.5000 | LON 118.0000 | Z4.7 | TERLIHAT: 47.888 SEL</div>
  </div>

  <div class="sr-tooltip" id="sr-tooltip" role="status"></div>

  <script id="atlas-payload-b64" type="text/plain">__PAYLOAD_B64__</script>
  <script>
    (function() {
      "use strict";

      var REGION_BOUNDS = __REGION_BOUNDS_JSON__;
      var TILE_URLS = {
        esri_light: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        esri_dark: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        esri_sat: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
      };

      var state = {
        data: null,
        buckets: new Map(),
        searchItems: [],
        centerLon: 118.0,
        centerLat: -2.5,
        zoom: 4.8,
        minZoom: 4.0,
        maxZoom: 13.5,
        colorMode: "status",
        basemap: "vec_light",
        showH3: true,
        showKab: true,
        showAnom: true,
        showGrid: true,
        h3Alpha: 0.80,
        selectedCell: -1,
        hoverCell: -1,
        tileCache: new Map(),
        visibleCount: 0,
        animId: null
      };

      var canvas = document.getElementById("atlas-canvas");
      var ctx = canvas.getContext("2d");
      var tooltipEl = document.getElementById("sr-tooltip");
      var coordBarEl = document.getElementById("sr-coord-bar");
      var scaleBarEl = document.getElementById("sr-scale-bar");
      var scaleLabelEl = document.getElementById("sr-scale-label");
      var drawerEl = document.getElementById("sr-drawer");
      var drawerTitleEl = document.getElementById("sr-drawer-title");
      var drawerBodyEl = document.getElementById("sr-drawer-body");
      var zoomStackEl = document.getElementById("sr-zoom-stack");

      function fmtId(num, dec) {
        if (num === null || num === undefined || isNaN(num)) return "-";
        var fixed = Number(num).toFixed(dec);
        var parts = fixed.split(".");
        parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
        return parts.length > 1 ? parts[0] + "," + parts[1] : parts[0];
      }

      function escHtml(str) {
        return String(str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }

      function lonToWorldX(lon, z) {
        return ((lon + 180.0) / 360.0) * 256.0 * Math.pow(2.0, z);
      }

      function latToWorldY(lat, z) {
        var clamped = Math.max(-85.0511, Math.min(85.0511, lat));
        var rad = (clamped * Math.PI) / 180.0;
        var y = (1.0 - Math.log(Math.tan(rad) + 1.0 / Math.cos(rad)) / Math.PI) / 2.0;
        return y * 256.0 * Math.pow(2.0, z);
      }

      function worldXToLon(wx, z) {
        return (wx / (256.0 * Math.pow(2.0, z))) * 360.0 - 180.0;
      }

      function worldYToLat(wy, z) {
        var n = Math.PI - (2.0 * Math.PI * wy) / (256.0 * Math.pow(2.0, z));
        return (180.0 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
      }

      function getViewportInfo() {
        var w = window.innerWidth;
        var h = window.innerHeight;
        var cx = lonToWorldX(state.centerLon, state.zoom);
        var cy = latToWorldY(state.centerLat, state.zoom);
        var x0 = cx - w / 2.0;
        var y0 = cy - h / 2.0;
        return {
          w: w,
          h: h,
          cx: cx,
          cy: cy,
          x0: x0,
          y0: y0,
          minLon: worldXToLon(x0, state.zoom),
          maxLon: worldXToLon(x0 + w, state.zoom),
          maxLat: worldYToLat(y0, state.zoom),
          minLat: worldYToLat(y0 + h, state.zoom)
        };
      }

      function screenToLonLat(sx, sy) {
        var vp = getViewportInfo();
        return {
          lon: worldXToLon(vp.x0 + sx, state.zoom),
          lat: worldYToLat(vp.y0 + sy, state.zoom)
        };
      }

      function hexColorForCell(i) {
        var d = state.data;
        var st = d.st[i];
        if (state.colorMode === "status") {
          if (st === 1) return "#c93b2b";
          if (st === 2) return "#d4821a";
          if (st === 3) return "#64748b";
          return "#2f6f52";
        }
        if (state.colorMode === "speed") {
          var dl = d.dl[i];
          if (dl === null || dl === undefined) return "#b7c2bc";
          if (dl < 15) return "#c4452b";
          if (dl < 25) return "#d48c29";
          if (dl < 40) return "#84907f";
          if (dl < 55) return "#3f6b52";
          return "#1d4230";
        }
        if (state.colorMode === "typology") {
          var tid = d.typ[i];
          if (tid < 0) return "#b7c2bc";
          var tname = d.typologies[tid] || "";
          if (tname.indexOf("Metro") !== -1) return "#1d4230";
          if (tname.indexOf("Adequate") !== -1) return "#3f6b52";
          if (tname.indexOf("Rural") !== -1) return "#d48c29";
          return "#c4452b";
        }
        // calibrated risk prob (0..1000 -> 0..100%)
        var rp = d.rp[i];
        if (rp < 0) return "#64748b";
        var p = rp / 10.0;
        if (p < 20) return "#2f6f52";
        if (p < 40) return "#6f8f63";
        if (p < 60) return "#d4a029";
        if (p < 80) return "#d96b27";
        return "#b82924";
      }

      function updateLegendDisplay() {
        var titleEl = document.getElementById("sr-legend-mode-title");
        var itemsEl = document.getElementById("sr-legend-items");
        var defs = {
          status: {
            title: "1. Status QoS & MNAR",
            items: [
              ["#2f6f52", "Terukur Memadai (>= 20 Mbps & <= 100 ms)"],
              ["#c93b2b", "Underperforming (< 20 Mbps / > 100 ms)"],
              ["#d4821a", "MNAR Berpenghuni Tanpa Uji Ookla (>=5)"],
              ["#64748b", "H3 BTS Tanpa Penduduk / Non-Uji"]
            ]
          },
          speed: {
            title: "2. Kecepatan Unduh (Mbps)",
            items: [
              ["#c4452b", "< 15 Mbps (Kritis)"],
              ["#d48c29", "15 - 25 Mbps (Rentan)"],
              ["#84907f", "25 - 40 Mbps (Menengah)"],
              ["#3f6b52", "40 - 55 Mbps (Baik)"],
              ["#1d4230", ">= 55 Mbps (Tinggi)"],
              ["#b7c2bc", "Tanpa Pengukuran Ookla >= 5 Uji (MNAR)"]
            ]
          },
          typology: {
            title: "3. Tipologi Klaster Operasional (K-Means)",
            items: [
              ["#1d4230", "High-Speed Metro (Ber-BTS Padat)"],
              ["#3f6b52", "Adequate Access (Unmapped-BTS / Semi-Urban)"],
              ["#d48c29", "High-Latency Rural / Transitional"],
              ["#c4452b", "Populated Blankspot / Critical Deficit"],
              ["#b7c2bc", "Sel MNAR / Tidak Masuk Klaster Terukur"]
            ]
          },
          risk: {
            title: "4. Probabilitas Risiko Terkalibrasi (OOF + MNAR)",
            items: [
              ["#2f6f52", "< 20% Risiko Rendah"],
              ["#6f8f63", "20% - 40% Risiko Sedang-Rendah"],
              ["#d4a029", "40% - 60% Zona Transisi"],
              ["#d96b27", "60% - 80% Risiko Tinggi"],
              ["#b82924", ">= 80% Risiko Sangat Tinggi"],
              ["#64748b", "Sel Tanpa Penduduk (Hanya BTS)"]
            ]
          }
        };
        var cfg = defs[state.colorMode];
        titleEl.textContent = cfg.title;
        itemsEl.innerHTML = cfg.items.map(function(row) {
          return '<div class="sr-legend-row"><span class="sr-swatch" style="background:' + row[0] + '"></span><span>' + escHtml(row[1]) + '</span></div>';
        }).join("") + '<div class="sr-legend-row" style="margin-top:4px"><span class="sr-swatch" style="background:transparent;border:2px solid #e11d48"></span><span>Garis Merah Tebal: 139 Anomali Konsensus Lapis 2</span></div>';
      }

      function updateScaleBar() {
        var metersPerPixel = (156543.03392 * Math.cos((state.centerLat * Math.PI) / 180.0)) / Math.pow(2.0, state.zoom);
        var targetPx = 115.0;
        var rawKm = (metersPerPixel * targetPx) / 1000.0;
        var niceValues = [0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000];
        var chosenKm = niceValues[niceValues.length - 1];
        for (var i = 0; i < niceValues.length; i++) {
          if (niceValues[i] >= rawKm * 0.65) {
            chosenKm = niceValues[i];
            break;
          }
        }
        var widthPx = Math.max(48, Math.min(190, Math.round((chosenKm * 1000.0) / metersPerPixel)));
        scaleBarEl.style.width = widthPx + "px";
        scaleLabelEl.textContent = (chosenKm < 1 ? "500 m" : fmtId(chosenKm, 0) + " km");
      }

      function drawOnlineTiles(vp) {
        var tpl = TILE_URLS[state.basemap];
        if (!tpl) return;
        var tz = Math.max(4, Math.min(16, Math.round(state.zoom)));
        var tileCount = Math.pow(2, tz);
        var scaleFactor = Math.pow(2, state.zoom - tz);
        var tileScreenSize = 256.0 * scaleFactor;
        var txMin = Math.floor(vp.x0 / tileScreenSize);
        var txMax = Math.floor((vp.x0 + vp.w) / tileScreenSize);
        var tyMin = Math.max(0, Math.floor(vp.y0 / tileScreenSize));
        var tyMax = Math.min(tileCount - 1, Math.floor((vp.y0 + vp.h) / tileScreenSize));

        for (var tx = txMin; tx <= txMax; tx++) {
          var wrappedX = ((tx % tileCount) + tileCount) % tileCount;
          for (var ty = tyMin; ty <= tyMax; ty++) {
            var key = state.basemap + "/" + tz + "/" + wrappedX + "/" + ty;
            var entry = state.tileCache.get(key);
            if (!entry) {
              var img = new Image();
              img.crossOrigin = "anonymous";
              entry = { img: img, status: "loading" };
              (function(k, e) {
                e.img.onload = function() {
                  e.status = "ok";
                  requestRender();
                };
                e.img.onerror = function() {
                  e.status = "err";
                };
              })(key, entry);
              img.src = tpl.replace("{z}", tz).replace("{y}", ty).replace("{x}", wrappedX);
              if (state.tileCache.size > 400) {
                var firstKey = state.tileCache.keys().next().value;
                state.tileCache.delete(firstKey);
              }
              state.tileCache.set(key, entry);
            }
            if (entry.status === "ok") {
              var sx = tx * tileScreenSize - vp.x0;
              var sy = ty * tileScreenSize - vp.y0;
              ctx.drawImage(entry.img, sx, sy, tileScreenSize + 0.6, tileScreenSize + 0.6);
            }
          }
        }
      }

      function drawGraticule(vp, isDark) {
        if (!state.showGrid) return;
        var step = state.zoom < 6.0 ? 5.0 : (state.zoom < 8.5 ? 1.0 : 0.25);
        ctx.save();
        ctx.strokeStyle = isDark ? "rgba(132, 144, 127, 0.22)" : "rgba(45, 51, 41, 0.16)";
        ctx.fillStyle = isDark ? "rgba(226, 255, 204, 0.55)" : "rgba(45, 51, 41, 0.60)";
        ctx.font = "10px 'JetBrains Mono', monospace";
        ctx.lineWidth = 1;

        var startLon = Math.floor(vp.minLon / step) * step;
        for (var lon = startLon; lon <= vp.maxLon + step; lon += step) {
          var sx = lonToWorldX(lon, state.zoom) - vp.x0;
          ctx.beginPath();
          ctx.moveTo(sx, 0);
          ctx.lineTo(sx, vp.h);
          ctx.stroke();
          if (sx > 20 && sx < vp.w - 40) {
            ctx.fillText(lon.toFixed(step < 1 ? 2 : 0) + "°E", sx + 4, vp.h - 8);
          }
        }
        var startLat = Math.floor(vp.minLat / step) * step;
        for (var lat = startLat; lat <= vp.maxLat + step; lat += step) {
          var sy = latToWorldY(lat, state.zoom) - vp.y0;
          ctx.beginPath();
          ctx.moveTo(0, sy);
          ctx.lineTo(vp.w, sy);
          ctx.stroke();
          if (sy > 70 && sy < vp.h - 20) {
            var labelLat = lat >= 0 ? lat.toFixed(step < 1 ? 2 : 0) + "°N" : Math.abs(lat).toFixed(step < 1 ? 2 : 0) + "°S";
            ctx.fillText(labelLat, vp.w - 52, sy - 4);
          }
        }
        ctx.restore();
      }

      function drawKabPolygons(vp, fillLand, strokeBorders, isDark) {
        var kabs = state.data.kabkota;
        ctx.save();
        ctx.lineJoin = "miter";
        for (var i = 0; i < kabs.length; i++) {
          var k = kabs[i];
          var b = k.bounds;
          if (b[2] < vp.minLon || b[0] > vp.maxLon || b[3] < vp.minLat || b[1] > vp.maxLat) continue;
          ctx.beginPath();
          for (var r = 0; r < k.rings.length; r++) {
            var ring = k.rings[r];
            for (var p = 0; p < ring.length; p += 2) {
              var sx = lonToWorldX(ring[p] / 10000.0, state.zoom) - vp.x0;
              var sy = latToWorldY(ring[p + 1] / 10000.0, state.zoom) - vp.y0;
              if (p === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            }
            ctx.closePath();
          }
          if (fillLand) {
            ctx.fillStyle = isDark ? "#21291d" : "#ced6d1";
            ctx.fill();
          }
          if (strokeBorders) {
            ctx.strokeStyle = isDark ? "rgba(132, 144, 127, 0.55)" : "rgba(45, 51, 41, 0.55)";
            ctx.lineWidth = state.zoom >= 7.0 ? 1.0 : 0.65;
            ctx.stroke();
          }
        }
        ctx.restore();
      }

      var renderQueued = false;
      function requestRender() {
        if (renderQueued) return;
        renderQueued = true;
        requestAnimationFrame(function() {
          renderQueued = false;
          render();
        });
      }

      function render() {
        if (!state.data) return;
        var dpr = window.devicePixelRatio || 1;
        var w = window.innerWidth;
        var h = window.innerHeight;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        var isDark = state.basemap === "vec_dark" || state.basemap === "esri_dark" || state.basemap === "esri_sat";
        ctx.fillStyle = isDark ? "#161b13" : "#dde2e4";
        ctx.fillRect(0, 0, w, h);

        var vp = getViewportInfo();
        var isVectorBase = state.basemap === "vec_light" || state.basemap === "vec_dark";

        if (!isVectorBase) {
          // Subtle offline landmass underneath while online tiles stream
          drawKabPolygons(vp, true, false, isDark);
          drawOnlineTiles(vp);
        } else {
          drawKabPolygons(vp, true, state.showKab, isDark);
        }

        drawGraticule(vp, isDark);

        if (!isVectorBase && state.showKab) {
          drawKabPolygons(vp, false, true, isDark);
        }

        var d = state.data;
        var n = d.n;
        var visible = 0;

        if (state.showH3) {
          ctx.save();
          ctx.globalAlpha = state.h3Alpha;
          var drawStroke = state.zoom >= 6.4;
          ctx.strokeStyle = isDark ? "rgba(22, 27, 19, 0.55)" : "rgba(45, 51, 41, 0.45)";
          ctx.lineWidth = state.zoom >= 8.5 ? 0.9 : 0.45;

          for (var i = 0; i < n; i++) {
            var clon = d.clon[i];
            var clat = d.clat[i];
            if (clon < vp.minLon - 0.1 || clon > vp.maxLon + 0.1 || clat < vp.minLat - 0.1 || clat > vp.maxLat + 0.1) continue;
            visible++;
            var baseIdx = i * 12;
            ctx.beginPath();
            for (var k = 0; k < 6; k++) {
              var vlat = d.hex[baseIdx + k * 2] / 10000.0;
              var vlon = d.hex[baseIdx + k * 2 + 1] / 10000.0;
              var sx = lonToWorldX(vlon, state.zoom) - vp.x0;
              var sy = latToWorldY(vlat, state.zoom) - vp.y0;
              if (k === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            }
            ctx.closePath();
            ctx.fillStyle = hexColorForCell(i);
            ctx.fill();
            if (drawStroke) ctx.stroke();
          }
          ctx.restore();
        } else {
          for (var j = 0; j < n; j++) {
            if (d.clon[j] >= vp.minLon - 0.1 && d.clon[j] <= vp.maxLon + 0.1 && d.clat[j] >= vp.minLat - 0.1 && d.clat[j] <= vp.maxLat + 0.1) visible++;
          }
        }
        state.visibleCount = visible;

        // Draw 139 Anomaly overlay clearly
        if (state.showAnom) {
          ctx.save();
          for (var a = 0; a < d.anomCells.length; a++) {
            var idx = d.anomCells[a];
            var aclon = d.clon[idx];
            var aclat = d.clat[idx];
            if (aclon < vp.minLon - 0.2 || aclon > vp.maxLon + 0.2 || aclat < vp.minLat - 0.2 || aclat > vp.maxLat + 0.2) continue;
            var ab = idx * 12;
            ctx.beginPath();
            for (var v = 0; v < 6; v++) {
              var ax = lonToWorldX(d.hex[ab + v * 2 + 1] / 10000.0, state.zoom) - vp.x0;
              var ay = latToWorldY(d.hex[ab + v * 2] / 10000.0, state.zoom) - vp.y0;
              if (v === 0) ctx.moveTo(ax, ay);
              else ctx.lineTo(ax, ay);
            }
            ctx.closePath();
            ctx.strokeStyle = "#e11d48";
            ctx.lineWidth = state.zoom >= 7.5 ? 2.2 : 1.6;
            ctx.stroke();

            if (state.zoom < 7.2) {
              var cxScreen = lonToWorldX(aclon, state.zoom) - vp.x0;
              var cyScreen = latToWorldY(aclat, state.zoom) - vp.y0;
              ctx.strokeStyle = "#e2ffcc";
              ctx.lineWidth = 1.4;
              ctx.strokeRect(cxScreen - 4, cyScreen - 4, 8, 8);
              ctx.fillStyle = "#e11d48";
              ctx.fillRect(cxScreen - 2.5, cyScreen - 2.5, 5, 5);
            }
          }
          ctx.restore();
        }

        // Highlight hover or selected cell + real radius measurement line when zoomed
        [state.hoverCell, state.selectedCell].forEach(function(cellIdx, order) {
          if (cellIdx < 0) return;
          var isSelected = order === 1;
          var b0 = cellIdx * 12;
          ctx.save();
          ctx.beginPath();
          var v0x = 0, v0y = 0;
          for (var m = 0; m < 6; m++) {
            var px = lonToWorldX(d.hex[b0 + m * 2 + 1] / 10000.0, state.zoom) - vp.x0;
            var py = latToWorldY(d.hex[b0 + m * 2] / 10000.0, state.zoom) - vp.y0;
            if (m === 0) {
              ctx.moveTo(px, py);
              v0x = px;
              v0y = py;
            } else {
              ctx.lineTo(px, py);
            }
          }
          ctx.closePath();
          ctx.strokeStyle = isSelected ? "#e2ffcc" : "#000000";
          ctx.lineWidth = isSelected ? 3.0 : 2.0;
          ctx.stroke();

          if (isSelected && state.zoom >= 7.5) {
            var ccx = lonToWorldX(d.clon[cellIdx], state.zoom) - vp.x0;
            var ccy = latToWorldY(d.clat[cellIdx], state.zoom) - vp.y0;
            var rCirc = Math.sqrt((2.0 * d.area[cellIdx]) / (3.0 * Math.sqrt(3.0)));
            ctx.beginPath();
            ctx.moveTo(ccx, ccy);
            ctx.lineTo(v0x, v0y);
            ctx.strokeStyle = "#e2ffcc";
            ctx.lineWidth = 1.8;
            ctx.stroke();
            ctx.fillStyle = "#161b13";
            ctx.fillRect(ccx + 6, ccy - 18, 92, 16);
            ctx.strokeStyle = "#e2ffcc";
            ctx.lineWidth = 1;
            ctx.strokeRect(ccx + 6, ccy - 18, 92, 16);
            ctx.fillStyle = "#e2ffcc";
            ctx.font = "bold 10px 'JetBrains Mono', monospace";
            ctx.fillText("R=" + fmtId(rCirc, 2) + " km", ccx + 10, ccy - 7);
          }
          ctx.restore();
        });

        updateScaleBar();
        coordBarEl.textContent =
          "LAT " + state.centerLat.toFixed(4) +
          " | LON " + state.centerLon.toFixed(4) +
          " | Z" + state.zoom.toFixed(1) +
          " | TERLIHAT: " + fmtId(state.visibleCount, 0) + " SEL";
      }

      function pointInHex(i, lon, lat) {
        var hex = state.data.hex;
        var b = i * 12;
        var inside = false;
        for (var k = 0, j = 5; k < 6; j = k++) {
          var yi = hex[b + k * 2] / 10000.0;
          var xi = hex[b + k * 2 + 1] / 10000.0;
          var yj = hex[b + j * 2] / 10000.0;
          var xj = hex[b + j * 2 + 1] / 10000.0;
          var intersect = (yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
          if (intersect) inside = !inside;
        }
        return inside;
      }

      function findCellAt(lon, lat) {
        var bx = Math.floor(lon * 10.0);
        var by = Math.floor(lat * 10.0);
        for (var dx = -1; dx <= 1; dx++) {
          for (var dy = -1; dy <= 1; dy++) {
            var arr = state.buckets.get((bx + dx) + "_" + (by + dy));
            if (!arr) continue;
            for (var k = 0; k < arr.length; k++) {
              if (pointInHex(arr[k], lon, lat)) return arr[k];
            }
          }
        }
        return -1;
      }

      function statusText(st) {
        if (st === 0) return "Terukur Memadai";
        if (st === 1) return "Underperforming (<20 Mbps / >100 ms)";
        if (st === 2) return "MNAR Berpenghuni (Tanpa Uji Ookla >=5)";
        return "H3 BTS Tanpa Penduduk";
      }

      function openCellInspector(i) {
        var d = state.data;
        state.selectedCell = i;
        var area = d.area[i];
        var rCirc = Math.sqrt((2.0 * area) / (3.0 * Math.sqrt(3.0)));
        var rIn = rCirc * (Math.sqrt(3.0) / 2.0);
        var typName = d.typ[i] >= 0 ? d.typologies[d.typ[i]] : "Unmeasured / Non-Klaster";
        var riskTxt = d.rp[i] >= 0 ? (d.rp[i] / 10.0).toFixed(1).replace(".", ",") + "%" : "Tidak Berlaku";

        drawerTitleEl.textContent = "INSPEKSI SEL " + d.h3[i];
        var htmlParts = [
          '<div class="sr-kv-grid">',
          '<div class="sr-kv"><span class="sr-k">Kabupaten / Kota</span><span class="sr-v">' + escHtml(d.adm2Names[d.a2[i]]) + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">Provinsi (Pulau)</span><span class="sr-v">' + escHtml(d.adm1Names[d.a1[i]]) + ' (' + escHtml(d.pulauNames[d.pl[i]]) + ')</span></div>',
          '<div class="sr-kv"><span class="sr-k">Status &amp; Kelas</span><span class="sr-v">' + escHtml(statusText(d.st[i])) + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">Tipologi Klaster</span><span class="sr-v">' + escHtml(typName) + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">Unduh / Unggah</span><span class="sr-v">' + (d.dl[i] !== null ? fmtId(d.dl[i], 1) + " / " + fmtId(d.ul[i], 1) + " Mbps" : "MNAR (Tanpa Uji)") + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">Latensi / Total Uji</span><span class="sr-v">' + (d.lat[i] !== null ? fmtId(d.lat[i], 1) + " ms / " + fmtId(d.tst[i], 0) + " uji" : "-") + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">BTS (Rasio LTE)</span><span class="sr-v">' + fmtId(d.bts[i], 0) + " BTS (" + Math.round(d.lte[i] * 100) + '%)</span></div>',
          '<div class="sr-kv"><span class="sr-k">Jarak ke BTS Terdekat</span><span class="sr-v">' + fmtId(d.dist[i], 1) + ' km</span></div>',
          '<div class="sr-kv"><span class="sr-k">Populasi (Urban/Rural)</span><span class="sr-v">' + fmtId(d.pop[i], 0) + " (" + (d.urb[i] === 1 ? "Urban" : "Rural") + ')</span></div>',
          '<div class="sr-kv"><span class="sr-k">Prob. Risiko Terkalibrasi</span><span class="sr-v">' + riskTxt + '</span></div>',
          '<div class="sr-kv"><span class="sr-k">Radius Riil H3 (R / r)</span><span class="sr-v">' + fmtId(rCirc, 2) + " km / " + fmtId(rIn, 2) + ' km</span></div>',
          '<div class="sr-kv"><span class="sr-k">Luas Riil Heksagon</span><span class="sr-v">' + fmtId(area, 2) + ' km2</span></div>',
          '</div>'
        ];

        var aIdx = d.anomIdx[i];
        if (aIdx >= 0) {
          var aRec = d.anomalies[aIdx];
          htmlParts.push(
            '<div class="sr-anom-card">',
            '<div class="sr-anom-title">AUDIT ANOMALI LAPIS 2 (' + escHtml(aRec.cat) + ')</div>',
            '<div><strong>Sub-Pola:</strong> ' + escHtml(aRec.sub) + '</div>',
            '<div style="margin-top:4px"><strong>Pemicu Z-Score:</strong> ' + escHtml(aRec.drv) + '</div>',
            '<div style="margin-top:4px"><strong>Skor IF / LOF:</strong> ' + escHtml(aRec.sc) + '</div>',
            '<div style="margin-top:4px"><strong>Vonis:</strong> <span style="color:#e2ffcc">' + escHtml(aRec.vrd) + '</span></div>',
            '<div style="margin-top:6px;line-height:1.35">' + escHtml(aRec.rsn) + '</div>',
            '</div>'
          );
        }

        drawerBodyEl.innerHTML = htmlParts.join("");
        drawerEl.setAttribute("data-open", "true");
        zoomStackEl.style.display = "none";
        requestRender();
      }

      function openAnomalyDirectory() {
        var d = state.data;
        drawerTitleEl.textContent = "DAFTAR 139 ANOMALI LAPIS 2";
        var listHtml = [
          '<div style="margin-bottom:8px;font-size:10.5px;">Klik salah satu sel anomali untuk langsung terbang ke lokasi dan melihat z-score pemicunya.</div>',
          '<input type="text" id="sr-anom-filter" class="sr-search-input" style="margin-bottom:8px;background:#dde2e4;color:#161b13;border-color:#2d3329" placeholder="Filter Kab/Kota, Provinsi, atau Sub-Pola..." />',
          '<div id="sr-anom-list"></div>'
        ];
        drawerBodyEl.innerHTML = listHtml.join("");
        drawerEl.setAttribute("data-open", "true");
        zoomStackEl.style.display = "none";

        var listEl = document.getElementById("sr-anom-list");
        var filterEl = document.getElementById("sr-anom-filter");
        function renderList(q) {
          var ql = (q || "").toLowerCase().trim();
          var items = d.anomalies.filter(function(a) {
            if (!ql) return true;
            return (a.loc + " " + a.sub + " " + a.cat + " " + a.h3).toLowerCase().indexOf(ql) !== -1;
          });
          listEl.innerHTML = items.map(function(a) {
            return '<button type="button" class="sr-anom-item" data-ci="' + a.ci + '"><strong>' + escHtml(a.loc) + '</strong> [' + escHtml(a.h3) + ']<br/><span>' + escHtml(a.sub) + ' | ' + escHtml(a.drv) + '</span></button>';
          }).join("");
          listEl.querySelectorAll(".sr-anom-item").forEach(function(btn) {
            btn.addEventListener("click", function() {
              var ci = parseInt(btn.getAttribute("data-ci"), 10);
              var lon = d.clon[ci], lat = d.clat[ci];
              flyTo(lon, lat, 10.2, function() { openCellInspector(ci); });
            });
          });
        }
        filterEl.addEventListener("input", function() { renderList(filterEl.value); });
        renderList("");
      }

      function closeDrawer() {
        drawerEl.setAttribute("data-open", "false");
        zoomStackEl.style.display = "flex";
        state.selectedCell = -1;
        requestRender();
      }

      function flyTo(targetLon, targetLat, targetZoom, onDone) {
        if (state.animId) cancelAnimationFrame(state.animId);
        var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (reduce) {
          state.centerLon = targetLon;
          state.centerLat = targetLat;
          state.zoom = Math.max(state.minZoom, Math.min(state.maxZoom, targetZoom));
          render();
          if (onDone) onDone();
          return;
        }
        var sLon = state.centerLon, sLat = state.centerLat, sZoom = state.zoom;
        var tZ = Math.max(state.minZoom, Math.min(state.maxZoom, targetZoom));
        var start = performance.now();
        var dur = 520;
        function step(now) {
          var t = Math.min(1.0, (now - start) / dur);
          var ease = 1.0 - Math.pow(1.0 - t, 3);
          state.centerLon = sLon + (targetLon - sLon) * ease;
          state.centerLat = sLat + (targetLat - sLat) * ease;
          state.zoom = sZoom + (tZ - sZoom) * ease;
          render();
          if (t < 1.0) {
            state.animId = requestAnimationFrame(step);
          } else {
            state.animId = null;
            if (onDone) onDone();
          }
        }
        state.animId = requestAnimationFrame(step);
      }

      function flyToBounds(bounds) {
        var minLon = bounds[0], minLat = bounds[1], maxLon = bounds[2], maxLat = bounds[3];
        var tLon = (minLon + maxLon) / 2.0;
        var tLat = (minLat + maxLat) / 2.0;
        var w = Math.max(320, window.innerWidth - 360);
        var h = Math.max(240, window.innerHeight - 160);
        var spanLon = Math.max(0.15, maxLon - minLon);
        var spanLat = Math.max(0.15, maxLat - minLat);
        var zx = Math.log2((w * 360.0) / (256.0 * spanLon));
        var zy = Math.log2((h * 170.0) / (256.0 * spanLat));
        flyTo(tLon, tLat, Math.min(11.0, Math.min(zx, zy) - 0.15));
      }

      function setupInteractions() {
        var dragging = false;
        var moved = false;
        var startX = 0, startY = 0;
        var startWorldX = 0, startWorldY = 0;

        canvas.addEventListener("pointerdown", function(e) {
          dragging = true;
          moved = false;
          startX = e.clientX;
          startY = e.clientY;
          startWorldX = lonToWorldX(state.centerLon, state.zoom);
          startWorldY = latToWorldY(state.centerLat, state.zoom);
          canvas.setPointerCapture(e.pointerId);
        });

        canvas.addEventListener("pointermove", function(e) {
          if (dragging) {
            var dx = e.clientX - startX;
            var dy = e.clientY - startY;
            if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
            state.centerLon = Math.max(92.0, Math.min(144.0, worldXToLon(startWorldX - dx, state.zoom)));
            state.centerLat = Math.max(-13.0, Math.min(8.5, worldYToLat(startWorldY - dy, state.zoom)));
            tooltipEl.style.display = "none";
            requestRender();
            return;
          }
          if (!state.data || !state.showH3) {
            tooltipEl.style.display = "none";
            return;
          }
          var ll = screenToLonLat(e.clientX, e.clientY);
          var ci = findCellAt(ll.lon, ll.lat);
          if (ci !== state.hoverCell) {
            state.hoverCell = ci;
            requestRender();
          }
          if (ci >= 0) {
            var d = state.data;
            var dlStr = d.dl[ci] !== null ? fmtId(d.dl[ci], 1) + " Mbps | " + fmtId(d.lat[ci], 1) + " ms" : "MNAR (Tanpa Uji Ookla)";
            var riskStr = d.rp[ci] >= 0 ? (d.rp[ci] / 10.0).toFixed(1).replace(".", ",") + "%" : "-";
            var anomBadge = d.anomIdx[ci] >= 0 ? '<div style="color:#ff8099;font-weight:700;margin-top:2px;">ANOMALI LAPIS 2: ' + escHtml(d.anomalies[d.anomIdx[ci]].sub) + "</div>" : "";
            tooltipEl.innerHTML =
              "<div><strong>" + escHtml(d.adm2Names[d.a2[ci]]) + "</strong> (" + escHtml(d.adm1Names[d.a1[ci]]) + ")</div>" +
              "<div>H3: " + escHtml(d.h3[ci]) + " | R=" + fmtId(Math.sqrt((2.0 * d.area[ci]) / (3.0 * Math.sqrt(3.0))), 2) + " km</div>" +
              "<div>" + dlStr + " | BTS: " + fmtId(d.bts[ci], 0) + "</div>" +
              "<div>Populasi: " + fmtId(d.pop[ci], 0) + " | Risiko: " + riskStr + "</div>" +
              anomBadge;
            tooltipEl.style.left = Math.min(window.innerWidth - 290, e.clientX + 14) + "px";
            tooltipEl.style.top = Math.min(window.innerHeight - 130, e.clientY + 14) + "px";
            tooltipEl.style.display = "block";
            canvas.style.cursor = "pointer";
          } else {
            tooltipEl.style.display = "none";
            canvas.style.cursor = "grab";
          }
        });

        canvas.addEventListener("pointerup", function(e) {
          if (!dragging) return;
          dragging = false;
          if (!moved && state.data) {
            var ll = screenToLonLat(e.clientX, e.clientY);
            var ci = findCellAt(ll.lon, ll.lat);
            if (ci >= 0) openCellInspector(ci);
          }
        });

        canvas.addEventListener("wheel", function(e) {
          e.preventDefault();
          var factor = e.deltaY < 0 ? 0.55 : -0.55;
          var newZoom = Math.max(state.minZoom, Math.min(state.maxZoom, state.zoom + factor));
          if (newZoom === state.zoom) return;
          var before = screenToLonLat(e.clientX, e.clientY);
          state.zoom = newZoom;
          var vpAfter = getViewportInfo();
          var wxNew = lonToWorldX(before.lon, state.zoom);
          var wyNew = latToWorldY(before.lat, state.zoom);
          var targetCenterWx = wxNew - (e.clientX - vpAfter.w / 2.0);
          var targetCenterWy = wyNew - (e.clientY - vpAfter.h / 2.0);
          state.centerLon = Math.max(92.0, Math.min(144.0, worldXToLon(targetCenterWx, state.zoom)));
          state.centerLat = Math.max(-13.0, Math.min(8.5, worldYToLat(targetCenterWy, state.zoom)));
          requestRender();
        }, { passive: false });

        window.addEventListener("resize", requestRender);
        window.addEventListener("keydown", function(e) {
          if (e.key === "Escape") closeDrawer();
        });

        document.querySelectorAll(".sr-mode-btn").forEach(function(btn) {
          btn.addEventListener("click", function() {
            state.colorMode = btn.getAttribute("data-mode");
            document.querySelectorAll(".sr-mode-btn").forEach(function(b) { b.setAttribute("aria-pressed", "false"); });
            btn.setAttribute("aria-pressed", "true");
            updateLegendDisplay();
            requestRender();
          });
        });

        document.getElementById("sr-basemap-select").addEventListener("change", function(e) {
          state.basemap = e.target.value;
          requestRender();
        });

        document.getElementById("chk-h3").addEventListener("change", function(e) { state.showH3 = e.target.checked; requestRender(); });
        document.getElementById("chk-kab").addEventListener("change", function(e) { state.showKab = e.target.checked; requestRender(); });
        document.getElementById("chk-anom").addEventListener("change", function(e) { state.showAnom = e.target.checked; requestRender(); });
        document.getElementById("chk-grid").addEventListener("change", function(e) { state.showGrid = e.target.checked; requestRender(); });
        document.getElementById("rng-opacity").addEventListener("input", function(e) {
          var v = parseInt(e.target.value, 10);
          state.h3Alpha = v / 100.0;
          document.getElementById("lbl-opacity").textContent = v + "%";
          requestRender();
        });

        document.querySelectorAll(".sr-nav .sr-btn[data-region]").forEach(function(btn) {
          btn.addEventListener("click", function() {
            var key = btn.getAttribute("data-region");
            document.querySelectorAll(".sr-nav .sr-btn[data-region]").forEach(function(b) { b.setAttribute("aria-pressed", "false"); });
            btn.setAttribute("aria-pressed", "true");
            if (key === "nasional") flyTo(118.0, -2.5, 4.8);
            else if (REGION_BOUNDS[key]) flyToBounds(REGION_BOUNDS[key]);
          });
        });

        document.getElementById("btn-zoom-in").addEventListener("click", function() { flyTo(state.centerLon, state.centerLat, state.zoom + 0.9); });
        document.getElementById("btn-zoom-out").addEventListener("click", function() { flyTo(state.centerLon, state.centerLat, state.zoom - 0.9); });
        document.getElementById("btn-zoom-reset").addEventListener("click", function() { flyTo(118.0, -2.5, 4.8); });
        document.getElementById("sr-drawer-close").addEventListener("click", closeDrawer);
        document.getElementById("sr-open-anomalies").addEventListener("click", openAnomalyDirectory);

        function bindPanelToggle(btnId, panelId, defaultCollapsedMobile) {
          var p = document.getElementById(panelId);
          var b = document.getElementById(btnId);
          if (defaultCollapsedMobile && window.innerWidth <= 900) {
            p.setAttribute("data-collapsed", "true");
            b.textContent = "BUKA";
          }
          b.addEventListener("click", function() {
            var c = p.getAttribute("data-collapsed") === "true";
            p.setAttribute("data-collapsed", c ? "false" : "true");
            b.textContent = c ? "TUTUP" : "BUKA";
          });
        }
        bindPanelToggle("sr-controls-toggle", "sr-controls-panel", true);
        bindPanelToggle("sr-legend-toggle", "sr-legend-panel", true);

        var searchInput = document.getElementById("sr-search");
        var searchResults = document.getElementById("sr-search-results");
        function renderSearch(q) {
          var ql = (q || "").trim().toLowerCase();
          if (!ql) {
            searchResults.setAttribute("data-open", "false");
            return;
          }
          var hits = state.searchItems.filter(function(it) {
            return it.q.indexOf(ql) !== -1;
          }).slice(0, 14);
          if (hits.length === 0) {
            searchResults.innerHTML = '<div class="sr-search-item" style="cursor:default;color:#84907f">Tidak ada wilayah cocok.</div>';
          } else {
            searchResults.innerHTML = hits.map(function(h, idx) {
              return '<button type="button" class="sr-search-item" data-hit="' + idx + '"><span>' + escHtml(h.label) + '</span><span class="sr-search-tag">' + escHtml(h.kind) + '</span></button>';
            }).join("");
            searchResults.querySelectorAll(".sr-search-item[data-hit]").forEach(function(el) {
              el.addEventListener("click", function() {
                var hit = hits[parseInt(el.getAttribute("data-hit"), 10)];
                searchInput.value = hit.label;
                searchResults.setAttribute("data-open", "false");
                flyToBounds(hit.bounds);
              });
            });
          }
          searchResults.setAttribute("data-open", "true");
        }
        searchInput.addEventListener("input", function() { renderSearch(searchInput.value); });
        searchInput.addEventListener("focus", function() { if (searchInput.value.trim()) renderSearch(searchInput.value); });
        document.addEventListener("click", function(e) {
          if (!e.target.closest(".sr-search-wrap")) searchResults.setAttribute("data-open", "false");
        });
      }

      async function boot() {
        var b64 = document.getElementById("atlas-payload-b64").textContent.trim();
        var binStr = atob(b64);
        var bytes = new Uint8Array(binStr.length);
        for (var i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
        var ds = new DecompressionStream("gzip");
        var decompressed = new Blob([bytes]).stream().pipeThrough(ds);
        var data = await new Response(decompressed).json();

        state.data = data;
        for (var c = 0; c < data.n; c++) {
          var bx = Math.floor(data.clon[c] * 10.0);
          var by = Math.floor(data.clat[c] * 10.0);
          var key = bx + "_" + by;
          var bucket = state.buckets.get(key);
          if (!bucket) {
            bucket = [];
            state.buckets.set(key, bucket);
          }
          bucket.push(c);
        }

        var items = [];
        data.provinces.forEach(function(p) {
          items.push({ label: p.name, kind: "PROV", bounds: p.bounds, q: p.name.toLowerCase() });
        });
        data.kabkota.forEach(function(k) {
          items.push({ label: k.name + " (" + k.prov + ")", kind: "KAB/KOTA", bounds: k.bounds, q: (k.name + " " + k.prov).toLowerCase() });
        });
        state.searchItems = items;

        setupInteractions();
        updateLegendDisplay();
        render();
        document.getElementById("sr-loading").style.display = "none";
      }

      boot().catch(function(err) {
        var el = document.getElementById("sr-loading");
        el.innerHTML = "<div>GAGAL MEMUAT PAYLOAD ATLAS: " + escHtml(String(err)) + "</div>";
      });
    })();
  </script>
</body>
</html>
"""


def _extract_polygon_rings(geom, scale: int = 10000) -> list[list[int]]:
    rings: list[list[int]] = []
    if geom is None or geom.is_empty:
        return rings
    gtype = geom.geom_type
    polys = [geom] if gtype == "Polygon" else list(geom.geoms) if gtype == "MultiPolygon" else []
    for poly in polys:
        coords = list(poly.exterior.coords)
        flat: list[int] = []
        for lon, lat in coords:
            flat.append(int(round(lon * scale)))
            flat.append(int(round(lat * scale)))
        if len(flat) >= 6:
            rings.append(flat)
    return rings


def build_independent_atlas(
    produced_dir: Path = PRODUCED_DIR,
    refined_dir: Path = REFINED_DIR,
    out_html: Path | None = None,
) -> dict:
    """Build standalone 47,888-cell San Rita Canvas Atlas HTML with offline vector & Esri basemaps."""
    produced_dir = Path(produced_dir)
    refined_dir = Path(refined_dir)
    out_path = Path(out_html) if out_html is not None else produced_dir / "maps" / "atlas_interaktif_h3_indonesia.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h3_full = pd.read_parquet(produced_dir / "dataset_h3_full.parquet")
    kabkota = pd.read_parquet(produced_dir / "dataset_kabkota_final.parquet")
    h3_clust = pd.read_parquet(produced_dir / "clustering_h3_results.parquet")
    oof_df = pd.read_parquet(produced_dir / "classification_h3_predictions.parquet")
    mnar_df = pd.read_parquet(produced_dir / "nowcasting_mnar_predictions.parquet")
    admin2_gdf = gpd.read_parquet(refined_dir / "codab_admin2_514.parquet")
    anom_audit_df = build_anomaly_audit_records(produced_dir)

    df = h3_full.merge(
        h3_clust[["h3_index", "operational_typology"]],
        on="h3_index",
        how="left",
        validate="one_to_one",
    )
    meas_risk = oof_df[["h3_index", "oof_prob"]].rename(columns={"oof_prob": "risk_prob"})
    mnar_risk = mnar_df[["h3_index", "risk_prob_underperforming"]].rename(columns={"risk_prob_underperforming": "risk_prob"})
    all_risk = pd.concat([meas_risk, mnar_risk], ignore_index=True)
    df = df.merge(all_risk, on="h3_index", how="left", validate="one_to_one")

    adm1_names = sorted(df["adm1_name"].dropna().unique().tolist())
    adm2_names = sorted(df["adm2_name"].dropna().unique().tolist())
    pulau_names = sorted(df["pulau"].dropna().unique().tolist())
    typologies = sorted(h3_clust["operational_typology"].dropna().unique().tolist())

    adm1_map = {v: idx for idx, v in enumerate(adm1_names)}
    adm2_map = {v: idx for idx, v in enumerate(adm2_names)}
    pulau_map = {v: idx for idx, v in enumerate(pulau_names)}
    typ_map = {v: idx for idx, v in enumerate(typologies)}

    h3_to_cell_idx = {h: idx for idx, h in enumerate(df["h3_index"].tolist())}
    anom_lookup: dict[str, int] = {}
    anomalies_payload: list[dict] = []
    anom_cells_indices: list[int] = []
    for _, ar in anom_audit_df.iterrows():
        h_id = str(ar["h3_index"])
        ci = h3_to_cell_idx[h_id]
        anom_lookup[h_id] = len(anomalies_payload)
        anom_cells_indices.append(ci)
        anomalies_payload.append({
            "ci": int(ci),
            "h3": h_id,
            "loc": f"{ar['adm2_name']} ({ar['adm1_name']})",
            "cat": str(ar["anomaly_category"]),
            "sub": str(ar["sub_pattern"]),
            "drv": str(ar["drivers_top2"]),
            "sc": f"IF={ar['iforest_score']:.4f}, LOF={ar['lof_score']:.4f}",
            "vrd": str(ar["verdict"]),
            "rsn": str(ar["alasan_ringkas"]),
        })

    hex_coords: list[int] = []
    for h_id in df["h3_index"].tolist():
        bnd = h3.cell_to_boundary(str(h_id))
        for lat, lon in bnd:
            hex_coords.append(int(round(lat * 10000)))
            hex_coords.append(int(round(lon * 10000)))

    # Cell status encoding: 0=adequate measured, 1=underperforming measured, 2=MNAR populated, 3=uninhabited BTS
    is_meas = df["is_measured_ookla"].to_numpy() == 1
    is_mnar = df["is_populated_mnar"].to_numpy() == 1
    is_under = df["target_underperforming"].fillna(0).to_numpy() == 1
    st_arr = np.where(is_meas, np.where(is_under, 1, 0), np.where(is_mnar, 2, 3)).astype(int).tolist()

    dl_arr = [round(float(v), 1) if pd.notna(v) else None for v in df["avg_d_mbps"]]
    ul_arr = [round(float(v), 1) if pd.notna(v) else None for v in df["avg_u_mbps"]]
    lat_arr = [round(float(v), 1) if pd.notna(v) else None for v in df["avg_lat_ms"]]
    tst_arr = [int(v) if pd.notna(v) else 0 for v in df["total_tests"]]
    rp_arr = [int(round(float(v) * 1000)) if pd.notna(v) else -1 for v in df["risk_prob"]]
    typ_arr = [typ_map[str(v)] if pd.notna(v) else -1 for v in df["operational_typology"]]
    anom_idx_arr = [anom_lookup.get(str(h), -1) for h in df["h3_index"]]

    # Admin2 polygons for vector basemaps + boundary overlay + search
    adm2_geo = admin2_gdf[["adm2_pcode", "adm2_name", "adm1_name", "geometry"]].merge(
        kabkota[["adm2_pcode"]], on="adm2_pcode", how="inner"
    )
    adm2_geo["geometry"] = set_precision(adm2_geo.geometry.simplify(0.008, preserve_topology=True).values, grid_size=1e-4)
    kab_payload: list[dict] = []
    prov_bounds: dict[str, list[float]] = {}
    for _, kr in adm2_geo.iterrows():
        minx, miny, maxx, maxy = kr.geometry.bounds
        b = [round(float(minx), 4), round(float(miny), 4), round(float(maxx), 4), round(float(maxy), 4)]
        kab_payload.append({
            "name": str(kr["adm2_name"]),
            "prov": str(kr["adm1_name"]),
            "bounds": b,
            "rings": _extract_polygon_rings(kr.geometry),
        })
        pname = str(kr["adm1_name"])
        if pname not in prov_bounds:
            prov_bounds[pname] = list(b)
        else:
            pb = prov_bounds[pname]
            prov_bounds[pname] = [min(pb[0], b[0]), min(pb[1], b[1]), max(pb[2], b[2]), max(pb[3], b[3])]

    provinces_payload = [{"name": k, "bounds": v} for k, v in sorted(prov_bounds.items())]

    region_bounds: dict[str, list[float]] = {}
    for rkey in ZOOM_REGIONS_5:
        sub = df.loc[select_zoom_region_mask(df, rkey)]
        if len(sub) > 0:
            region_bounds[rkey] = [
                round(float(sub["center_lon"].min()) - 0.15, 4),
                round(float(sub["center_lat"].min()) - 0.15, 4),
                round(float(sub["center_lon"].max()) + 0.15, 4),
                round(float(sub["center_lat"].max()) + 0.15, 4),
            ]

    payload = {
        "n": int(len(df)),
        "h3": df["h3_index"].astype(str).tolist(),
        "clon": [round(float(v), 4) for v in df["center_lon"]],
        "clat": [round(float(v), 4) for v in df["center_lat"]],
        "area": [round(float(v), 2) for v in df["h3_area_km2"]],
        "hex": hex_coords,
        "a1": [adm1_map[str(v)] for v in df["adm1_name"]],
        "a2": [adm2_map[str(v)] for v in df["adm2_name"]],
        "pl": [pulau_map[str(v)] for v in df["pulau"]],
        "urb": df["is_urban"].astype(int).tolist(),
        "st": st_arr,
        "dl": dl_arr,
        "ul": ul_arr,
        "lat": lat_arr,
        "tst": tst_arr,
        "bts": df["bts_count"].astype(int).tolist(),
        "dist": [round(float(v), 1) for v in df["dist_nearest_bts_km"]],
        "lte": [round(float(v), 2) for v in df["lte_plus_ratio"]],
        "pop": [int(round(float(v))) for v in df["population_total"]],
        "typ": typ_arr,
        "rp": rp_arr,
        "anomIdx": anom_idx_arr,
        "anomCells": anom_cells_indices,
        "anomalies": anomalies_payload,
        "adm1Names": adm1_names,
        "adm2Names": adm2_names,
        "pulauNames": pulau_names,
        "typologies": typologies,
        "kabkota": kab_payload,
        "provinces": provinces_payload,
    }

    gz_bytes = gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=9)
    b64_payload = base64.b64encode(gz_bytes).decode("ascii")

    final_html = (
        _ATLAS_HTML_TEMPLATE
        .replace("__PAYLOAD_B64__", b64_payload)
        .replace("__REGION_BOUNDS_JSON__", json.dumps(region_bounds))
    )
    out_path.write_text(final_html, encoding="utf-8")

    return {
        "path": str(out_path),
        "total_h3_cells": int(len(df)),
        "kabkota_count": int(len(kab_payload)),
        "anomalies_count": int(len(anomalies_payload)),
        "gzip_kb": round(len(gz_bytes) / 1024.0, 1),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    summary = build_independent_atlas()
    print(json.dumps(summary, indent=2))
