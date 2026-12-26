"""Pune AOI ingest pipeline: real Copernicus Sentinel-2 L2A (B02,B03,B04,B08 @ 10m)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from tqdm import tqdm

from ai.base.models.s2_adapter import infer_s2_tile, map_s2_to_spectral_positions

STAC_SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
BAND_ASSETS: list[tuple[str, str]] = [
    ("B02", "blue"),
    ("B03", "green"),
    ("B04", "red"),
    ("B08", "nir"),
]
MAX_CLOUD_PCT = 20.0
PUNE_RAW_DIR = Path("ai/base/data/raw/pune")
PUNE_RESULTS_PATH = Path("ai/base/results/pune.json")

# 5 AOIs around Pune, Maharashtra, India (lon_min, lat_min, lon_max, lat_max in WGS84)
PUNE_AOIS: list[dict[str, Any]] = [
    {
        "aoi_id": "pune_khadakwasla",
        "name": "Khadakwasla Dam",
        "bbox": [73.75, 18.41, 73.79, 18.45],
    },
    {
        "aoi_id": "pune_hinjewadi",
        "name": "Hinjewadi IT Park",
        "bbox": [73.71, 18.57, 73.75, 18.61],
    },
    {
        "aoi_id": "pune_lohegaon",
        "name": "Lohegaon Airbase Corridor",
        "bbox": [73.90, 18.56, 73.94, 18.60],
    },
    {
        "aoi_id": "pune_mulshi",
        "name": "Mulshi Valley",
        "bbox": [73.50, 18.48, 73.54, 18.52],
    },
    {
        "aoi_id": "pune_chakan",
        "name": "Chakan Industrial Zone",
        "bbox": [73.84, 18.74, 73.88, 18.78],
    },
]


def _search_best_s2_scene(bbox: list[float], *, limit: int = 10) -> dict[str, Any] | None:
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": "2024-11-01T00:00:00Z/2025-05-31T23:59:59Z",
        "limit": limit,
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }
    resp = requests.post(STAC_SEARCH_URL, json=payload, timeout=30)
    resp.raise_for_status()
    features = resp.json().get("features", [])
    if not features:
        return None
    return features[0]


def _read_aoi_geotiff(scene: dict[str, Any], bbox: list[float], out_tif: Path) -> dict[str, Any]:
    assets = scene["assets"]
    band_arrays: list[np.ndarray] = []
    profile: dict[str, Any] | None = None
    crs_str = ""

    for band_name, asset_key in BAND_ASSETS:
        href = assets[asset_key]["href"]
        with rasterio.open(href) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
            win = from_bounds(left, bottom, right, top, transform=src.transform)
            win = win.round_offsets().round_lengths()
            data = src.read(1, window=win, boundless=True, fill_value=0)
            band_arrays.append(data.astype(np.uint16, copy=False))
            if profile is None:
                win_transform = src.window_transform(win)
                crs_str = str(src.crs)
                profile = {
                    "driver": "GTiff",
                    "height": int(data.shape[0]),
                    "width": int(data.shape[1]),
                    "count": 4,
                    "dtype": "uint16",
                    "crs": src.crs,
                    "transform": win_transform,
                    "compress": "deflate",
                }

    assert profile is not None
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", **profile) as dst:
        for i, (band_name, _) in enumerate(BAND_ASSETS, start=1):
            dst.write(band_arrays[i - 1], i)
            dst.set_band_description(i, band_name)

    cube = np.stack(band_arrays, axis=0)
    return {
        "cube": cube,
        "crs": crs_str,
        "height": int(cube.shape[1]),
        "width": int(cube.shape[2]),
    }


def render_false_color_png(tif_path: Path) -> bytes:
    """Render NIR-Red-Green (B08, B04, B03) false-colour PNG from a real 4-band S2 GeoTIFF."""
    with rasterio.open(tif_path) as src:
        # Bands in GeoTIFF are 1=B02, 2=B03, 3=B04, 4=B08
        nir = src.read(4).astype(np.float32)
        red = src.read(3).astype(np.float32)
        green = src.read(2).astype(np.float32)

    rgb = np.stack([nir, red, green], axis=-1)
    out = np.zeros_like(rgb, dtype=np.uint8)
    for ch in range(3):
        band = rgb[:, :, ch]
        valid = band[band > 0]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
        out[:, :, ch] = (scaled * 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(out, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    results: list[dict[str, Any]] = []
    PUNE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    PUNE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(
        PUNE_AOIS,
        desc="pune S2 ingest",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    )
    for aoi in pbar:
        aoi_id = aoi["aoi_id"]
        bbox = aoi["bbox"]
        aoi_dir = PUNE_RAW_DIR / aoi_id
        aoi_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = aoi_dir / "manifest.json"
        tif_path = aoi_dir / "s2_l2a.tif"

        scene = _search_best_s2_scene(bbox)
        if scene is None:
            manifest = {
                "aoi_id": aoi_id,
                "name": aoi["name"],
                "bbox_wgs84": bbox,
                "status": "skipped",
                "skip_reason": "no_scene_found",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            results.append(manifest)
            continue

        props = scene.get("properties", {})
        cloud_cover = float(props.get("eo:cloud_cover", 100.0))
        scene_date = str(props.get("datetime", ""))[:10]
        scene_id = str(scene.get("id", ""))

        if cloud_cover > MAX_CLOUD_PCT:
            manifest = {
                "aoi_id": aoi_id,
                "name": aoi["name"],
                "bbox_wgs84": bbox,
                "scene_id": scene_id,
                "date": scene_date,
                "cloud_cover": cloud_cover,
                "status": "skipped",
                "skip_reason": f"cloud_cover_{cloud_cover:.2f}pct_gt_{MAX_CLOUD_PCT:.0f}pct",
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            results.append(manifest)
            continue

        read_info = _read_aoi_geotiff(scene, bbox, tif_path)
        inference = infer_s2_tile(read_info["cube"])
        manifest = {
            "aoi_id": aoi_id,
            "name": aoi["name"],
            "bbox_wgs84": bbox,
            "scene_id": scene_id,
            "date": scene_date,
            "cloud_cover": cloud_cover,
            "crs": read_info["crs"],
            "resolution_m": 10,
            "bands": [b for b, _ in BAND_ASSETS],
            "shape": [4, read_info["height"], read_info["width"]],
            "geotiff": str(tif_path),
            "status": "ingested",
            "inference": inference,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        results.append(manifest)
        pbar.set_postfix(aoi=aoi_id, cloud=f"{cloud_cover:.1f}%", conf=f"{inference['mean_confidence']:.3f}")

    summary = {
        "source": "Copernicus Sentinel-2 L2A (Element84 Earth Search STAC)",
        "max_cloud_pct": MAX_CLOUD_PCT,
        "spectral_mapping": map_s2_to_spectral_positions(),
        "aois": results,
    }
    PUNE_RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("aoi_id           | status   | date       | cloud% | conf   | measured/imputed")
    print("-----------------+----------+------------+--------+--------+-----------------")
    for r in results:
        if r["status"] == "ingested":
            inf = r["inference"]
            m = inf["spectral_mapping"]
            print(
                f"{r['aoi_id']:<16} | ingested | {r['date']} | {r['cloud_cover']:5.2f}% | "
                f"{inf['mean_confidence']:.4f} | {m['measured_count']}/{m['imputed_count']}"
            )
        else:
            print(f"{r['aoi_id']:<16} | skipped  | {r.get('date','-'):<10} | {r.get('cloud_cover',0.0):5.2f}% | -      | {r['skip_reason']}")
    print(f"Saved {PUNE_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
