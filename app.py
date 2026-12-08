"""Aligned CAD-mask to real-photo presence demo, started with Streamlit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st


st.set_page_config(page_title="CAD part presence check", layout="wide")
st.title("CAD ↔ real part presence check")
st.caption("Compares mapped CAD mask regions with the corresponding real-photo regions and highlights missing parts.")


def image_from_bytes(raw: bytes, flags: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flags)
    if image is None:
        raise ValueError("Could not decode one of the selected images.")
    return image


def load_parts(raw: bytes) -> list[dict[str, Any]]:
    """Find Name/StencilValue records nested anywhere in the supplied JSON."""
    parsed = json.loads(raw.decode("utf-8-sig"))
    found: list[dict[str, Any]] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            keys = {str(k).casefold(): k for k in item}
            name_key = keys.get("name") or keys.get("partname")
            value_key = keys.get("stencilvalue") or keys.get("pixelvalue")
            if name_key is not None and value_key is not None:
                try:
                    found.append({"name": str(item[name_key]), "value": int(item[value_key])})
                except (TypeError, ValueError):
                    pass
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(parsed)
    unique = {(part["name"], part["value"]): part for part in found}
    return sorted(unique.values(), key=lambda part: (part["name"].casefold(), part["value"]))


def mask_label_plane(mask: np.ndarray) -> np.ndarray:
    """Convert grayscale or single-channel-color BMP label masks to scalar IDs."""
    if mask.ndim == 2:
        return mask
    channels = mask[..., :3]
    if np.array_equal(channels[..., 0], channels[..., 1]) and np.array_equal(channels[..., 1], channels[..., 2]):
        return channels[..., 0]
    active = [channel for channel in range(3) if np.any(channels[..., channel] != 0)]
    if len(active) == 1:
        return channels[..., active[0]]
    # Some exporters put each scalar ID in one color channel and zero the others.
    # Preserve the active scalar per pixel; this also supports mixed-channel masks.
    scalar = np.zeros(channels.shape[:2], dtype=np.uint32)
    for channel in range(3):
        other_channels = np.delete(channels, channel, axis=2)
        single_channel_pixel = np.all(other_channels == 0, axis=2)
        scalar[single_channel_pixel] = channels[..., channel][single_channel_pixel]
    if np.any(scalar):
        return scalar
    # Last fallback for masks where a pixel value is packed as RGB.
    rgb = cv2.cvtColor(channels, cv2.COLOR_BGR2RGB).astype(np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def component_regions(label_plane: np.ndarray, value: int, min_area: int):
    """Return drawable connected regions; a stencil value may have several fragments."""
    binary = (label_plane == value).astype(np.uint8)
    pixel_count = int(binary.sum())
    if pixel_count == 0:
        return 0, []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    regions = []
    for idx in range(1, count):
        x, y, w, h, area = map(int, stats[idx])
        if area < max(20, min_area) or w < 10 or h < 10:
            continue
        component = labels[y:y+h, x:x+w] == idx
        regions.append((x, y, w, h, component, area))
    return pixel_count, regions


def presence_score(gray_region: np.ndarray, edge_region: np.ndarray) -> tuple[float, float, float]:
    """Score texture/edge evidence inside an expected aligned part-mask region."""
    values = gray_region.astype(np.float32)
    texture = float(values.std()) if values.size else 0.0
    edge_fraction = float(np.count_nonzero(edge_region)) / max(1, edge_region.size)
    score = min(1.0, max(texture / 20.0, edge_fraction / 0.04))
    return score, texture, edge_fraction


def report_image(cad_overlay: np.ndarray, real_overlay: np.ndarray, results: list[dict]) -> bytes:
    panel_width = 1200
    scale = panel_width / max(cad_overlay.shape[1], real_overlay.shape[1])
    panel_height = int(max(cad_overlay.shape[0], real_overlay.shape[0]) * scale)
    header_height = 145
    canvas = np.full((panel_height + header_height, panel_width * 2 + 40, 3), 248, dtype=np.uint8)
    present = sum(row["Status"] == "Present" for row in results)
    absent = [row["Part"] for row in results if row["Status"] == "Absent"]
    unobservable = sum(row["Status"] == "Not visible in CAD mask" for row in results)
    too_small = sum(row["Status"] == "Too small to inspect" for row in results)
    cv2.putText(canvas, "CAD PART PRESENCE CHECK", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 35, 45), 2, cv2.LINE_AA)
    summary = f"{present} present  |  {len(absent)} absent  |  {unobservable} not visible in mask  |  {too_small} too small  |  {len(results)} mapped"
    cv2.putText(canvas, summary, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 60, 75), 2, cv2.LINE_AA)
    absent_text = "Absent: " + (", ".join(absent[:4]) if absent else "none detected")
    if len(absent) > 4:
        absent_text += f" +{len(absent)-4} more"
    cv2.putText(canvas, absent_text[:150], (20, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 60, 190) if absent else (30, 130, 60), 1, cv2.LINE_AA)
    for idx, image in enumerate((cad_overlay, real_overlay)):
        resized = cv2.resize(image, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
        x = 10 + idx * (panel_width + 20)
        canvas[header_height:header_height+panel_height, x:x+panel_width] = resized
        title = "CAD mask overlay" if idx == 0 else "Real photo findings"
        cv2.putText(canvas, title, (x+8, header_height-12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 45, 55), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("Could not encode the comparison report image.")
    return encoded.tobytes()


def annotate_comparison(cad: np.ndarray, real: np.ndarray, label_plane: np.ndarray, parts: list[dict], min_area: int, threshold: float):
    cad_overlay = cad.copy()
    real_overlay = real.copy()
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    colors = {
        "Present": (40, 190, 80),
        "Absent": (60, 70, 230),
        "Uncertain": (30, 190, 240),
        "Not visible in CAD mask": (150, 150, 150),
        "Too small to inspect": (150, 150, 150),
    }
    results = []

    for part in parts:
        value = part["value"]
        pixel_count, regions = component_regions(label_plane, value, min_area)
        part_mask = label_plane == value
        if pixel_count:
            score, texture, edge_fraction = presence_score(gray[part_mask], edges[part_mask] > 0)
        else:
            score = texture = edge_fraction = 0.0

        if pixel_count == 0:
            status = "Not visible in CAD mask"
        elif pixel_count < min_area:
            status = "Too small to inspect"
        else:
            status = "Present" if score >= threshold else ("Uncertain" if score >= threshold * 0.7 else "Absent")

        color = colors[status]
        mask = part_mask
        if cad_overlay.shape[:2] != mask.shape:
            mask = cv2.resize(mask.astype(np.uint8), (cad_overlay.shape[1], cad_overlay.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        is_large_region = pixel_count > label_plane.size * 0.10
        cad_alpha = 0.18 if is_large_region else 0.52
        real_alpha = 0.10 if is_large_region else 0.30
        cad_overlay[mask] = ((1-cad_alpha) * cad_overlay[mask] + cad_alpha * np.array(color)).astype(np.uint8)
        real_overlay[mask] = ((1-real_alpha) * real_overlay[mask] + real_alpha * np.array(color)).astype(np.uint8)

        for x, y, w, h, _component, _area in regions:
            # Avoid a full-body outline dominating the detail-part overlays.
            if w * h > cad.shape[0] * cad.shape[1] * 0.15:
                continue
            cv2.rectangle(cad_overlay, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(real_overlay, (x, y), (x+w, y+h), color, 3)
            label = f"{status}: {part['name']}"[:40]
            cv2.putText(real_overlay, label, (x, max(22, y-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)

        results.append({
            "Part": part["name"],
            "Stencil value": value,
            "Status": status,
            "Presence score": round(score, 3),
            "Texture std": round(texture, 1),
            "Edge fraction": round(edge_fraction, 3),
            "Mask pixels": pixel_count,
            "CAD regions": len(regions),
        })
    return cad_overlay, real_overlay, results


with st.sidebar:
    st.header("Input files")
    sample_dir = Path(__file__).parent / "assignment_data"
    sample_ready = all((sample_dir / name).exists() for name in ("FG_00.png", "Mask_00_00.bmp", "0000.json"))
    source = st.radio("Data source", ["Included assignment sample", "Upload files"], index=0 if sample_ready else 1)
    sample_photo = None
    if source == "Included assignment sample" and sample_ready:
        photos = ["BG_00_TestImage.png", "BG_00_TestImage2.png", "BG_00_TestImage3.png", "BG_00.png"]
        photo_names = [name for name in photos if (sample_dir / name).exists()]
        sample_photo = st.selectbox("Real photo", photo_names, index=0)
        min_area = st.slider("Ignore mask regions smaller than (pixels)", 20, 2000, 20, 20)
        present_threshold = st.slider("Presence score threshold", 0.10, 0.90, 0.35, 0.05)
    else:
        cad_file = st.file_uploader("CAD render (e.g. FG_00.png)", type=["png", "jpg", "jpeg"])
        mask_file = st.file_uploader("Part label mask (e.g. Mask_00_00.bmp)", type=["png", "bmp", "tif", "tiff"])
        json_file = st.file_uploader("Part names and pixel map (JSON)", type=["json"])
        real_file = st.file_uploader("Physical part photo (e.g. BG_00_TestImage.png)", type=["png", "jpg", "jpeg"])
        min_area = st.slider("Ignore mask regions smaller than (pixels)", 20, 2000, 20, 20)
        present_threshold = st.slider("Presence score threshold", 0.10, 0.90, 0.35, 0.05)

if source == "Included assignment sample" and sample_ready and sample_photo:
    cad_bytes = (sample_dir / "FG_00.png").read_bytes()
    mask_bytes = (sample_dir / "Mask_00_00.bmp").read_bytes()
    json_bytes = (sample_dir / "0000.json").read_bytes()
    real_bytes = (sample_dir / sample_photo).read_bytes()
else:
    uploaded = [cad_file, mask_file, json_file, real_file]
    if not all(uploaded):
        st.info("Choose the included sample or upload the four matching assignment files.")
        st.stop()
    cad_bytes, mask_bytes, json_bytes, real_bytes = [item.getvalue() for item in uploaded]

try:
    cad = image_from_bytes(cad_bytes, cv2.IMREAD_COLOR)
    mask = image_from_bytes(mask_bytes, cv2.IMREAD_UNCHANGED)
    real = image_from_bytes(real_bytes, cv2.IMREAD_COLOR)
    parts = load_parts(json_bytes)
except Exception as exc:
    st.error(f"Input error: {exc}")
    st.stop()

if not parts:
    st.error("No Name/StencilValue (or PartName/PixelValue) entries found in the JSON.")
    st.stop()

label_plane = mask_label_plane(mask)
if label_plane.shape != cad.shape[:2]:
    label_plane = cv2.resize(label_plane.astype(np.uint8), (cad.shape[1], cad.shape[0]), interpolation=cv2.INTER_NEAREST)
if real.shape[:2] != cad.shape[:2]:
    real = cv2.resize(real, (cad.shape[1], cad.shape[0]), interpolation=cv2.INTER_AREA if real.shape[0] > cad.shape[0] else cv2.INTER_CUBIC)
    st.warning("The real photo was resized to the CAD canvas. This sample assumes matching framing; a production system should register/calibrate the camera view.")

cad_overlay, real_overlay, results = annotate_comparison(cad, real, label_plane, parts, min_area, present_threshold)
left, right = st.columns(2)
with left:
    st.subheader("CAD map: green present · red absent · amber review")
    st.image(cv2.cvtColor(cad_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
with right:
    st.subheader("Real photo: expected part regions are boxed")
    st.image(cv2.cvtColor(real_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

st.subheader("Part-by-part result")
st.dataframe(results, use_container_width=True, hide_index=True)
counts = {status: sum(row["Status"] == status for row in results) for status in {row["Status"] for row in results}}
st.caption(" · ".join(f"{count} {status.lower()}" for status, count in sorted(counts.items())) + f" · {len(results)} mapped entries")
st.download_button("Download results as JSON", json.dumps(results, indent=2), file_name="part_presence_results.json", mime="application/json")
st.download_button("Download annotated comparison screenshot", report_image(cad_overlay, real_overlay, results), file_name="cad_part_presence_comparison.png", mime="image/png")
st.warning("This demonstration relies on the CAD mask and real photo sharing the same view and framing. Parts with no visible mask pixels or too little area are reported separately. Use camera registration and labeled validation data for other capture setups.")
