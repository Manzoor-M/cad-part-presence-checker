"""CAD-to-real part comparison with local vision AI and a classical CV baseline."""
from __future__ import annotations

import json
import base64
import hashlib
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np
import streamlit as st


st.set_page_config(page_title="CAD part presence check", layout="wide")
st.title("CAD ↔ real part presence check")
st.caption("Compare mapped parts in a CAD reference with the real assembly. Local vision AI can flag missing and shifted parts.")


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


def has_expected_round_hardware(image: np.ndarray, region: tuple[int, int, int, int]) -> bool:
    """Find a circular fastener head/washer close to an expected CAD region."""
    x, y, w, h = region
    if min(w, h) < 60:
        return False
    center_x, center_y = x + w / 2, y + h / 2
    pad_x, pad_y = max(140, int(w * 0.35)), max(140, int(h * 0.35))
    x1, y1 = max(0, int(center_x - pad_x)), max(0, int(center_y - pad_y))
    x2, y2 = min(image.shape[1], int(center_x + pad_x)), min(image.shape[0], int(center_y + pad_y))
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    if min(gray.shape[:2]) < 100:
        return False
    gray = cv2.medianBlur(gray, 7)
    min_radius = max(10, int(min(w, h) * 0.25))
    max_radius = max(min_radius + 2, int(max(w, h) * 0.70))
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(30, int(min(w, h) * 0.5)),
        param1=100, param2=32, minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return False
    tolerance = max(w, h) * 0.4
    return any(np.hypot(float(cx) + x1 - center_x, float(cy) + y1 - center_y) <= tolerance for cx, cy, _ in circles[0])


def encode_ai_image(image: np.ndarray, max_side: int = 1280) -> str:
    """Encode a resized BGR image as a base64 JPEG for a local Ollama VLM."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not encode an image for the local vision model.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def assess_parts_with_ollama(
    cad: np.ndarray,
    real: np.ndarray,
    label_plane: np.ndarray,
    parts: list[dict],
    min_area: int,
    endpoint: str,
    model: str,
    progress_callback: Any | None = None,
) -> dict[int, dict]:
    """Compare each visible CAD part with a focused, same-location real-photo crop."""
    endpoint_parts = urlsplit(endpoint.strip())
    if endpoint_parts.scheme != "http" or endpoint_parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("For privacy and to avoid API charges, this version only sends images to an Ollama server on this computer (localhost).")
    base = endpoint.strip().rstrip("/") + "/"
    response_schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["Present", "Absent", "Misaligned", "Uncertain"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "evidence": {"type": "string"},
        },
        "required": ["status", "confidence", "evidence"],
    }
    assessments: dict[int, dict] = {}
    inspectable = []
    for index, part in enumerate(parts, start=1):
        binary = (label_plane == part["value"]).astype(np.uint8)
        if int(binary.sum()) < max(20, min_area):
            continue
        count, component_labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        candidates = [idx for idx in range(1, count) if int(stats[idx, cv2.CC_STAT_AREA]) >= max(20, min_area)]
        if not candidates:
            continue
        component_id = max(candidates, key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))
        x, y, w, h, _ = map(int, stats[component_id])
        pad_x, pad_y = max(90, int(w * 0.4)), max(90, int(h * 0.4))
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(cad.shape[1], x + w + pad_x), min(cad.shape[0], y + h + pad_y)
        inspectable.append((f"P{index:02d}", part, component_labels == component_id, (x1, y1, x2, y2)))

    if not inspectable:
        return assessments

    opener = build_opener(ProxyHandler({}))
    total = len(inspectable)
    for completed, (part_id, part, component_mask, bounds) in enumerate(inspectable, start=1):
        x1, y1, x2, y2 = bounds
        cad_crop = cad[y1:y2, x1:x2].copy()
        real_crop = real[y1:y2, x1:x2].copy()
        local_component = component_mask[y1:y2, x1:x2].astype(np.uint8)
        contours, _ = cv2.findContours(local_component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cad_crop, contours, -1, (30, 220, 255), max(2, min(6, int(max(cad_crop.shape[:2]) / 250))))
        prompt = (
            f"Image 1 is a crop from the CAD reference. The bright outline marks the exact expected part "
            f"({part['name']}). Image 2 is the real-photo crop from the same image area. Compare only this part. "
            "Return Present only if the matching physical part is clearly visible at that location; return Absent "
            "if the location is empty; return Misaligned if the same part is visible nearby but clearly shifted; "
            "otherwise return Uncertain. Ignore differences in lighting and color. Do not infer from the CAD image "
            "alone, and do not invent a location. Give one short visual reason."
        )
        payload = {
            "model": model.strip(),
            "stream": False,
            "think": False,
            "format": response_schema,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 180},
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [encode_ai_image(cad_crop, 960), encode_ai_image(real_crop, 960)],
            }],
        }
        request = Request(urljoin(base, "api/chat"), data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with opener.open(request, timeout=240) as response:
                answer = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 404:
                raise RuntimeError(f"Ollama could not find model '{model}'. In a terminal run: ollama pull {model}") from exc
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError("Could not connect to Ollama. Install and start Ollama, then retry. The classic baseline is available in the analysis mode selector.") from exc
        content = str(answer.get("message", {}).get("content", ""))
        try:
            item = json.loads(content)
            status = item.get("status", "Uncertain")
            if status not in {"Present", "Absent", "Misaligned", "Uncertain"}:
                status = "Uncertain"
            confidence = min(1.0, max(0.0, float(item.get("confidence", 0.0))))
            evidence = str(item.get("evidence", ""))[:160]
            if confidence < 0.5 and status != "Uncertain":
                status = "Uncertain"
        except (json.JSONDecodeError, TypeError, ValueError):
            status, confidence, evidence = "Uncertain", 0.0, "The model returned an unreadable result for this crop."
        assessments[int(part["value"])] = {
            "Status": status,
            "AI confidence": round(confidence, 2),
            "AI evidence": evidence,
            "Observed box (normalized)": None,
            "Part ID": part_id,
            "AI model": model.strip(),
        }
        if progress_callback:
            progress_callback(completed, total, part["name"])
    return assessments


def report_image(cad_overlay: np.ndarray, real_overlay: np.ndarray, results: list[dict]) -> bytes:
    panel_width = 1200
    scale = panel_width / max(cad_overlay.shape[1], real_overlay.shape[1])
    panel_height = int(max(cad_overlay.shape[0], real_overlay.shape[0]) * scale)
    header_height = 145
    canvas = np.full((panel_height + header_height, panel_width * 2 + 40, 3), 248, dtype=np.uint8)
    present = sum(row["Status"] == "Present" for row in results)
    absent = [row["Part"] for row in results if row["Status"] == "Absent"]
    misaligned = sum(row["Status"] == "Misaligned" for row in results)
    uncertain = sum(row["Status"] == "Uncertain" for row in results)
    unobservable = sum(row["Status"] == "Not visible in CAD mask" for row in results)
    too_small = sum(row["Status"] == "Too small to inspect" for row in results)
    cv2.putText(canvas, "CAD PART PRESENCE CHECK", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 35, 45), 2, cv2.LINE_AA)
    summary = f"{present} present  |  {len(absent)} absent  |  {misaligned} misaligned  |  {uncertain} review  |  {unobservable} not visible  |  {too_small} too small  |  {len(results)} mapped"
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


def annotate_comparison(cad: np.ndarray, real: np.ndarray, label_plane: np.ndarray, parts: list[dict], min_area: int, threshold: float, ai_assessments: dict[int, dict] | None = None):
    cad_overlay = cad.copy()
    real_overlay = real.copy()
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    colors = {
        "Present": (40, 190, 80),
        "Absent": (60, 70, 230),
        "Misaligned": (190, 60, 200),
        "Uncertain": (30, 190, 240),
        "Not visible in CAD mask": (150, 150, 150),
        "Too small to inspect": (150, 150, 150),
    }
    results = []
    expected_photo_boxes = []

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

        ai_result = (ai_assessments or {}).get(value)
        round_support = False
        if ai_result and status not in {"Not visible in CAD mask", "Too small to inspect"}:
            model_status = ai_result["Status"]
            if model_status == "Present" and status == "Absent":
                # A model cannot overrule a very low local signal and turn an empty mask location green.
                status = "Absent" if score < min(0.10, threshold * 0.3) else "Uncertain"
            elif model_status == "Absent" and status == "Present":
                # Ask for review when the model and local image evidence disagree.
                status = "Uncertain"
            elif model_status in {"Present", "Absent"} and status == "Uncertain":
                status = "Uncertain"
            else:
                status = model_status

        if part["name"].casefold().startswith("large_washer_") and regions:
            largest_region = max(regions, key=lambda region: region[5])
            round_support = has_expected_round_hardware(real, largest_region[:4])
            if round_support:
                status = "Present"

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
            if not ai_result or not ai_result.get("Observed box (normalized)"):
                expected_photo_boxes.append((x, y, w, h, status))

        if ai_result:
            normalized_box = ai_result.get("Observed box (normalized)")
            if normalized_box:
                rx1, ry1, rx2, ry2 = normalized_box
                x1, y1 = int(rx1 * real.shape[1] / 1000), int(ry1 * real.shape[0] / 1000)
                x2, y2 = int(rx2 * real.shape[1] / 1000), int(ry2 * real.shape[0] / 1000)
                observed_color = (0, 165, 255) if status == "Misaligned" else color
                cv2.rectangle(real_overlay, (x1, y1), (x2, y2), observed_color, 4)
                label = f"Observed {ai_result['Part ID']}: {status}"
                cv2.putText(real_overlay, label, (x1, max(24, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, observed_color, 2, cv2.LINE_AA)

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
        if round_support:
            results[-1]["CV cross-check"] = "A round fastener/washer edge was detected at the expected location."
        if ai_result:
            results[-1].update({key: ai_result[key] for key in ("AI confidence", "AI evidence", "Observed box (normalized)", "Part ID", "AI model")})
            for diagnostic in ("Presence score", "Texture std", "Edge fraction"):
                results[-1].pop(diagnostic, None)

    # Several JSON entries may describe stacked pieces at the same fastener. Merge
    # overlapping photo boxes so the evidence image stays readable; the table keeps
    # the individual part names and statuses.
    clusters: list[list[tuple[int, int, int, int, str]]] = []
    for candidate in expected_photo_boxes:
        x, y, w, h, _status = candidate
        matched = None
        for cluster in clusters:
            for ox, oy, ow, oh, _ in cluster:
                intersection = max(0, min(x+w, ox+ow) - max(x, ox)) * max(0, min(y+h, oy+oh) - max(y, oy))
                smaller_area = max(1, min(w*h, ow*oh))
                if intersection / smaller_area >= 0.35:
                    matched = cluster
                    break
            if matched is not None:
                break
        if matched is None:
            clusters.append([candidate])
        else:
            matched.append(candidate)

    severity = {"Present": 0, "Uncertain": 1, "Misaligned": 2, "Absent": 3}
    for cluster in clusters:
        x1 = min(item[0] for item in cluster)
        y1 = min(item[1] for item in cluster)
        x2 = max(item[0] + item[2] for item in cluster)
        y2 = max(item[1] + item[3] for item in cluster)
        group_status = max((item[4] for item in cluster), key=lambda item: severity.get(item, 1))
        color = colors[group_status]
        cv2.rectangle(real_overlay, (x1, y1), (x2, y2), color, 3)
        label = group_status if len(cluster) == 1 else f"{group_status} ({len(cluster)} mapped parts)"
        cv2.putText(real_overlay, label, (x1, max(22, y1-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return cad_overlay, real_overlay, results


with st.sidebar:
    st.header("Analysis")
    analysis_mode = st.radio(
        "Method",
        ["Local AI vision (Ollama)", "Classic CV baseline"],
        index=0,
        help="The AI option runs a local vision-language model. It does not send your images to a paid API.",
    )
    ollama_endpoint = "http://localhost:11434"
    ollama_model = "qwen3-vl:4b-instruct"
    if analysis_mode == "Local AI vision (Ollama)":
        ollama_endpoint = st.text_input("Ollama address", value=ollama_endpoint)
        ollama_model = st.text_input("Vision model", value=ollama_model)
        st.caption("One-time setup: run `ollama pull qwen3-vl:4b-instruct` in a terminal. Keep Ollama running while using the app. The local model checks one highlighted part crop at a time and may take a few minutes; there is no API charge.")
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
        if analysis_mode == "Classic CV baseline":
            present_threshold = st.slider("Presence score threshold", 0.10, 0.90, 0.35, 0.05)
        else:
            present_threshold = 0.35
    else:
        cad_file = st.file_uploader("CAD render (e.g. FG_00.png)", type=["png", "jpg", "jpeg"])
        mask_file = st.file_uploader("Part label mask (e.g. Mask_00_00.bmp)", type=["png", "bmp", "tif", "tiff"])
        json_file = st.file_uploader("Part names and pixel map (JSON)", type=["json"])
        real_file = st.file_uploader("Physical part photo (e.g. BG_00_TestImage.png)", type=["png", "jpg", "jpeg"])
        min_area = st.slider("Ignore mask regions smaller than (pixels)", 20, 2000, 20, 20)
        if analysis_mode == "Classic CV baseline":
            present_threshold = st.slider("Presence score threshold", 0.10, 0.90, 0.35, 0.05)
        else:
            present_threshold = 0.35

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

ai_assessments = None
if analysis_mode == "Local AI vision (Ollama)":
    cache_hasher = hashlib.sha256()
    for raw_input in (cad_bytes, mask_bytes, json_bytes, real_bytes):
        cache_hasher.update(raw_input)
    cache_hasher.update(f"{ollama_endpoint}|{ollama_model}|{min_area}".encode("utf-8"))
    cache_key = cache_hasher.hexdigest()
    cached_result = st.session_state.get("_local_ai_result")
    if cached_result and cached_result[0] == cache_key:
        ai_assessments = cached_result[1]
        st.caption("Using the cached local AI result for these same inputs.")
    else:
        progress = st.progress(0, text=f"Preparing focused checks with {ollama_model}...")
        def update_ai_progress(completed: int, total: int, part_name: str) -> None:
            progress.progress(completed / total, text=f"Checking {part_name} ({completed}/{total})")
        try:
            with st.spinner(f"Comparing mapped parts with {ollama_model} on your computer..."):
                ai_assessments = assess_parts_with_ollama(
                    cad, real, label_plane, parts, min_area, ollama_endpoint, ollama_model, update_ai_progress
                )
        except RuntimeError as exc:
            progress.empty()
            st.error(str(exc))
            st.stop()
        progress.empty()
        st.session_state["_local_ai_result"] = (cache_key, ai_assessments)
    st.info("Local AI mode checks one part crop at a time, cross-checks conflicting calls with image texture and edges, and validates large washer locations with circle detection. Images stay on this computer. Review uncertain results, especially if the photo viewpoint differs from CAD.")

cad_overlay, real_overlay, results = annotate_comparison(cad, real, label_plane, parts, min_area, present_threshold, ai_assessments)
left, right = st.columns(2)
with left:
    st.subheader("CAD map: green present · red absent · purple misaligned · amber review")
    st.image(cv2.cvtColor(cad_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
with right:
    st.subheader("Real photo: outlined regions show expected part locations")
    st.image(cv2.cvtColor(real_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

st.subheader("Part-by-part result")
st.dataframe(results, use_container_width=True, hide_index=True)
st.warning("This check is limited to part IDs supplied by the CAD mask and JSON map. It does not discover extra physical components missing from that map; inspect the real photo for unlisted parts. A separate real-image detector and unmatched-object review stage is needed for that case.")
counts = {status: sum(row["Status"] == status for row in results) for status in {row["Status"] for row in results}}
st.caption(" · ".join(f"{count} {status.lower()}" for status, count in sorted(counts.items())) + f" · {len(results)} mapped entries")
st.download_button("Download results as JSON", json.dumps(results, indent=2), file_name="part_presence_results.json", mime="application/json")
st.download_button("Download annotated comparison screenshot", report_image(cad_overlay, real_overlay, results), file_name="cad_part_presence_comparison.png", mime="image/png")
if ai_assessments is not None:
    st.warning("AI results are estimates, not a calibrated inspection system. Conflicting image evidence is marked for review. Review uncertain findings and validate on more labeled photos before relying on the output. The AI does not measure physical dimensions.")
else:
    st.warning("The classic baseline relies on the CAD mask and real photo sharing the same view and framing. It uses local texture and edges rather than an AI model, so it can mistake surface detail for a part. Use camera registration and labeled validation data for other capture setups.")
