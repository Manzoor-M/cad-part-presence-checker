# CAD Part Presence Checker

An interactive sample for the Viz Expert AI developer intern assignment. It maps CAD-mask pixel IDs to part names, then compares each expected part with a physical photo. The default analysis uses a local vision-language model through Ollama; a classic OpenCV texture/edge baseline is also available.

## Run the app from Bash

From the project folder, create and activate a Python environment, install the project packages, and start Streamlit:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows Git Bash, activate the environment with:

```bash
source .venv/Scripts/activate
```

The included assignment sample is selected by default. Choose a different supplied real photo in the sidebar or upload a matching CAD image, mask, JSON map, and physical photo.

## Enable the local AI mode

The AI mode runs on your computer through [Ollama](https://ollama.com/); it does not use a paid API or send images to a remote service. It inspects visible parts one crop at a time, so a full sample can take several minutes. Results are cached for matching inputs during the current app session. Use Ollama 0.12.7 or newer, install it, and download a vision model once:

```bash
ollama pull qwen3-vl:4b-instruct
```

Keep Ollama running, start the Streamlit app, and select **Local AI vision (Ollama)**. The default model is `qwen3-vl:4b-instruct`. The plain `qwen3-vl:4b` tag can spend its response budget reasoning without returning the result format this app needs, so use the instruction tag. The model files require a one-time download, but there is no API charge.

The AI compares one outlined CAD part crop with the corresponding area in the real photo, then returns a status, confidence, and short evidence note. Checking parts individually prevents the model from reusing one whole-image location for every row. OpenCV texture and edge evidence flags conflicts, and a circle detector cross-checks the large washer instances. Statuses are **Present**, **Absent**, **Misaligned**, or **Uncertain**. Parts missing from the mask or too small to inspect are reported separately.

## Classic CV baseline

Select **Classic CV baseline** when Ollama is unavailable. This keeps the original OpenCV texture/edge heuristic. It assumes the real photo and CAD share the same view and framing; it can mistake panel texture for a small component and cannot identify a shifted part reliably.

## Results and limits

Both modes show the CAD reference, the real-photo findings, and a part-by-part table. The app can download the results as JSON and the annotated comparison image. In AI mode, the table includes model confidence and a short evidence note. The real-photo outlines mark the expected part locations; they do not represent a calibrated alignment measurement.

The current app checks only part IDs included in the provided mask and JSON. It cannot discover additional physical components that have no map entry. For that, the next stage is an independent detector on the real photo followed by CAD/BOM association, with unmatched detections shown as candidates for review.

The local VLM is a zero-shot assistant, not a model trained on this assembly. Its judgments can be wrong, especially for tiny, occluded, or visually similar parts. The supplied images are not enough to train a dependable custom detector. Review uncertain results and validate against labeled photos from the intended camera setup before using the output as an inspection decision. The app does not measure physical dimensions.

For accurate position and dimension checks, see [ARCHITECTURE.md](ARCHITECTURE.md). That design uses camera calibration and registration, part detection/association, and calibrated depth or 3D scans where physical measurements are required.
