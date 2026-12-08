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

The AI mode runs on your computer through [Ollama](https://ollama.com/); it does not use a paid API or send images to a remote service. Use Ollama 0.12.7 or newer, install it, and download a vision model once:

```bash
ollama pull qwen3-vl:4b
```

Keep Ollama running, start the Streamlit app, and select **Local AI vision (Ollama)**. The default model is `qwen3-vl:4b`; a smaller `qwen3-vl:2b` can be entered in the sidebar if the computer has limited memory. The model files require a one-time download, but there is no API charge.

The AI receives the CAD render, a numbered CAD mask overlay, and the real photo. It returns per-part status, confidence, visual evidence, and an optional observed location box. Statuses are **Present**, **Absent**, **Misaligned**, or **Uncertain**. Parts missing from the mask or too small to inspect are reported separately from the model result.

## Classic CV baseline

Select **Classic CV baseline** when Ollama is unavailable. This keeps the original OpenCV texture/edge heuristic. It assumes the real photo and CAD share the same view and framing; it can mistake panel texture for a small component and cannot identify a shifted part reliably.

## Results and limits

Both modes show the CAD reference, the real-photo findings, and a part-by-part table. The app can download the results as JSON and the annotated comparison image. In AI mode, orange boxes mark model-located parts it judged misaligned; confidence and the model's short evidence note appear in the table.

The local VLM is a zero-shot assistant, not a model trained on this assembly. Its judgments can be wrong, especially for tiny, occluded, or visually similar parts. The supplied images are not enough to train a dependable custom detector. Review uncertain results and validate against labeled photos from the intended camera setup before using the output as an inspection decision. The app does not measure physical dimensions.

For accurate position and dimension checks, see [ARCHITECTURE.md](ARCHITECTURE.md). That design uses camera calibration and registration, part detection/association, and calibrated depth or 3D scans where physical measurements are required.
