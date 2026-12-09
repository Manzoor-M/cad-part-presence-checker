# High-level architecture: presence, position, and dimensions

## 1. Inputs and normalization

- Ingest the CAD render, instance/part mask, part-name-to-pixel map, and one or more calibrated real-camera images.
- Validate file pairing, mask IDs, image sizes, and camera calibration metadata. Preserve the source files and record a run ID.
- Decode each mask label into an instance ID and associate it with the JSON part name. Obtain nominal geometry and dimensions from CAD/BOM metadata (STEP/B-rep preferred over a rendered image).

## 2. CAD reference preparation

- For each part instance, extract the CAD silhouette, contour, centroid, projected bounding box, and reference keypoints.
- Store CAD-space pose, nominal dimensions, tolerances, material/finish, and expected quantity. Render additional views under the camera model when useful.

## 3. Real-image perception

- Calibrate the camera with a checkerboard or fiducial target; rectify lens distortion and estimate image scale/depth where possible.
- Detect the assembly and register it to CAD using fiducials, known fixture geometry, or robust global features. If the part moves in depth, use multiple calibrated views or 3D sensing.
- For the local assignment prototype, crop each visible mask instance from the CAD render and the matching image area from the real photo. Outline the expected CAD part, then ask a local Ollama vision-language model for one structured status: present, absent, misaligned, or uncertain, with confidence and a short evidence note. Cross-check conflicting Present/Absent results with local texture and edge evidence; use a circular-feature detector for the large washer family. Send unresolved disagreements to review. This remains zero-shot assistance and assumes roughly matching framing; the user can choose the classic OpenCV baseline instead.
- Segment/detect part instances with a trained instance-segmentation model (for example, a model fine-tuned on labeled production photos). Use CAD renders as synthetic training data with lighting, background, pose, and occlusion randomization; validate on real images.
- Associate detected instances with CAD/BOM instances using class/name, appearance embeddings, geometry, and assembly constraints (Hungarian assignment or equivalent), with confidence and an explicit unmatched state.
- Detect physical components independently of the CAD mask. Compare those proposals against matched CAD/BOM instances and report unmatched real detections as **unmapped candidates** for review. This is required to notice a physical component that exists in the photo but has no mask/JSON entry; the current sample app only checks mapped entries.

## 4. Compare position and dimensions

- Transform each CAD pose/mesh into the calibrated camera frame and project it into image coordinates.
- Compare matched part centroid, orientation, silhouette/contour overlap, and projected width/height. Report pixel displacement and angular difference.
- For physical dimensions, use calibrated stereo/depth/structured-light or a known plane/scale reference. A single uncalibrated 2D photo cannot reliably recover true depth or dimensions.
- With a 3D scan, align the scan to the CAD assembly using ICP or feature-based registration, then compare per-part point clouds/meshes and compute dimensional deviations.
- Apply engineering tolerances to each metric. Classify as pass, fail, or review; include confidence and a visual overlay.

## 5. Outputs and feedback

- Show the real image with detected part outlines and CAD-projected outlines; use distinct colors for present, absent, misplaced, undersized/oversized, and uncertain.
- Produce a table keyed by part/instance ID: presence, position error, dimension error, tolerance, confidence, and reason code.
- Save evidence images, input/version hashes, model/calibration versions, measurements, and reviewer decisions for traceability. Feed reviewed errors back into the training/evaluation set.

## Suggested deployment flow

```text
CAD/BOM + camera setup → CAD reference generation → calibrated image capture
                                                  ↓
                    image preprocessing → assembly registration → part detection/segmentation
                                                  ↓
                           CAD-to-photo association → pose/shape/dimension comparison
                                                  ↓
                     tolerance rules → visual report + human review → traceable storage
```

The intern sample includes a local vision-language-model option for per-part presence and qualitative misalignment review, alongside a classical baseline. Reliable location/dimension inspection still needs camera calibration, ground-truth measurements, and validation data from the intended capture setup. A zero-shot model response is not a production inspection guarantee.
