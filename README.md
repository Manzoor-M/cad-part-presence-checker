# CAD part presence demo

An interactive sample for the Viz Expert AI developer intern assignment. It reads the CAD image, its pixel-label mask, the JSON part-to-pixel map, and a physical photo. It colors each mapped CAD region and highlights the corresponding expected region on the real photo.

## Run it

The supplied ZIP is extracted in \`assignment_data\`. Start the app from the project folder:

\`\`\`powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
\`\`\`

By default, the app opens the included sample. The supplied files map as follows:

- CAD render: \`FG_00.png\`
- Part mask: \`Mask_00_00.bmp\`
- Part map: \`0000.json\`
- Real photo: choose one of \`BG_00_TestImage.png\`, \`BG_00_TestImage2.png\`, or \`BG_00_TestImage3.png\`

The initial test image has a missing front fastener. The app should flag the mapped washer and nut regions at that position as absent. Select another real photo to compare the other supplied examples. To use different files, choose **Upload files** in the sidebar and select the four matching inputs.

## Results and evidence

- **Present**: the expected mask region in the real photo has enough local texture/edge evidence.
- **Absent**: the expected mask region has very little visual evidence.
- **Uncertain**: the score is near the configured threshold.
- **Not visible in CAD mask**: the JSON lists the part, but its pixel value does not occur in the supplied mask.
- **Too small to inspect**: the mask contains the value, but the labeled region is too small or thin to assess reliably.

Green means present, red means absent, and amber means review. The app shows the part table and offers downloads for the JSON results and an annotated comparison PNG that can be submitted as the assignment screenshot.

## Limits

This baseline uses the mask coordinates directly, so the CAD and real images must show the part from the same view and framing. It uses local texture and edge strength to tell a detailed fastener from a blank surface; it is intended as an inspectable demo, not a validated production detector. In the supplied first test image it flags stencil values 10 and 24, which map to the missing fastener. Three JSON values do not appear in the mask, and one remaining region is too small to inspect; the app reports those cases explicitly instead of guessing present or absent.

For other camera setups, calibrate and register the real photo to CAD before comparing regions. See [ARCHITECTURE.md](ARCHITECTURE.md) for the high-level design for placement and dimension checking.
