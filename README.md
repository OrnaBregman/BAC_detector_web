# PrevisionDX BAC Viewer

A web application for running YOLO-based breast arterial calcification (BAC) detection
on mammography images (DICOM / JPG) with interactive pan/zoom and configurable finding overlay.

---

## Project Structure

```
breast-yolo-app/
├── server.py          # FastAPI backend — inference pipeline
├── index.html         # Frontend viewer — open in Chrome
├── requirements.txt   # Python dependencies
└── README.md
```

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Place your model file

Simply copy your YOLO `.pt` file into the same folder as `server.py` and rename it `model.pt`:

```
breast-yolo-app/
├── server.py
├── model.pt        ← your model goes here
├── index.html
└── requirements.txt
```

That's it — no configuration needed. If you want to use a different filename or location, edit line 14 of `server.py`:

```python
MODEL_PATH = Path(__file__).parent / "model.pt"
```

### 3. Start the server

```bash
python server.py
```

You should see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 4. Open the viewer

Open `index.html` directly in Chrome (double-click or drag into browser).

---

## Usage

1. **Load image** — drag & drop or click to browse. Supports `.dcm`, `.dicom`, `.jpg`, `.jpeg`, `.png`
2. **Set confidence** — adjust the slider (default 0.25)
3. **Run Detection** — click the button; backend patches the image, runs YOLO, and merges results
4. **Interact with results:**
   - Toggle **Show Findings** to show/hide the overlay
   - Toggle **Show ROI Border** to see the detected breast region
   - Change **Fill Color** using the color picker
   - Adjust **Opacity** with the slider
   - **Scroll** to zoom in/out (centered on cursor, like Google Maps)
   - **Click + drag** to pan
   - Use **+ / − / ⊡** buttons for zoom in, zoom out, fit to screen

---

## Pipeline (what happens when you click Run)

```
Input image (DICOM or JPG)
        │
        ▼
  Load & normalize to RGB uint8
        │
        ▼
  Breast ROI detection (intensity thresholding)
        │
        ▼
  Extract 640×640 patches with 50% overlap
        │
        ▼
  YOLO inference on each patch
        │
        ▼
  Map detections back to original image coordinates
        │
        ▼
  Non-Maximum Suppression (NMS) across all patches
        │
        ▼
  Return bounding boxes → rendered as overlay
```

---

## Configuration

All tunable parameters are at the top of `server.py`:

| Variable        | Default  | Description                              |
|-----------------|----------|------------------------------------------|
| `MODEL_PATH`    | `./model.pt` | Path to your YOLO `.pt` file         |
| `PATCH_SIZE`    | `640`    | Size of each inference patch (px)        |
| `OVERLAP`       | `0.5`    | Patch overlap (0.5 = 50%)                |
| `DEFAULT_CONF`  | `0.25`   | Default confidence threshold             |
| `IOU_THRESHOLD` | `0.45`   | NMS IoU threshold for merging detections |

---

## Troubleshooting

**"Server offline" in the viewer**
→ Make sure `python server.py` is running first.

**CORS error in browser console**
→ Open `index.html` directly in Chrome (not from a different web server).

**Model not found error**
→ Check `MODEL_PATH` in `server.py` is correct and the file exists.

**DICOM image appears grey**
→ The backend decodes DICOM pixel data correctly for inference.
  Full DICOM rendering in the browser requires the `/preview` endpoint (future enhancement).
