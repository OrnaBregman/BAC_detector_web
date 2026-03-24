"""
PrevisionDX BAC Viewer — Backend Server
Run with: python server.py
Then open: http://localhost:8000
"""

import io
import json
import numpy as np
from pathlib import Path
import tempfile
import os

import cv2
import pydicom
from PIL import Image
import uvicorn

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_PATH       = Path(__file__).parent / "model.pt"
PATCH_SIZE       = 640
OVERLAP          = 0.5
DEFAULT_CONF     = 0.25
NMS_THRESHOLD    = 0.5
TISSUE_THRESH    = 20
MIN_TISSUE_RATIO = 0.30

# Temp folder to serve processed images as static files
TEMP_DIR = Path(__file__).parent / "temp_images"
TEMP_DIR.mkdir(exist_ok=True)
LAST_IMAGE_PATH = TEMP_DIR / "last.jpg"

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="PrevisionDX BAC Viewer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve temp_images folder as /static
app.mount("/static", StaticFiles(directory=str(TEMP_DIR)), name="static")

_model = None

def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found. Place model.pt next to server.py\nExpected: {MODEL_PATH}"
            )
        _model = YOLO(str(MODEL_PATH))
        print(f"Model loaded: {MODEL_PATH}")
        print(f"Task: {_model.task}")
    return _model


# ── Image loading ─────────────────────────────────────────────────────────────

def load_image_gray(file_bytes: bytes, filename: str) -> np.ndarray:
    """Load DICOM or JPG/PNG as grayscale uint8 numpy array."""
    ext = Path(filename).suffix.lower()
    is_jpeg  = file_bytes[:3] == b'\xff\xd8\xff'
    is_png   = file_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    is_image = ext in (".jpg", ".jpeg", ".png") or is_jpeg or is_png

    if not is_image:
        try:
            ds = pydicom.dcmread(io.BytesIO(file_bytes))
            print(f"  Photometric: {getattr(ds,'PhotometricInterpretation','?')}")
            print(f"  BitsStored:  {getattr(ds,'BitsStored','?')}")
            print(f"  Size:        {getattr(ds,'Rows','?')} x {getattr(ds,'Columns','?')}")

            try:
                from pydicom.pixel_data_handlers.util import apply_voi_lut
                arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
            except Exception as e:
                print(f"  VOI LUT skipped ({e}), using raw pixels")
                arr = ds.pixel_array.astype(np.float32)

            if arr.ndim == 3 and arr.shape[0] < arr.shape[1]:
                arr = arr[0]

            arr_min, arr_max = arr.min(), arr.max()
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            else:
                arr = np.zeros_like(arr)
            arr = arr.astype(np.uint8)

            photometric = getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2').strip()
            if photometric == 'MONOCHROME1':
                arr = 255 - arr

            if arr.ndim == 3:
                arr = np.mean(arr, axis=2).astype(np.uint8)

            print(f"  DICOM ready: shape={arr.shape}")
            return arr

        except Exception as e:
            raise HTTPException(400, f"Failed to read DICOM: {e}")
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("L")
        return np.array(img)


# ── Breast detection ──────────────────────────────────────────────────────────

def detect_breast_mask(image_array):
    mask = (image_array > TISSUE_THRESH).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    return mask.astype(bool)


def get_breast_bbox(breast_mask):
    rows = np.any(breast_mask, axis=1)
    cols = np.any(breast_mask, axis=0)
    if not rows.any() or not cols.any():
        return None
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    return int(x_min), int(y_min), int(x_max), int(y_max)


# ── Patch extraction ──────────────────────────────────────────────────────────

def extract_patches(image_array, breast_mask):
    bbox = get_breast_bbox(breast_mask)
    if bbox is None:
        return []
    x_min, y_min, x_max, y_max = bbox
    stride = int(PATCH_SIZE * (1 - OVERLAP))
    patches = []
    y = y_min
    while y + PATCH_SIZE <= y_max:
        x = x_min
        while x + PATCH_SIZE <= x_max:
            patch      = image_array[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            patch_mask = breast_mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            if np.sum(patch_mask) / (PATCH_SIZE*PATCH_SIZE) >= MIN_TISSUE_RATIO:
                patches.append((patch, x, y))
            x += stride
        y += stride
    return patches


# ── OBB NMS ───────────────────────────────────────────────────────────────────

def nms_obb(boxes, scores):
    if not boxes:
        return []

    def aabb(box):
        return min(box[0::2]), min(box[1::2]), max(box[0::2]), max(box[1::2])

    order = np.argsort(scores)[::-1]
    keep  = []
    while len(order) > 0:
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ax1,ay1,ax2,ay2 = aabb(boxes[i])
        area_a = max(0,ax2-ax1)*max(0,ay2-ay1)
        remaining = []
        for j in order[1:]:
            bx1,by1,bx2,by2 = aabb(boxes[j])
            area_b = max(0,bx2-bx1)*max(0,by2-by1)
            inter  = max(0,min(ax2,bx2)-max(ax1,bx1))*max(0,min(ay2,by2)-max(ay1,by1))
            if inter/(area_a+area_b-inter+1e-8) <= NMS_THRESHOLD:
                remaining.append(j)
        order = np.array(remaining)
    return keep


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def serve_frontend():
    return FileResponse(Path(__file__).parent / "index.html")

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)

@app.post("/load")
async def load_image_endpoint(file: UploadFile = File(...)):
    """Load and render image to disk without running inference."""
    file_bytes = await file.read()
    filename   = file.filename or "upload"
    gray = load_image_gray(file_bytes, filename)
    orig_h, orig_w = gray.shape
    Image.fromarray(gray).save(str(LAST_IMAGE_PATH), format="JPEG", quality=90)
    print(f"  Image loaded: {orig_w}x{orig_h}")
    return JSONResponse({"image_width": orig_w, "image_height": orig_h})


@app.get("/health")
def health():
    return {"status": "ok", "model_path": str(MODEL_PATH), "model_exists": MODEL_PATH.exists()}


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = DEFAULT_CONF,
):
    file_bytes = await file.read()
    filename   = file.filename or "upload"

    # 1. Load grayscale
    gray = load_image_gray(file_bytes, filename)
    orig_h, orig_w = gray.shape

    # 2. Save image to disk — served as /static/last.jpg (avoids large JSON)
    Image.fromarray(gray).save(str(LAST_IMAGE_PATH), format="JPEG", quality=90)
    print(f"  Image saved: {LAST_IMAGE_PATH} ({orig_w}x{orig_h})")

    # 3. Detect breast mask
    breast_mask = detect_breast_mask(gray)
    bbox        = get_breast_bbox(breast_mask)
    roi         = bbox if bbox else (0, 0, orig_w, orig_h)

    # 4. Extract patches
    patches = extract_patches(gray, breast_mask)
    if not patches:
        return JSONResponse({
            "image_width": orig_w, "image_height": orig_h,
            "roi": {"x1": roi[0], "y1": roi[1], "x2": roi[2], "y2": roi[3]},
            "num_patches": 0, "detections": [],
            "warning": "No breast tissue detected"
        })

    print(f"  Patches: {len(patches)}")

    # 5. YOLO-OBB inference
    model = get_model()
    all_boxes, all_scores = [], []

    for patch_arr, patch_x, patch_y in patches:
        results = model.predict(source=Image.fromarray(patch_arr),
                                conf=confidence, save=False, verbose=False)
        result  = results[0]
        if result.obb is None or len(result.obb) == 0:
            continue
        boxes_np = result.obb.xyxyxyxy.cpu().numpy()
        confs_np = result.obb.conf.cpu().numpy()
        for box, conf in zip(boxes_np, confs_np):
            flat = box.reshape(-1).tolist()
            flat[0::2] = [v + patch_x for v in flat[0::2]]
            flat[1::2] = [v + patch_y for v in flat[1::2]]
            all_boxes.append(flat)
            all_scores.append(float(conf))

    print(f"  Raw: {len(all_boxes)}  After NMS: ", end="")
    keep = nms_obb(all_boxes, all_scores)
    print(len(keep))

    detections = []
    for i in keep:
        box = [round(v, 1) for v in all_boxes[i]]
        detections.append({
            "points": [
                {"x": box[0], "y": box[1]},
                {"x": box[2], "y": box[3]},
                {"x": box[4], "y": box[5]},
                {"x": box[6], "y": box[7]},
            ],
            "score": round(all_scores[i], 4),
        })

    # Small JSON only — browser fetches image via /static/last.jpg
    return JSONResponse({
        "image_width":  orig_w,
        "image_height": orig_h,
        "roi": {"x1": roi[0], "y1": roi[1], "x2": roi[2], "y2": roi[3]},
        "num_patches":  len(patches),
        "detections":   detections,
    })


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
