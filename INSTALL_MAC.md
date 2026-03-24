# PrevisionDX BAC Viewer — Mac Installation Guide

---

## What You Need

- A Mac (Intel or Apple Silicon / M1/M2/M3)
- Google Chrome
- The model file: `model.pt`

---

## Step 1 — Install Python

Open **Terminal** (press `Cmd + Space`, type `Terminal`, press Enter).

Check if Python is already installed:
```bash
python3 --version
```

If you see `Python 3.9` or higher → skip to Step 2.

If not, install it from the official website:
👉 https://www.python.org/downloads/mac-osx/

Download and run the installer. Default options are fine.

---

## Step 2 — Set Up the Project

1. **Copy the project folder** (`PrevisionDX_viewer`) to a convenient location, e.g. your Desktop or Documents.

2. The folder should contain:
```
PrevisionDX_viewer/
├── server.py
├── index.html
├── requirements.txt
├── README.md
└── model.pt          ← place the model file here
```

---

## Step 3 — Install Dependencies

In Terminal, navigate to the project folder:
```bash
cd ~/Desktop/PrevisionDX_viewer
```
*(adjust the path if you placed it elsewhere)*

Install all required Python packages:
```bash
pip3 install -r requirements.txt
```

This will install: FastAPI, Uvicorn, Ultralytics (YOLO), PyDICOM, OpenCV, Pillow, NumPy.

> **Apple Silicon (M1/M2/M3) note:** If you see an error during install, try:
> ```bash
> pip3 install -r requirements.txt --no-cache-dir
> ```

---

## Step 4 — Run the Server

In Terminal (from the project folder):
```bash
python3 server.py
```

You should see:
```
Uvicorn running on http://0.0.0.0:8000
```

**Leave this Terminal window open** while using the app.

---

## Step 5 — Open the Viewer

Open **Google Chrome** and go to:
```
http://localhost:8000
```

The PrevisionDX BAC Viewer will load.

---

## Using the App

1. **Drag & drop** a mammogram (DICOM or JPG) onto the upload area, or click to browse
2. Adjust the **Confidence** slider if needed (default 0.25)
3. Click **RUN DETECTION**
4. View the findings as a colored overlay
5. Use **scroll** to zoom in/out, **click + drag** to pan
6. Toggle findings on/off, change overlay color and opacity using the left panel

---

## Stopping the Server

In Terminal, press `Ctrl + C`.

---

## Restarting Next Time

Just repeat Step 4 — dependencies only need to be installed once:
```bash
cd ~/Desktop/PrevisionDX_viewer
python3 server.py
```
Then open `http://localhost:8000` in Chrome.

---

## Troubleshooting

**"command not found: pip3"**
→ Try `python3 -m pip install -r requirements.txt`

**"Address already in use" on port 8000**
→ Another process is using the port. Run on a different port:
```bash
python3 -m uvicorn server:app --host 0.0.0.0 --port 8001
```
Then open `http://localhost:8001` in Chrome.

**"Model not found" error**
→ Make sure `model.pt` is in the same folder as `server.py`.

**Slow on first run**
→ Normal — the model loads into memory on the first detection. Subsequent runs are faster.

**Permission denied**
→ Run: `chmod +x server.py` then try again.

---

## System Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | macOS 11 Big Sur | macOS 13 Ventura or later |
| RAM | 8 GB | 16 GB |
| Python | 3.9 | 3.11 |
| Browser | Chrome | Chrome |
