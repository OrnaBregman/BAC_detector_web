# PrevisionDX BAC Viewer — Windows Installation Guide

---

## What You Need

- Windows 10 or 11
- Google Chrome
- The model file: `model.pt`

---

## Step 1 — Install Python

Open **Command Prompt** (press `Win + R`, type `cmd`, press Enter).

Check if Python is already installed:
```cmd
python --version
```

If you see `Python 3.9` or higher → skip to Step 2.

If not, install it from the official website:
👉 https://www.python.org/downloads/windows/

> ⚠️ During installation, check **"Add Python to PATH"** before clicking Install.

---

## Step 2 — Set Up the Project

1. **Copy the project folder** (`PrevisionDX_viewer`) to a convenient location, e.g. `C:\PrevisionDX_viewer`.

2. The folder should contain:
```
PrevisionDX_viewer\
├── server.py
├── index.html
├── requirements.txt
├── README.md
└── model.pt          ← place the model file here
```

---

## Step 3 — Install Dependencies

In Command Prompt, navigate to the project folder:
```cmd
cd C:\PrevisionDX_viewer
```

Install all required Python packages:
```cmd
pip install -r requirements.txt
```

---

## Step 4 — Run the Server

In Command Prompt (from the project folder):
```cmd
python server.py
```

You should see:
```
Uvicorn running on http://0.0.0.0:8000
```

**Leave this window open** while using the app.

> If Windows Firewall shows a popup, click **Allow**.

---

## Step 5 — Open the Viewer

Open **Google Chrome** and go to:
```
http://localhost:8000
```

---

## Stopping the Server

In Command Prompt, press `Ctrl + C`.

## Restarting Next Time

```cmd
cd C:\PrevisionDX_viewer
python server.py
```
Then open `http://localhost:8000` in Chrome.
