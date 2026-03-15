# 🏏 IPL Predictor — Web App

A full ML-powered cricket prediction web app built on real Cricsheet data.

## 📁 Folder Structure
```
ipl_predictor/
├── app.py              ← Flask backend + ML models
├── requirements.txt    ← Python dependencies
├── README.md
├── templates/
│   └── index.html      ← Web UI
└── ipl_data/           ← ⚠️  YOU MUST ADD THIS
    ├── 1082591.yaml
    ├── 1082592.yaml
    └── ... (1169 files)
```

## 🚀 Setup (One Time)

### Step 1 — Add your data
Extract your `ipl_male.zip` into this folder so you have:
```
ipl_predictor/ipl_data/1082591.yaml  (and all other .yaml files)
```

### Step 2 — Install dependencies
Open terminal in this folder and run:
```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
python app.py
```

### Step 4 — Open in browser
Visit: **http://localhost:5000**

---

## ⏱️ First Load Time
The app trains the ML models on startup (~5–8 min).
After that, predictions are instant.

## 🔮 What It Predicts
- **Match winner** with win % for each team
- **Model confidence level**
- **First innings score** with range
- **Why** — reasons behind the prediction
- **Each player** — runs range, strike rate, wickets range
- **Form trends** — 📈 in form / 📉 out of form / ➡️ steady

## 📊 Features Used
- Exponentially weighted recent form (last 8 matches)
- Head-to-head history (weighted by recency)
- Venue-specific averages
- Career statistics
- Toss advantage
- Form trend (slope of last N innings)
