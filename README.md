# 📊 Visistant Enhanced — NL-to-Visualization Chatbot

An enhanced implementation of the **Visistant** paper architecture with two new features:
- 🎙️ **Voice Input** — speak your query instead of typing
- 🔗 **Multi-File Join** — merge two CSVs and query across combined columns

---

## 🏗️ Architecture

```
User Query (text or 🎙️ voice)
    ↓
[Optional] Multi-File Join (inner/left/right/outer)
    ↓
Initial Prompt Generation  (column names, types, top-20 categorical values)
    ↓
Manual Buffer Window Memory  (k=3 window)
    ↓
Google Gemini 2.5 Flash (temperature=0.1)
    ↓
Generated Plotly Code
    ↓
Code Extraction + Execution
    ↓
Plotly Chart rendered in Streamlit
    ↓
(Optional) Gemini Vision → AI Insights
```

---

## ⚙️ Setup & Run

### 1. Create a virtual environment

```bash
python -m venv venv

# Mac/Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a Google Gemini API Key

Visit: https://makersuite.google.com/app/apikey

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🚀 Usage

### Single File Mode
1. Enter your **API key** in the sidebar
2. Upload a **CSV file**
3. Select **Mode** (Default or Advanced)
4. Type or use 🎙️ voice input to ask a question

### Multi-File Join Mode
1. Upload **2 or more CSV files**
2. Switch to **Multi-File Join** mode in the sidebar
3. Select Left & Right datasets, join keys, and join type
4. Click **⚡ Apply Join**
5. Ask questions about the merged dataset

### Voice Input
1. Expand the 🎙️ **Voice Input** panel above the chat box
2. Click **"Click to Speak"** (Chrome/Edge recommended)
3. Speak your query
4. Click **"Use Voice Query →"** then **Send ▶**

---

## 📋 Feature Summary

| Feature | Detail |
|---------|--------|
| LLM | `gemini-2.5-flash` |
| Memory | `ConversationBufferWindowMemory (k=3)` |
| Temperature | `0.1` |
| Chart Library | Plotly Express + Graph Objects |
| Insights | Gemini Vision on chart image |
| Voice Input | Web Speech API (Chrome/Edge) |
| Multi-File Join | inner / left / right / outer merge |

---

## 📦 File Structure

```
visistant_enhanced/
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 🔧 Troubleshooting

**Voice not working** — Use Chrome or Edge. Firefox does not support Web Speech API.

**Join errors** — Make sure both CSVs have a common column with matching values for the join key.

**"Gemini Vision not available"** — Insights fall back to JSON-based text analysis automatically.

**Charts not rendering** — Rephrase your query. The LLM occasionally misidentifies column names.
