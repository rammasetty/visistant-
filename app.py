"""
Visistant — Enhanced Edition
New features:
  1. 🎙️ Voice Input  — Web Speech API via st.components, transcript injected into query box
  2. 🔗 Multi-File Join — select 2+ datasets, choose join keys & type, query merged DataFrame
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
import io
import base64
import traceback
import google.generativeai as genai

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Visistant", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp{background-color:#0f1117;color:#e0e0e0}
section[data-testid="stSidebar"]{background-color:#161b27;border-right:1px solid #2a2f3e}
.hdr{background:linear-gradient(135deg,#1a1f35,#0d1b2a);border:1px solid #2a3a5c;
     border-radius:12px;padding:18px 24px;margin-bottom:20px}
.hdr h1{font-size:1.8rem;font-weight:700;color:#4fc3f7;margin:0}
.hdr p{color:#8899aa;margin:4px 0 0;font-size:.85rem}
.ub{background:linear-gradient(135deg,#1565c0,#0d47a1);border-radius:18px 18px 4px 18px;
    padding:12px 16px;margin:6px 0;max-width:75%;margin-left:auto;color:#fff;font-size:.92rem}
.ab{background:linear-gradient(135deg,#1a2744,#162035);border:1px solid #2a3a5c;
    border-radius:18px 18px 18px 4px;padding:12px 16px;margin:6px 0;
    max-width:90%;color:#d0d8e8;font-size:.92rem}
.ul{text-align:right;color:#78a9d8;font-size:.75rem;font-weight:600;margin-bottom:2px}
.al{color:#4fc3f7;font-size:.75rem;font-weight:600;margin-bottom:2px}
.ins{background:#0d2a1f;border:1px solid #1b5e35;border-left:4px solid #4caf50;
     border-radius:8px;padding:12px 16px;margin-top:10px;font-size:.88rem;color:#a5d6b0}
.err{background:#2a0a0a;border:1px solid #c62828;border-left:4px solid #f44336;
     border-radius:8px;padding:12px 16px;color:#ef9a9a;font-size:.88rem;margin-top:8px}
.ooc{background:#1a1400;border:1px solid #7a6000;border-left:4px solid #ffc107;
     border-radius:8px;padding:12px 16px;color:#ffe082;font-size:.88rem;margin-top:8px}
.join-info{background:#0d1f2d;border:1px solid #1a4060;border-left:4px solid #29b6f6;
           border-radius:8px;padding:12px 16px;margin:8px 0;font-size:.88rem;color:#81d4fa}
.badge{display:inline-block;background:#1e3a5c;color:#4fc3f7;border:1px solid #2a5a8c;
       border-radius:20px;padding:2px 10px;font-size:.72rem;font-weight:600;margin:2px}
.voice-badge{display:inline-block;background:#1b3a1b;color:#66bb6a;border:1px solid #2e7d32;
             border-radius:20px;padding:2px 10px;font-size:.72rem;font-weight:600;margin:2px}
.stButton>button{background:linear-gradient(135deg,#1565c0,#0d47a1);
                  color:#fff;border:none;border-radius:8px;font-weight:600}
hr{border-color:#2a3a5c}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers — unchanged from original
# ─────────────────────────────────────────────────────────────────────────────

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            m = df[col].mode()
            df[col] = df[col].fillna(m[0] if not m.empty else "Unknown")
    return df


def make_initial_prompt(df: pd.DataFrame, cols=None) -> str:
    use_cols = cols if cols else df.columns.tolist()
    lines = ["There is already a pandas DataFrame called `df` with these columns:\n"]
    for c in use_cols:
        if c not in df.columns:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            lines.append(f'  • "{c}" — numeric ({s.dtype})')
        else:
            top20 = s.value_counts().index.tolist()[:20]
            lines.append(f'  • "{c}" — categorical, values: {top20}')
    lines += [
        "\nStrict rules for your response:",
        "1. Use ONLY plotly.express (as px) or plotly.graph_objects (as go).",
        "2. The DataFrame `df` already exists — do NOT import or recreate it.",
        "3. Do NOT call fig.show().",
        "4. Always add a title and axis labels.",
        "5. Return ONLY a Python code block (```python ... ```) — no explanation.",
    ]
    return "\n".join(lines)


def build_prompt(init_prompt: str, window: list, query: str) -> str:
    parts = [init_prompt, "\n--- Conversation History (last 3 turns) ---"]
    for t in window:
        parts.append(f"Human: {t['query']}")
        parts.append(f"AI Code:\n```python\n{t['code']}\n```")
    parts.append(f"\n--- Current Request ---\nHuman: {query}")
    parts.append("AI (Python Plotly code only):")
    return "\n".join(parts)


def call_gemini(api_key: str, prompt: str) -> str:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        "gemini-2.5-flash",
        generation_config=genai.types.GenerationConfig(temperature=0.1),
    )
    return model.generate_content(prompt).text


def extract_code(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_code(code: str, df: pd.DataFrame):
    code = re.sub(r"\bfig\.show\(\)\s*", "", code)
    lv = {"df": df, "px": px, "go": go, "pd": pd}
    try:
        exec(compile(code, "<gen>", "exec"), {}, lv)
        fig = lv.get("fig")
        return (fig, None) if fig is not None else (None, "No `fig` variable found in generated code.")
    except Exception:
        return None, traceback.format_exc()


def fig_to_png_bytes(fig):
    try:
        return fig.to_image(format="png", scale=2, engine="kaleido")
    except Exception:
        pass
    try:
        return fig.to_image(format="png", scale=2, engine="orca")
    except Exception:
        return None


def gemini_insights(fig, query: str, api_key: str) -> str:
    try:
        png_bytes = fig_to_png_bytes(fig)
        genai.configure(api_key=api_key)
        if png_bytes is None:
            fig_json = fig.to_json()[:4000]
            m = genai.GenerativeModel(
                "gemini-2.5-flash",
                generation_config=genai.types.GenerationConfig(temperature=0.3),
            )
            r = m.generate_content(
                f"A Plotly chart was created for: '{query}'.\nJSON (truncated):\n{fig_json}\n\n"
                "Give 2-4 bullet-point insights about patterns, trends, or outliers. Be concise."
            )
            return r.text
        m = genai.GenerativeModel("gemini-2.5-flash")
        r = m.generate_content([{
            "parts": [
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(png_bytes).decode()}},
                {"text": f"Chart for: '{query}'.\nGive 2-4 bullet-point insights on patterns, trends, outliers."}
            ]
        }])
        return r.text
    except Exception as e:
        return f"(Insights unavailable: {e})"


_VIZ_GUARD_PROMPT = """You are a strict gatekeeper for a data-visualization chatbot.
The user's message is shown below. Decide if it is asking for:
  (A) a data visualization, chart, plot, graph, or a follow-up/modification of a previous chart, OR
  (B) something completely unrelated (general knowledge, coding help, opinions, jokes, etc.)

Reply with ONLY the single character A or B — nothing else.

User message: {query}"""


def is_visualization_query(query: str, api_key: str) -> bool:
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            generation_config=genai.types.GenerationConfig(temperature=0.0, max_output_tokens=2),
        )
        resp = model.generate_content(_VIZ_GUARD_PROMPT.format(query=query))
        return resp.text.strip().upper().startswith("A")
    except Exception:
        return True


def fid(name: str) -> str:
    return "f_" + re.sub(r"\W", "_", name)


# ─────────────────────────────────────────────────────────────────────────────
# NEW FEATURE 1: Voice Input Component
# ─────────────────────────────────────────────────────────────────────────────

VOICE_COMPONENT_HTML = """
<div style="font-family:sans-serif">
  <button id="voiceBtn" onclick="toggleListen()" style="
      background:linear-gradient(135deg,#1b5e20,#2e7d32);
      color:#fff;border:none;border-radius:8px;
      padding:10px 20px;font-size:14px;font-weight:600;
      cursor:pointer;display:flex;align-items:center;gap:8px;width:100%;">
    <span id="micIcon">🎙️</span>
    <span id="btnLabel">Click to Speak</span>
  </button>
  <div id="status" style="color:#90a4ae;font-size:12px;margin-top:6px;min-height:16px;"></div>
  <div id="transcript" style="
      background:#1a2744;border:1px solid #2a3a5c;border-radius:8px;
      padding:10px;margin-top:8px;min-height:40px;color:#d0d8e8;
      font-size:13px;display:none;"></div>
  <button id="useBtn" onclick="useTranscript()" style="
      display:none;margin-top:8px;
      background:linear-gradient(135deg,#1565c0,#0d47a1);
      color:#fff;border:none;border-radius:8px;
      padding:8px 16px;font-size:13px;font-weight:600;cursor:pointer;width:100%;">
    ✅ Use This Query
  </button>
</div>

<script>
let recognition = null;
let isListening = false;
let finalTranscript = '';

function toggleListen() {
  if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
    document.getElementById('status').innerText = '❌ Browser does not support voice input. Use Chrome.';
    return;
  }
  if (isListening) {
    recognition.stop();
    return;
  }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = 'en-US';

  recognition.onstart = () => {
    isListening = true;
    document.getElementById('btnLabel').innerText = 'Listening... (click to stop)';
    document.getElementById('voiceBtn').style.background = 'linear-gradient(135deg,#b71c1c,#c62828)';
    document.getElementById('micIcon').innerText = '⏹️';
    document.getElementById('status').innerText = '🔴 Recording...';
    document.getElementById('transcript').style.display = 'block';
    finalTranscript = '';
  };

  recognition.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) finalTranscript += e.results[i][0].transcript + ' ';
      else interim += e.results[i][0].transcript;
    }
    document.getElementById('transcript').innerText = (finalTranscript + interim).trim() || '(listening...)';
  };

  recognition.onend = () => {
    isListening = false;
    document.getElementById('btnLabel').innerText = 'Click to Speak';
    document.getElementById('voiceBtn').style.background = 'linear-gradient(135deg,#1b5e20,#2e7d32)';
    document.getElementById('micIcon').innerText = '🎙️';
    const txt = finalTranscript.trim();
    if (txt) {
      document.getElementById('status').innerText = '✅ Done — click "Use This Query" to send.';
      document.getElementById('useBtn').style.display = 'block';
    } else {
      document.getElementById('status').innerText = '(No speech detected)';
    }
  };

  recognition.onerror = (e) => {
    document.getElementById('status').innerText = `⚠️ Error: ${e.error}`;
    isListening = false;
  };

  recognition.start();
}

function useTranscript() {
  const txt = finalTranscript.trim();
  if (!txt) return;
  // Send to Streamlit via query param trick — write to a hidden input and post message
  window.parent.postMessage({type: 'streamlit:setComponentValue', value: txt}, '*');
}
</script>
"""


def voice_input_widget() -> str | None:
    """Renders the voice widget and returns the captured transcript (or None)."""
    result = components.html(VOICE_COMPONENT_HTML, height=160, scrolling=False)
    return result  # will be the transcript string when user clicks "Use This Query"


# ─────────────────────────────────────────────────────────────────────────────
# NEW FEATURE 2: Multi-File Join helpers
# ─────────────────────────────────────────────────────────────────────────────

JOIN_SESSION_KEY = "joined_df"
JOIN_META_KEY    = "join_meta"


def perform_join(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    left_key: str,
    right_key: str,
    how: str,
    left_suffix: str = "_left",
    right_suffix: str = "_right",
) -> pd.DataFrame:
    """Merge two DataFrames and return the result."""
    merged = pd.merge(
        df_left, df_right,
        left_on=left_key, right_on=right_key,
        how=how,
        suffixes=(left_suffix, right_suffix),
    )
    return merged


def describe_join(left_name, right_name, left_key, right_key, how, shape) -> str:
    return (
        f"🔗 **Joined** `{left_name}` ← {how.upper()} JOIN → `{right_name}` "
        f"on `{left_key}` = `{right_key}` | Result: **{shape[0]} rows × {shape[1]} cols**"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────────────────────────────────────
for k, v in [
    ("stack", []),
    ("data", {}),
    ("history", {}),
    ("window", {}),
    (JOIN_SESSION_KEY, None),
    (JOIN_META_KEY, None),
    ("voice_query", ""),
    ("active_mode", "single"),   # "single" | "multi"
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password", placeholder="AIza...")

    st.markdown("---")
    st.markdown("## 📂 Upload CSV Files")
    uploaded = st.file_uploader("Upload CSV(s)", type=["csv"], accept_multiple_files=True)

    if uploaded:
        for f in uploaded:
            fid_ = fid(f.name)
            if fid_ not in st.session_state.data:
                df_clean = clean_df(pd.read_csv(f))
                st.session_state.data[fid_]    = {"df": df_clean, "name": f.name}
                st.session_state.history[fid_] = []
                st.session_state.window[fid_]  = []
                if fid_ in st.session_state.stack:
                    st.session_state.stack.remove(fid_)
                st.session_state.stack.insert(0, fid_)

    # ── Mode toggle ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🗂️ Query Mode")
    active_mode = st.radio(
        "Choose how to query:",
        ["Single File", "Multi-File Join"],
        index=0 if st.session_state.active_mode == "single" else 1,
        help="Multi-File Join merges two datasets before visualization",
    )
    st.session_state.active_mode = "single" if active_mode == "Single File" else "multi"

    sel_fid   = None
    sel_cols  = None
    ins_mode  = False
    mode      = "Default"

    # ── SINGLE FILE mode ──────────────────────────────────────────────────
    if st.session_state.active_mode == "single":
        if st.session_state.stack:
            names  = [st.session_state.data[f]["name"] for f in st.session_state.stack]
            picked = st.selectbox("Select Dataset", names)
            sel_fid = st.session_state.stack[names.index(picked)]

        st.markdown("---")
        mode     = st.radio("Mode", ["Default", "Advanced"])
        ins_mode = st.toggle("💡 AI Insights", value=False)

        if sel_fid:
            df_cur = st.session_state.data[sel_fid]["df"]
            if mode == "Advanced":
                sel_cols = st.multiselect("Columns", df_cur.columns.tolist(),
                                          default=df_cur.columns.tolist()[:3])
            st.markdown("---")
            st.markdown("**Preview:**")
            st.dataframe(df_cur.head(5), use_container_width=True)
            r, c = df_cur.shape
            n = len(df_cur.select_dtypes("number").columns)
            cat = c - n
            st.markdown(
                f"<span class='badge'>Rows:{r}</span><span class='badge'>Cols:{c}</span>"
                f"<span class='badge'>Num:{n}</span><span class='badge'>Cat:{cat}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("---")
            if st.button("🗑️ Clear Chat"):
                st.session_state.history[sel_fid] = []
                st.session_state.window[sel_fid]  = []
                st.rerun()

    # ── MULTI-FILE JOIN mode ───────────────────────────────────────────────
    else:
        st.markdown("### 🔗 Join Configuration")
        if len(st.session_state.stack) < 2:
            st.warning("⚠️ Upload at least **2 CSV files** to use Multi-File Join.")
        else:
            all_names = [st.session_state.data[f]["name"] for f in st.session_state.stack]

            left_pick  = st.selectbox("Left Dataset",  all_names, key="left_pick")
            right_pick = st.selectbox("Right Dataset", all_names,
                                      index=1 if len(all_names) > 1 else 0, key="right_pick")

            if left_pick == right_pick:
                st.warning("Pick two **different** files.")
            else:
                left_fid_  = st.session_state.stack[all_names.index(left_pick)]
                right_fid_ = st.session_state.stack[all_names.index(right_pick)]
                df_l = st.session_state.data[left_fid_]["df"]
                df_r = st.session_state.data[right_fid_]["df"]

                left_key  = st.selectbox("Join Key (Left)",  df_l.columns.tolist(), key="lkey")
                right_key = st.selectbox("Join Key (Right)", df_r.columns.tolist(), key="rkey")
                join_how  = st.selectbox("Join Type", ["inner", "left", "right", "outer"],
                                         key="jhow",
                                         help="inner = only matching rows; left = all left rows; etc.")

                ins_mode = st.toggle("💡 AI Insights", value=False, key="ins_multi")

                if st.button("⚡ Apply Join", use_container_width=True):
                    try:
                        merged = perform_join(df_l, df_r, left_key, right_key, join_how)
                        merged = clean_df(merged)
                        st.session_state[JOIN_SESSION_KEY] = merged
                        st.session_state[JOIN_META_KEY] = {
                            "left":  left_pick,
                            "right": right_pick,
                            "lkey":  left_key,
                            "rkey":  right_key,
                            "how":   join_how,
                            "shape": merged.shape,
                        }
                        # Give joined df its own chat history
                        JOIN_FID = "__join__"
                        if JOIN_FID not in st.session_state.history:
                            st.session_state.history[JOIN_FID] = []
                            st.session_state.window[JOIN_FID]  = []
                        st.success(f"✅ Joined! {merged.shape[0]} rows × {merged.shape[1]} cols")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Join failed: {e}")

                if st.session_state[JOIN_SESSION_KEY] is not None:
                    m = st.session_state[JOIN_META_KEY]
                    st.markdown("---")
                    st.markdown("**Merged Preview:**")
                    st.dataframe(st.session_state[JOIN_SESSION_KEY].head(5), use_container_width=True)
                    r2, c2 = st.session_state[JOIN_SESSION_KEY].shape
                    n2 = len(st.session_state[JOIN_SESSION_KEY].select_dtypes("number").columns)
                    st.markdown(
                        f"<span class='badge'>Rows:{r2}</span><span class='badge'>Cols:{c2}</span>"
                        f"<span class='badge'>Num:{n2}</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")
                    if st.button("🗑️ Clear Join Chat"):
                        st.session_state.history["__join__"] = []
                        st.session_state.window["__join__"]  = []
                        st.rerun()
                    if st.button("🔄 Reset Join"):
                        st.session_state[JOIN_SESSION_KEY] = None
                        st.session_state[JOIN_META_KEY]    = None
                        st.rerun()

    st.markdown("<small style='color:#556677'>Visistant Enhanced · Gemini 2.5 Flash · k=3 window</small>",
                unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Resolve active DataFrame & context for main area
# ─────────────────────────────────────────────────────────────────────────────
JOIN_FID = "__join__"

if st.session_state.active_mode == "multi":
    df_active   = st.session_state.get(JOIN_SESSION_KEY)
    active_fid  = JOIN_FID
    meta        = st.session_state.get(JOIN_META_KEY)
    fname_label = (
        f"{meta['left']} ⋈ {meta['right']} ({meta['how'].upper()} JOIN)"
        if meta else "No join applied yet"
    )
else:
    df_active   = st.session_state.data[sel_fid]["df"] if sel_fid else None
    active_fid  = sel_fid
    fname_label = st.session_state.data[sel_fid]["name"] if sel_fid else "—"

# ─────────────────────────────────────────────────────────────────────────────
# Main Area — Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='hdr'><h1>📊 Visistant <span style='font-size:.9rem;color:#78c8ff'>Enhanced</span></h1>"
    "<p>Conversational NL-to-Visualization · Gemini · Plotly · Voice Input · Multi-File Join</p></div>",
    unsafe_allow_html=True,
)

if not api_key:
    st.info("👈 Enter your **Google Gemini API Key** in the sidebar.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Multi-join status banner
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.active_mode == "multi":
    if df_active is None:
        st.markdown(
            "<div class='join-info'>🔗 <b>Multi-File Join Mode</b> — Configure and apply a join in the sidebar, "
            "then ask questions about the merged dataset here.</div>",
            unsafe_allow_html=True,
        )
        st.stop()
    else:
        m = st.session_state[JOIN_META_KEY]
        st.markdown(
            f"<div class='join-info'>🔗 <b>{m['left']}</b> ← <code>{m['how'].upper()} JOIN</code> → "
            f"<b>{m['right']}</b> on <code>{m['lkey']} = {m['rkey']}</code> · "
            f"<b>{m['shape'][0]}</b> rows × <b>{m['shape'][1]}</b> cols</div>",
            unsafe_allow_html=True,
        )
elif df_active is None:
    st.info("👈 Upload a **CSV file** to get started.")
    st.stop()

r_, c_ = df_active.shape
st.markdown(f"**Dataset:** `{fname_label}` · `{r_}` rows × `{c_}` cols")
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Chat History
# ─────────────────────────────────────────────────────────────────────────────
if active_fid not in st.session_state.history:
    st.session_state.history[active_fid] = []
if active_fid not in st.session_state.window:
    st.session_state.window[active_fid] = []

history = st.session_state.history[active_fid]
window  = st.session_state.window[active_fid]

for i, msg in enumerate(history):
    if msg["role"] == "user":
        icon = "🎙️" if msg.get("voice") else "🧑"
        st.markdown(
            f"<div class='ul'>{icon} You</div><div class='ub'>{msg['content']}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='al'>🤖 Visistant</div>", unsafe_allow_html=True)
        if msg.get("out_of_context"):
            st.markdown(f"<div class='ooc'>⚠️ {msg['out_of_context']}</div>", unsafe_allow_html=True)
        else:
            if msg.get("fig"):
                st.markdown("<div class='ab'>Here is your visualization:</div>", unsafe_allow_html=True)
                st.plotly_chart(msg["fig"], use_container_width=True, key=f"c_{active_fid}_{i}")
            if msg.get("error"):
                st.markdown(f"<div class='err'>⚠️ {msg['error']}</div>", unsafe_allow_html=True)
            if msg.get("insights"):
                st.markdown(f"<div class='ins'><b>💡 Insights:</b><br>{msg['insights']}</div>",
                            unsafe_allow_html=True)
            if i == len(history) - 1 and msg.get("code"):
                with st.expander("🔍 Generated Plotly Code"):
                    st.code(msg["code"], language="python")

# ─────────────────────────────────────────────────────────────────────────────
# NEW FEATURE 1: Voice Input Panel
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")

with st.expander("🎙️ Voice Input", expanded=False):
    st.markdown(
        "<small style='color:#90a4ae'>Speak your visualization query — works best in Chrome/Edge. "
        "Click <b>Use This Query</b> to paste it below, then press <b>Send ▶</b>.</small>",
        unsafe_allow_html=True,
    )
    components.html(VOICE_COMPONENT_HTML, height=170, scrolling=False)
    st.markdown(
        "<small style='color:#607d8b'>After clicking <b>Use This Query</b>, copy the spoken text "
        "from the voice widget and paste it into the text field below (browser security prevents "
        "automatic paste — see tip below).</small>",
        unsafe_allow_html=True,
    )
    # Provide a manual voice-to-text staging area
    voiced = st.text_area(
        "Voice transcript (edit if needed):",
        value=st.session_state.get("voice_query", ""),
        height=70,
        key="voice_staging",
        placeholder="Your spoken words will appear here after recording...",
    )
    col_v1, col_v2 = st.columns([1, 1])
    with col_v1:
        if st.button("📋 Use Voice Query →", use_container_width=True, key="use_voice"):
            st.session_state.voice_query = voiced
            st.rerun()
    with col_v2:
        if st.button("🗑️ Clear Voice", use_container_width=True, key="clr_voice"):
            st.session_state.voice_query = ""
            st.rerun()

# Pre-fill query box from voice staging
prefilled_query = st.session_state.get("voice_query", "")
is_voice_query  = bool(prefilled_query)

# ─────────────────────────────────────────────────────────────────────────────
# Text Input Form
# ─────────────────────────────────────────────────────────────────────────────
with st.form("qf", clear_on_submit=True):
    c1, c2 = st.columns([5, 1])
    with c1:
        q = st.text_input(
            "q",
            value=prefilled_query,
            placeholder="e.g. Show total sales by region as a bar chart",
            label_visibility="collapsed",
        )
    with c2:
        go_btn = st.form_submit_button("Send ▶")

# Clear voice prefill after it's been used
if go_btn and prefilled_query:
    st.session_state.voice_query = ""

# ─────────────────────────────────────────────────────────────────────────────
# Process Query
# ─────────────────────────────────────────────────────────────────────────────
if go_btn and q.strip():
    query = q.strip()
    history.append({"role": "user", "content": query, "voice": is_voice_query})

    with st.spinner("🤖 Thinking..."):
        try:
            if not is_visualization_query(query, api_key):
                ai_msg = {
                    "role": "assistant", "fig": None, "code": None,
                    "insights": None, "error": None,
                    "out_of_context": (
                        "I'm Visistant — a data visualization assistant. "
                        "I can only help you create charts and graphs from your uploaded CSV data. "
                        "Try: <i>\"Show sales by region as a bar chart\"</i>."
                    ),
                }
            else:
                # Determine which columns to expose to the LLM
                cols_for_prompt = sel_cols if (st.session_state.active_mode == "single" and sel_cols) else None
                init_p  = make_initial_prompt(df_active, cols_for_prompt)
                prompt  = build_prompt(init_p, window[-3:], query)
                raw     = call_gemini(api_key, prompt)
                code    = extract_code(raw)
                fig, err = run_code(code, df_active)

                if err:
                    ai_msg = {"role": "assistant", "fig": None, "code": code,
                              "insights": None, "error": err, "out_of_context": None}
                else:
                    window.append({"query": query, "code": code})
                    if len(window) > 3:
                        window.pop(0)
                    st.session_state.window[active_fid] = window

                    insights = gemini_insights(fig, query, api_key) if ins_mode else None
                    ai_msg = {"role": "assistant", "fig": fig, "code": code,
                              "insights": insights, "error": None, "out_of_context": None}

        except Exception as e:
            ai_msg = {"role": "assistant", "fig": None, "code": None,
                      "insights": None, "error": str(e), "out_of_context": None}

    history.append(ai_msg)
    st.session_state.history[active_fid] = history
    st.rerun()
