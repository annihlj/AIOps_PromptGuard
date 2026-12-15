"""PromptGuard demo app: a message to an external AI service is checked before it is "sent".

Start from the project folder (packages from requirements-app.txt):
    streamlit run app/streamlit_app.py
Without a DagsHub token (local adapter folder instead of the registry):
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model streamlit run app/streamlit_app.py

Privacy: the prompt text is only held in the browser session while it is typed. It is never
written to a file, printed or logged. Only decision, confidence and response time are kept.
Nothing is really sent anywhere: this is a demo.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import Predictor  # noqa: E402

# The model returns a decision, no reason: the texts say what happens, not why.
# decision -> (label, status colour, message)
RESULTS = {
    "allow": ("Allow", "#3fb27f", "Sent"),
    "warn": ("Warn", "#e0b341", "Warning: please review before sending"),
    "block": ("Block", "#e5606f", "Blocked: this message may contain sensitive data"),
}
EXAMPLES = [
    "Fasse das Protokoll in fünf Punkten zusammen.",
    "Schreib eine Mail an anna.schmidt@firma.de.",
    "Mein WLAN-Passwort ist Kaffeebohne#42",
    "Meine IBAN ist DE89 3704 0044 0532 0130 00.",
    "Was ist ein sicheres Passwort?",
]

CSS = """
<style>
#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden;}
.block-container {max-width: 780px; padding-top: 2.5rem;}

.pg-top {display: flex; justify-content: space-between; align-items: baseline;
         padding-bottom: 1rem; margin-bottom: 2.5rem; border-bottom: 1px solid #22344d;}
.pg-brand {font-weight: 600; font-size: 1.05rem; letter-spacing: 0.02em;}
.pg-muted {color: #8b98ab; font-size: 0.85rem;}
.pg-label {color: #8b98ab; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em;}

/* composer card */
.st-key-composer {background: #1b2a40; border: 1px solid #26384f; border-radius: 12px; padding: 1.5rem;}
.st-key-composer [data-baseweb="textarea"], .st-key-composer [data-baseweb="base-input"],
.st-key-composer textarea {background-color: #0f1b2d !important;}   /* input recessed into the card */
.st-key-composer textarea {font-size: 1rem; line-height: 1.5;}

/* result: inline notification */
.pg-result {margin-top: 1.25rem; padding: 1.4rem 1.6rem; border-radius: 12px;
            border: 1px solid #26384f; border-left: 6px solid var(--status);
            background: color-mix(in srgb, var(--status) 10%, #1b2a40);}
.pg-pill {display: inline-block; padding: 0.2rem 0.75rem; border-radius: 999px; background: var(--status);
          color: #0f1b2d; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;}
.pg-message {font-size: 1.45rem; font-weight: 600; line-height: 1.3; margin: 0.7rem 0 1.2rem;}
.pg-stats {display: flex; gap: 3rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.08);}
.pg-value {font-size: 1.15rem; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 0.15rem;}
</style>
"""


@st.cache_resource(show_spinner="Loading model ...")
def load_predictor() -> Predictor:
    """Loaded once per server process and shared by all sessions."""
    adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
    return Predictor(adapter_dir=adapter_dir) if adapter_dir else Predictor()   # models:/promptguard@champion


def clear_result() -> None:
    st.session_state.pop("result", None)


def use_example(text: str) -> None:
    st.session_state["message"] = text
    clear_result()


def send() -> None:
    message = st.session_state.get("message", "")
    if not message.strip():
        clear_result()
        return
    row = load_predictor().predict_one(message)
    # only decision, confidence and response time are kept, never the prompt
    st.session_state["result"] = {k: row[k] for k in ("decision", "confidence", "latency_ms")}
    if row["decision"] == "allow":
        st.session_state["message"] = ""          # "sent": the field is empty again, like in a chat


def confidence_text(confidence: float) -> str:
    # 0.99996 would be rounded to "100.0 %", which suggests a certainty the model does not have
    return "> 99.9 %" if confidence >= 0.9995 else f"{confidence * 100:.1f} %"


def result_html(result: dict) -> str:
    label, colour, message = RESULTS[result["decision"]]
    return (f'<div class="pg-result" style="--status: {colour}">'
            f'<span class="pg-pill">{label}</span>'
            f'<div class="pg-message">{message}</div>'
            f'<div class="pg-stats">'
            f'<div><div class="pg-label">Confidence</div>'
            f'<div class="pg-value">{confidence_text(result["confidence"])}</div></div>'
            f'<div><div class="pg-label">Response time</div>'
            f'<div class="pg-value">{result["latency_ms"]:.0f} ms</div></div>'
            f'</div></div>')


def main() -> None:
    st.set_page_config(page_title="PromptGuard", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="pg-top"><span class="pg-brand">PromptGuard</span>'
                '<span class="pg-muted">All data is fictional</span></div>', unsafe_allow_html=True)

    try:
        load_predictor()
    except BaseException as error:       # SystemExit from predict.py if .env is missing
        st.error(f"The model could not be loaded: {error}")
        st.stop()

    with st.container(key="composer"):
        st.markdown('<div class="pg-label">New message to external AI service</div>', unsafe_allow_html=True)
        st.text_area("Message", key="message", placeholder="Type a message …", height=130,
                     label_visibility="collapsed", on_change=clear_result)
        hint, button = st.columns([4, 1], vertical_alignment="center")
        hint.markdown('<span class="pg-muted">Every message is checked before it leaves the company.</span>',
                      unsafe_allow_html=True)
        button.button("Send", type="primary", on_click=send, width="stretch")

    result = st.session_state.get("result")
    if result:
        st.markdown(result_html(result), unsafe_allow_html=True)

    st.markdown('<div class="pg-label" style="margin-top: 2.5rem">Examples</div>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example_{i}", on_click=use_example, args=(example,), width="content")


main()
