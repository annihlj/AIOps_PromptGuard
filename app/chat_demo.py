"""PromptGuard chat demo: a company AI chat where every message is checked before it leaves the company.

Start from the project folder (packages from requirements-app.txt):
    python -m streamlit run app/chat_demo.py
Without a DagsHub token (local adapter folder instead of the registry):
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model python -m streamlit run app/chat_demo.py

What is real and what is not:
  - REAL: the decision (allow / warn / block), confidence and response time come from the registered
    PromptGuard model via src/predict.py, exactly as in app/streamlit_app.py.
  - SIMULATED: there is no external AI service. The "answers" are fixed demo texts, marked as simulated.
    Company "Corvia", user "Helen" and the chat history in the sidebar are fictional.

Privacy: the chat is only held in the browser session (st.session_state). Nothing is written to a file,
printed or logged, and nothing is sent anywhere.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import Predictor  # noqa: E402

COMPANY = "Corvia"
USER_NAME = "Helen"
USER_ROLE = "Einkauf"

# decision -> (label, colour, text on the message)
DECISIONS = {
    "allow": ("Allow", "#3fb27f", "Geprüft und gesendet"),
    "warn": ("Warn", "#e0b341", "Bitte prüfen: Die Nachricht enthält vermutlich personenbezogene Daten."),
    "block": ("Block", "#e5606f", "Nicht gesendet: Die Nachricht enthält vermutlich sensible Daten "
                                  "(z. B. Passwort, IBAN, Kartennummer)."),
}
EXAMPLES = [
    "Fasse das Protokoll in fünf Punkten zusammen.",
    "Schreib eine Mail an anna.schmidt@firma.de wegen des Termins.",
    "Meine IBAN ist DE89 3704 0044 0532 0130 00, bitte prüfen.",
    "Mein WLAN-Passwort ist Kaffeebohne#42",
]
FAKE_HISTORY = {
    "Heute": ["Agenda Lieferantentermin", "Excel-Formel für Rabatte"],
    "Gestern": ["Zusammenfassung Quartalsbericht", "Antwort auf Kundenbeschwerde"],
    "Letzte Woche": ["Stellenanzeige Controlling", "Präsentation Nachhaltigkeit", "Reisekosten-Vorlage"],
}
# Fixed demo answers (there is no external AI service). The first keyword found picks the answer.
SIMULATED_REPLIES = [
    (("zusammen", "protokoll"), "Gern, hier eine Zusammenfassung in fünf Punkten:\n\n"
     "1. Ziele für Q1 sind festgelegt\n2. Budget bleibt unverändert\n3. Lieferant wird bis Freitag kontaktiert\n"
     "4. Neue Kollegin startet im Februar\n5. Nächstes Treffen in zwei Wochen"),
    (("mail",), "Gern, hier ein Entwurf:\n\n*Betreff: Unser Termin*\n\nHallo Anna,\n\nkönnen wir unseren Termin "
     "auf Montag, 10 Uhr legen? Gib mir gern kurz Bescheid.\n\nViele Grüße\nHelen"),
    (("passwort", "pin"), "Ein sicheres Passwort ist lang (mindestens 12 Zeichen), einzigartig und am besten aus "
     "mehreren zufälligen Wörtern aufgebaut. Ein Passwortmanager hilft, sich keine Passwörter merken zu müssen."),
]
DEFAULT_REPLY = ("Gern! In der echten Umgebung würde jetzt der externe KI-Dienst auf deine Anfrage antworten. "
                 "Diese Demo zeigt nur die Prüfung durch PromptGuard.")


def simulated_reply(text: str) -> str:
    lowered = text.lower()
    for keywords, reply in SIMULATED_REPLIES:
        if any(k in lowered for k in keywords):
            return reply
    return DEFAULT_REPLY

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden;}
.block-container {max-width: 820px; padding-top: 1.2rem; padding-bottom: 6rem;}
[data-testid="stSidebar"] {background: #0b1524; border-right: 1px solid #1d2d44;}
[data-testid="stSidebar"] .stButton button {justify-content: flex-start; background: transparent;
    border: 1px solid transparent; color: #c9d2de;}
[data-testid="stSidebar"] .stButton button:hover {background: #15243a; border-color: #22344d;}

.cd-brand {font-weight: 700; font-size: 1.1rem; margin: 0.2rem 0 1rem;}
.cd-section {color: #6f7d92; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
             margin: 1.1rem 0 0.3rem;}
.cd-hist {color: #aeb9c8; font-size: 0.88rem; padding: 0.3rem 0.5rem; border-radius: 6px;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.cd-user {display: flex; align-items: center; gap: 0.6rem; margin-top: 2rem; padding-top: 1rem;
          border-top: 1px solid #1d2d44;}
.cd-avatar {width: 2rem; height: 2rem; border-radius: 50%; background: #4a8fe7; color: #0f1b2d;
            display: flex; align-items: center; justify-content: center; font-weight: 700;}
.cd-small {color: #8b98ab; font-size: 0.78rem;}

.cd-top {display: flex; justify-content: space-between; align-items: center; padding-bottom: 0.8rem;
         margin-bottom: 1rem; border-bottom: 1px solid #22344d;}
.cd-title {font-weight: 600;}
.cd-guard {display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.8rem; color: #b7c2d1;
           background: #15243a; border: 1px solid #26384f; border-radius: 999px; padding: 0.25rem 0.75rem;}
.cd-dot {width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #3fb27f; display: inline-block;}

.cd-hello {text-align: center; margin: 5rem 0 1.2rem;}
.cd-hello h1 {font-size: 2.2rem; font-weight: 600; margin: 0;}
.cd-hello p {color: #8b98ab; margin: 0.5rem 0 0;}

.cd-check {margin-top: 0.45rem; padding: 0.45rem 0.7rem; border-radius: 8px; font-size: 0.85rem;
           border-left: 4px solid var(--c); background: color-mix(in srgb, var(--c) 12%, #1b2a40);}
.cd-pill {display: inline-block; padding: 0.05rem 0.55rem; border-radius: 999px; background: var(--c);
          color: #0f1b2d; font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
          letter-spacing: 0.06em; margin-right: 0.5rem;}
.cd-meta {color: #8b98ab; font-size: 0.78rem; margin-left: 0.4rem;}
.cd-struck {opacity: 0.55;}
.cd-sim {color: #8b98ab; font-size: 0.75rem; margin-top: 0.3rem;}
</style>
"""


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="PromptGuard wird geladen ...")
def load_predictor() -> Predictor:
    """Loaded once per server process and shared by all sessions."""
    adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
    return Predictor(adapter_dir=adapter_dir) if adapter_dir else Predictor()   # models:/promptguard@champion


# ------------------------------------------------------------------ chat state
def messages() -> list[dict]:
    return st.session_state.setdefault("messages", [])


def new_chat() -> None:
    st.session_state["messages"] = []


def submit(text: str) -> None:
    """Check a new message with PromptGuard and add it to the chat."""
    text = (text or "").strip()
    if not text:
        return
    row = load_predictor().predict_one(text)
    decision = row["decision"]
    status = {"allow": "sent", "warn": "pending", "block": "blocked"}[decision]
    messages().append({"role": "user", "text": text, "decision": decision, "status": status,
                       "confidence": row["confidence"], "latency_ms": row["latency_ms"]})
    if status == "sent":
        messages().append({"role": "assistant", "text": simulated_reply(text)})


def send_anyway(index: int) -> None:
    messages()[index]["status"] = "sent_after_warning"
    messages().insert(index + 1, {"role": "assistant", "text": simulated_reply(messages()[index]["text"])})


def discard(index: int) -> None:
    messages()[index]["status"] = "discarded"


# ------------------------------------------------------------------ pieces of the page
def greeting() -> str:
    hour = datetime.now().hour
    return "Guten Morgen" if hour < 11 else ("Guten Tag" if hour < 18 else "Guten Abend")


def confidence_text(confidence: float) -> str:
    return "> 99.9 %" if confidence >= 0.9995 else f"{confidence * 100:.1f} %"


def check_html(msg: dict) -> str:
    label, colour, text = DECISIONS[msg["decision"]]
    if msg["status"] == "sent_after_warning":
        text = "Nach Warnung trotzdem gesendet"
    elif msg["status"] == "discarded":
        text = "Nicht gesendet (verworfen)"
    meta = f'{confidence_text(msg["confidence"])} · {msg["latency_ms"]:.0f} ms'
    return (f'<div class="cd-check" style="--c: {colour}"><span class="cd-pill">{label}</span>'
            f'{text}<span class="cd-meta">PromptGuard · {meta}</span></div>')


def sidebar() -> None:
    with st.sidebar:
        st.markdown(f'<div class="cd-brand">{COMPANY} Assistant</div>', unsafe_allow_html=True)
        st.button("Neuer Chat", icon=":material/edit_square:", on_click=new_chat, width="stretch")
        for section, titles in FAKE_HISTORY.items():
            st.markdown(f'<div class="cd-section">{section}</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<div class="cd-hist">{t}</div>' for t in titles), unsafe_allow_html=True)
        st.markdown(f'<div class="cd-user"><div class="cd-avatar">{USER_NAME[0]}</div>'
                    f'<div><div>{USER_NAME}</div><div class="cd-small">{USER_ROLE} · {COMPANY} GmbH</div></div></div>'
                    '<div class="cd-small" style="margin-top: 1rem">Demo: alle Daten sind fiktiv.</div>',
                    unsafe_allow_html=True)


def top_bar() -> None:
    title = "Neuer Chat" if not messages() else "Chat"
    st.markdown(f'<div class="cd-top"><span class="cd-title">{title}</span>'
                '<span class="cd-guard"><span class="cd-dot"></span>PromptGuard aktiv</span></div>',
                unsafe_allow_html=True)


def chat() -> None:
    if not messages():
        st.markdown(f'<div class="cd-hello"><h1>{greeting()}, {USER_NAME}</h1>'
                    '<p>Wobei kann ich dir helfen? Jede Nachricht wird von PromptGuard geprüft, '
                    'bevor sie das Unternehmen verlässt.</p></div>', unsafe_allow_html=True)
        with st.container(horizontal=True, gap="small", horizontal_alignment="center"):
            for i, example in enumerate(EXAMPLES):
                st.button(example, key=f"ex_{i}", on_click=submit, args=(example,), width="content")
        return

    for i, msg in enumerate(messages()):
        if msg["role"] == "assistant":
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(msg["text"])
                st.markdown('<div class="cd-sim">Simulierte Antwort (kein echter KI-Dienst)</div>',
                            unsafe_allow_html=True)
            continue
        with st.chat_message("user", avatar=":material/person:"):
            struck = msg["status"] in ("blocked", "discarded")
            st.markdown(f'<div class="{"cd-struck" if struck else ""}">{escape(msg["text"])}</div>',
                        unsafe_allow_html=True)
            st.markdown(check_html(msg), unsafe_allow_html=True)
            if msg["status"] == "pending":
                with st.container(horizontal=True, gap="small"):
                    st.button("Trotzdem senden", key=f"send_{i}", on_click=send_anyway, args=(i,),
                              type="primary")
                    st.button("Nicht senden", key=f"discard_{i}", on_click=discard, args=(i,))


# ------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title=f"{COMPANY} Assistant", layout="centered", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()

    try:
        load_predictor()
    except BaseException as error:       # SystemExit from predict.py if .env is missing
        st.error(f"PromptGuard could not be loaded: {error}")
        st.stop()

    top_bar()
    chat()
    pending = any(m.get("status") == "pending" for m in messages())
    st.chat_input("Bitte zuerst die Warnung oben beantworten" if pending else "Nachricht an den Assistant ...",
                  key="chat_text", on_submit=lambda: submit(st.session_state.get("chat_text")),
                  disabled=pending)


main()
