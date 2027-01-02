"""PromptGuard chat demo: a company AI chat where every message is checked BEFORE it is sent.

Start from the project folder (packages from requirements-app.txt):
    python -m streamlit run app/chat_demo.py
Use the FastAPI service instead of loading the model in the app:
    PROMPTGUARD_API_URL=http://localhost:8000 python -m streamlit run app/chat_demo.py
    (Windows PowerShell: $env:PROMPTGUARD_API_URL="http://localhost:8000"; python -m streamlit run app/chat_demo.py)
Without a DagsHub token (local adapter folder instead of the registry):
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model python -m streamlit run app/chat_demo.py

How it works (feedback from the professor: check before sending, not a result under every message)
  1. The user writes a draft. The draft is checked when the field is left, with Ctrl+Enter, or at the
     latest when "Senden" is clicked. (Streamlit does not report every keystroke, so there is no live check.)
  2. The field gets a coloured frame and a status line with icon and text, and the send button reacts:
       allow  -> "Senden" sends the message
       warn   -> "Trotzdem senden" or "Bearbeiten"
       block  -> sending is locked until the text is changed
  3. Sent messages only get a small grey tick. Confidence and latency are hidden behind "Details".

What is real and what is not
  - REAL: the decision, confidence and latency come from the registered PromptGuard model
    (through the API, or directly through src/predict.py).
  - SIMULATED: there is no external AI service. The answers are fixed demo texts, marked as simulated.
    Company "Corvia", user "Helen" and the chat history in the sidebar are fictional.

Privacy: drafts and messages are only held in the browser session (st.session_state). Nothing is written
to a file, printed or logged by this app, and nothing is sent to an external AI service.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

API_URL = os.getenv("PROMPTGUARD_API_URL", "").rstrip("/")
COMPANY = "Corvia"
USER_NAME = "Helen"
USER_ROLE = "Einkauf"

# decision -> (label, colour, icon, status text under the input field)
STATUS = {
    "allow": ("Allow", "#3fb27f", "✓", "Keine sensiblen Daten erkannt. Die Nachricht kann gesendet werden."),
    "warn": ("Warn", "#e0b341", "!", "Enthält vermutlich personenbezogene Daten (z. B. Name, E-Mail, Telefon). "
                                    "Bitte prüfen, bevor du sendest."),
    "block": ("Block", "#e5606f", "✕", "Enthält vermutlich sensible Daten (z. B. Passwort, IBAN, Kartennummer). "
                                      "Senden ist gesperrt. Bitte entferne die Daten."),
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
     "auf Montag, 10 Uhr legen? Gib mir gern kurz Bescheid.\n\nViele Grüße  \nHelen"),
    (("passwort", "pin"), "Ein sicheres Passwort ist lang (mindestens 12 Zeichen), einzigartig und am besten aus "
     "mehreren zufälligen Wörtern aufgebaut. Ein Passwortmanager hilft, sich keine Passwörter merken zu müssen."),
]
DEFAULT_REPLY = ("Gern! In der echten Umgebung würde jetzt der externe KI-Dienst auf deine Anfrage antworten. "
                 "Diese Demo zeigt nur die Prüfung durch PromptGuard.")
LEGEND = """
**So prüft PromptGuard deine Nachricht**

Jede Nachricht wird geprüft, **bevor** sie das Unternehmen verlässt.

- :green[**✓ Allow**] Keine sensiblen Daten erkannt, die Nachricht wird gesendet.
- :orange[**! Warn**] Vermutlich personenbezogene Daten (Name, E-Mail, Telefon, Adresse). Du entscheidest, ob du sendest.
- :red[**✕ Block**] Vermutlich sensible Daten (Passwort, PIN, IBAN, Kartennummer). Senden ist gesperrt.

Die Prüfung macht ein KI-Modell. Es kann sich irren, z. B. erkennt es Passwörter im Alltagsstil
(„Kaffeebohne#42“) oft nur als Warn. Gib in dieser Demo nur fiktive Daten ein.
"""

CSS = """
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden;}
.block-container {max-width: 820px; padding-top: 1.2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {background: #0b1524; border-right: 1px solid #1d2d44;}
.cd-brand {font-weight: 700; font-size: 1.1rem; margin: 0.2rem 0 1rem;}
.cd-section {color: #6f7d92; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
             margin: 1.1rem 0 0.3rem;}
.cd-hist {color: #aeb9c8; font-size: 0.88rem; padding: 0.3rem 0.5rem; white-space: nowrap; overflow: hidden;
          text-overflow: ellipsis;}
.cd-user {display: flex; align-items: center; gap: 0.6rem; margin-top: 2rem; padding-top: 1rem;
          border-top: 1px solid #1d2d44;}
.cd-avatar {width: 2rem; height: 2rem; border-radius: 50%; background: #4a8fe7; color: #0f1b2d;
            display: flex; align-items: center; justify-content: center; font-weight: 700;}
.cd-small {color: #8b98ab; font-size: 0.78rem;}
.cd-title {font-weight: 600;}
.cd-guard {display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.8rem; color: #b7c2d1;
           background: #15243a; border: 1px solid #26384f; border-radius: 999px; padding: 0.25rem 0.75rem;}
.cd-dot {width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #3fb27f; display: inline-block;}
.cd-hello {text-align: center; margin: 3.5rem 0 1.2rem;}
.cd-hello h1 {font-size: 2.2rem; font-weight: 600; margin: 0;}
.cd-hello p {color: #8b98ab; margin: 0.5rem 0 0;}
.cd-tick {color: #6f7d92; font-size: 0.75rem; margin-top: 0.2rem;}
.cd-sim {color: #8b98ab; font-size: 0.75rem; margin-top: 0.3rem;}
.cd-status {display: flex; gap: 0.6rem; align-items: flex-start; padding: 0.55rem 0.8rem; border-radius: 8px;
            font-size: 0.88rem; border: 1px solid var(--c); background: color-mix(in srgb, var(--c) 12%, #15243a);}
.cd-icon {flex: none; width: 1.3rem; height: 1.3rem; border-radius: 50%; background: var(--c); color: #0f1b2d;
          display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.8rem;}
.cd-status b {margin-right: 0.3rem;}
.cd-hint {color: #6f7d92; font-size: 0.75rem; margin-top: 0.3rem;}
</style>
"""


# ------------------------------------------------------------------ model (API or direct)
@st.cache_resource(show_spinner="PromptGuard wird geladen ...")
def load_predictor():
    """Only used without API: the model is loaded once per server process."""
    from predict import Predictor
    adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
    return Predictor(adapter_dir=adapter_dir) if adapter_dir else Predictor()   # models:/promptguard@champion


def check(text: str) -> dict:
    """Ask PromptGuard. Returns {"decision", "confidence", "latency_ms"} or {"error": "..."}."""
    if not API_URL:
        return load_predictor().predict_one(text)
    body = json.dumps({"prompt": text}).encode("utf-8")
    request = urllib.request.Request(f"{API_URL}/predict", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:          # 422 invalid input, 503 model not available, ...
        return {"error": f"PromptGuard-API meldet Fehler {error.code}."}
    except (urllib.error.URLError, TimeoutError):
        return {"error": "PromptGuard-API ist nicht erreichbar."}


@st.cache_data(ttl=60, show_spinner=False)
def version_label() -> str:
    """Which model version is running: from GET /health of the API, or from the registry alias."""
    version = None
    try:
        if API_URL:
            with urllib.request.urlopen(f"{API_URL}/health", timeout=5) as response:
                version = json.loads(response.read().decode("utf-8")).get("model_version")
        elif os.getenv("PROMPTGUARD_ADAPTER_DIR"):
            version = "local"
        else:
            from mlflow import MlflowClient
            version = MlflowClient().get_model_version_by_alias("promptguard", "champion").version
    except Exception:                        # the model works, only the version number is unknown
        pass
    if version and str(version).startswith("local"):
        return "lokales Modell"
    return f"Modell v{version}" if version else "Modell unbekannt"


# ------------------------------------------------------------------ state
def state():
    s = st.session_state
    s.setdefault("messages", [])
    s.setdefault("draft", "")
    s.setdefault("checked_text", None)      # the text the current result belongs to
    s.setdefault("result", None)
    return s


def run_check() -> None:
    """Check the draft (on leaving the field, Ctrl+Enter, or before sending). Empty draft: no status."""
    s = state()
    text = s["draft"].strip()
    if not text:
        s["checked_text"], s["result"] = None, None
        return
    if text != s["checked_text"]:
        s["result"], s["checked_text"] = check(text), text


def simulated_reply(text: str) -> str:
    lowered = text.lower()
    for keywords, reply in SIMULATED_REPLIES:
        if any(k in lowered for k in keywords):
            return reply
    return DEFAULT_REPLY


def send(after_warning: bool = False) -> None:
    s = state()
    run_check()                              # a draft is always checked before it can leave
    result, text = s["result"], s["checked_text"]
    if not result or "error" in result or text is None:
        return
    if result["decision"] == "block" or (result["decision"] == "warn" and not after_warning):
        return                               # block: never sent. warn: only via "Trotzdem senden"
    s["messages"].append({"role": "user", "text": text, **{k: result[k] for k in
                          ("decision", "confidence", "latency_ms")}, "after_warning": after_warning})
    s["messages"].append({"role": "assistant", "text": simulated_reply(text)})
    s["draft"], s["checked_text"], s["result"] = "", None, None


def edit_draft() -> None:
    """Hide the warning so the user can change the text; it is checked again before sending."""
    s = state()
    s["checked_text"], s["result"] = None, None


def use_example(text: str) -> None:
    state()["draft"] = text
    run_check()


def new_chat() -> None:
    s = state()
    s["messages"], s["draft"], s["checked_text"], s["result"] = [], "", None, None


# ------------------------------------------------------------------ page parts
def greeting() -> str:
    hour = datetime.now().hour
    return "Guten Morgen" if hour < 11 else ("Guten Tag" if hour < 18 else "Guten Abend")


def sidebar() -> None:
    with st.sidebar:
        st.markdown(f'<div class="cd-brand">{COMPANY} Assistant</div>', unsafe_allow_html=True)
        st.button("Neuer Chat", icon=":material/edit_square:", on_click=new_chat, width="stretch")
        for section, titles in FAKE_HISTORY.items():
            st.markdown(f'<div class="cd-section">{section}</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<div class="cd-hist">{t}</div>' for t in titles), unsafe_allow_html=True)
        st.toggle("Details anzeigen (Confidence, Antwortzeit)", key="show_details")
        st.markdown(f'<div class="cd-user"><div class="cd-avatar">{USER_NAME[0]}</div>'
                    f'<div><div>{USER_NAME}</div><div class="cd-small">{USER_ROLE} · {COMPANY} GmbH</div></div></div>'
                    '<div class="cd-small" style="margin-top: 1rem">Demo: alle Daten sind fiktiv.</div>',
                    unsafe_allow_html=True)


def top_bar() -> None:
    left, right = st.columns([4, 3], vertical_alignment="center")
    left.markdown('<span class="cd-title">' + ("Chat" if state()["messages"] else "Neuer Chat") + "</span>",
                  unsafe_allow_html=True)
    with right, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        st.markdown('<span class="cd-guard" title="Modellversion aus der MLflow-Registry"><span class="cd-dot">'
                    f'</span>PromptGuard aktiv · {version_label()}</span>', unsafe_allow_html=True)
        with st.popover("?", help="Was bedeuten die Farben?"):
            st.markdown(LEGEND)
    st.divider()


def details(msg: dict) -> str:
    if not st.session_state.get("show_details"):
        return ""
    return f' · {STATUS[msg["decision"]][0]} · {msg["confidence"] * 100:.1f} % · {msg["latency_ms"]:.0f} ms'


def chat() -> None:
    s = state()
    if not s["messages"]:
        st.markdown(f'<div class="cd-hello"><h1>{greeting()}, {USER_NAME}</h1>'
                    '<p>Wobei kann ich dir helfen? Jede Nachricht wird von PromptGuard geprüft, '
                    'bevor sie das Unternehmen verlässt.</p></div>', unsafe_allow_html=True)
        with st.container(horizontal=True, gap="small", horizontal_alignment="center"):
            for i, example in enumerate(EXAMPLES):
                st.button(example, key=f"ex_{i}", on_click=use_example, args=(example,), width="content")
        return
    for msg in s["messages"]:
        if msg["role"] == "assistant":
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(msg["text"])
                st.markdown('<div class="cd-sim">Simulierte Antwort (kein echter KI-Dienst)</div>',
                            unsafe_allow_html=True)
        else:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(escape(msg["text"]))
                tick = "✓ Geprüft, nach Warnung gesendet" if msg["after_warning"] else "✓ Geprüft"
                st.markdown(f'<div class="cd-tick">{tick}{details(msg)}</div>', unsafe_allow_html=True)


def composer() -> None:
    s = state()
    result = s["result"] if s["checked_text"] == s["draft"].strip() else None
    decision = result.get("decision") if result and "error" not in result else None
    colour = STATUS[decision][1] if decision else "#33465f"
    # coloured frame around the input field, depending on the last check
    st.markdown(f'<style>.stTextArea textarea {{border: 2px solid {colour} !important;}}</style>',
                unsafe_allow_html=True)
    st.text_area("Nachricht", key="draft", height=100, placeholder="Nachricht an den Assistant ...",
                 label_visibility="collapsed", on_change=run_check)

    if result and "error" in result:
        st.error(result["error"])
    elif decision:
        label, colour, icon, text = STATUS[decision]
        extra = (f'<div class="cd-small">{result["confidence"] * 100:.1f} % · {result["latency_ms"]:.0f} ms</div>'
                 if st.session_state.get("show_details") else "")
        st.markdown(f'<div class="cd-status" style="--c: {colour}"><div class="cd-icon">{icon}</div>'
                    f'<div><b>{label}</b>{text}{extra}</div></div>', unsafe_allow_html=True)

    with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        if decision == "warn":
            st.button("Bearbeiten", on_click=edit_draft)
            st.button("Trotzdem senden", type="primary", on_click=send, kwargs={"after_warning": True})
        elif decision == "block":
            st.button("Senden gesperrt", type="primary", disabled=True, icon=":material/block:")
        else:
            st.button("Senden", type="primary", on_click=send, disabled=not s["draft"].strip(),
                      icon=":material/send:")
    st.markdown('<div class="cd-hint">Geprüft wird beim Verlassen des Feldes, mit Strg+Enter '
                'und vor jedem Senden.</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title=f"{COMPANY} Assistant", layout="centered", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    state()
    sidebar()
    if not API_URL:
        try:
            load_predictor()
        except BaseException as error:       # SystemExit from predict.py if .env is missing
            st.error(f"PromptGuard could not be loaded: {error}")
            st.stop()
    top_bar()
    chat()
    composer()


main()
