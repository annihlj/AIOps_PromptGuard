"""PromptGuard chat demo for the Hugging Face Space (Gradio): every message is checked BEFORE it is sent.

The same demo as app/chat_demo.py (Streamlit), rebuilt with Gradio because a Gradio Space runs for free
on Hugging Face (CPU Basic). The model, the decision rule and the texts are the same.

Run locally from the project folder (packages from requirements-app.txt plus gradio):
    python deploy/gradio_space/app.py
Use the FastAPI service (app/api.py) instead of loading the model in the app:
    PROMPTGUARD_API_URL=http://127.0.0.1:8000 python deploy/gradio_space/app.py
Without a DagsHub token (local adapter folder instead of the registry):
    PROMPTGUARD_ADAPTER_DIR=models/run_722a01b2/model python deploy/gradio_space/app.py
Another registered version instead of the champion, e.g. to test a new version before its release:
    PROMPTGUARD_MODEL_URI=models:/promptguard/2 python deploy/gradio_space/app.py
On a Space this is a variable (Settings > Variables and secrets > New variable), best on a copy of the Space.

On the Space the model is loaded once at startup from models:/promptguard@champion. The DagsHub
token comes from the Space secrets (MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD),
never from a file in the repository.

How it works
  1. The draft is checked while typing (the last keystroke wins) and always again before sending.
  2. A status box with colour, icon and text shows the result, and the buttons react:
       allow  -> "Senden" sends the message
       warn   -> "Trotzdem senden" or "Bearbeiten"
       block  -> sending is locked until the text is changed
  3. Sent messages only get a small grey tick. Confidence and latency are hidden behind "Details".
  4. The top bar shows which model version is running (e.g. "Modell v1"), so a release or a rollback
     can be seen directly after the restart.
  5. "Details" also shows live statistics since the start of the app: number of checks, share of
     allow / warn / block and the p95 response time (target below 100 ms).

What is real and what is not
  - REAL: the decision, confidence and latency come from the registered PromptGuard model.
  - SIMULATED: there is no external AI service. The answers are fixed demo texts, marked as simulated.
    Company "Corvia", user "Helen" and the chat history in the sidebar are fictional.

Privacy: drafts and messages only live in the open browser session. The live statistics keep only
decision and response time in memory (no texts) and are gone after a restart. Nothing is written to a file,
printed or logged by this app, and nothing is sent to an external AI service.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import Counter, deque
import sys
import urllib.error
import urllib.request
from datetime import datetime
from html import escape
from pathlib import Path

try:
    # ZeroGPU Spaces need the "spaces" package imported before torch and at least one function marked with
    # @spaces.GPU, otherwise the Space does not start. PromptGuard itself runs on the CPU, so this is a placeholder.
    import spaces  # pyright: ignore[reportMissingImports]  (only exists on Hugging Face ZeroGPU)

    @spaces.GPU
    def _zero_gpu_placeholder() -> None:
        pass

    # On ZeroGPU torch reports a GPU even outside @spaces.GPU functions. PEFT would then try to load the
    # LoRA adapter onto that GPU and fail ("No CUDA GPUs are available"). PromptGuard runs on the CPU,
    # so torch is told that there is no GPU. The model and the decision rule are not changed.
    import torch
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
except ImportError:                          # locally and on CPU Spaces the package is not installed
    pass

import gradio as gr

HERE = Path(__file__).resolve().parent
# On the Space, src/ lies next to this file. In the repository it is two folders up.
PROJECT_DIR = HERE if (HERE / "src").exists() else HERE.parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

API_URL = os.getenv("PROMPTGUARD_API_URL", "").rstrip("/")
COMPANY = "Corvia"
USER_NAME = "Helen"
USER_ROLE = "Einkauf"

# decision -> (label, colour, icon, status text)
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
SIMULATED_NOTE = '\n\n<span class="cd-sim">Simulierte Antwort (kein echter KI-Dienst)</span>'
def badge(decision: str) -> str:
    label, colour, icon, _ = STATUS[decision]
    return (f'<span class="cd-badge" style="--c: {colour}"><span class="cd-icon">{icon}</span>{label}</span>')


# Legend behind the small "?" button at the top right (a <details> element, opens and closes without code)
LEGEND = f"""
<div class="cd-legend-title">So prüft PromptGuard deine Nachricht</div>
<p>Jede Nachricht wird geprüft, <b>bevor</b> sie das Unternehmen verlässt.</p>
<div class="cd-legend-row">{badge("allow")}<span>Keine sensiblen Daten erkannt, die Nachricht wird gesendet.</span></div>
<div class="cd-legend-row">{badge("warn")}<span>Vermutlich personenbezogene Daten (Name, E-Mail, Telefon, Adresse).
  Du entscheidest, ob du sendest.</span></div>
<div class="cd-legend-row">{badge("block")}<span>Vermutlich sensible Daten (Passwort, PIN, IBAN, Kartennummer).
  Senden ist gesperrt.</span></div>
<p class="cd-small">Die Prüfung macht ein KI-Modell. Es kann sich irren, z. B. erkennt es Passwörter im Alltagsstil
(„Kaffeebohne#42“) oft nur als Warn. <b>Gib in dieser Demo nur fiktive Daten ein.</b></p>
"""
def top_bar(version_label: str) -> str:
    return f"""
<div class="cd-top">
  <span class="cd-title">Chat</span>
  <div class="cd-top-right">
    <span class="cd-guard" title="Modellversion aus der MLflow-Registry"><span class="cd-dot"></span>PromptGuard aktiv
      <span class="cd-version">· {escape(version_label)}</span></span>
    <details class="cd-help">
      <summary title="Was bedeuten die Farben?">?</summary>
      <div class="cd-popover">{LEGEND}</div>
    </details>
  </div>
</div>
"""

CSS = """
footer {display: none !important;}
.cd-brand {font-weight: 700; font-size: 1.1rem; margin: 0.2rem 0 0.6rem;}
.cd-section {color: var(--body-text-color-subdued); font-size: 0.72rem; text-transform: uppercase;
             letter-spacing: 0.08em; margin: 1rem 0 0.3rem;}
.cd-hist {font-size: 0.88rem; padding: 0.25rem 0.4rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.cd-user {display: flex; align-items: center; gap: 0.6rem; margin-top: 1.4rem; padding-top: 1rem;
          border-top: 1px solid var(--border-color-primary);}
.cd-avatar {width: 2rem; height: 2rem; border-radius: 50%; background: #4a8fe7; color: #ffffff;
            display: flex; align-items: center; justify-content: center; font-weight: 700;}
.cd-small {color: var(--body-text-color-subdued); font-size: 0.78rem;}
.cd-top {display: flex; justify-content: space-between; align-items: center;}
.cd-title {font-weight: 600; font-size: 1.05rem;}
.cd-guard {display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.8rem;
           color: var(--body-text-color-subdued);}
.cd-version {color: var(--body-text-color-subdued);}
.cd-stats {font-size: 0.8rem; line-height: 1.55; margin-top: 0.4rem;}
.cd-stats b {font-weight: 600;}
.cd-dot {width: 0.55rem; height: 0.55rem; border-radius: 50%; background: #3fb27f; display: inline-block;}
.cd-hello {text-align: center; width: min(560px, 90%); margin: 0 auto;}
.cd-hello h1 {font-size: 2rem; font-weight: 600; margin: 0; letter-spacing: -0.02em;}
.cd-hello p {color: var(--body-text-color-subdued); margin: 0.6rem 0 0; padding-bottom: 1.4rem;
             border-bottom: 1px solid var(--border-color-primary);}
.cd-tick, .cd-sim {color: var(--body-text-color-subdued); font-size: 0.75rem;}
.cd-status {display: flex; gap: 0.6rem; align-items: flex-start; padding: 0.55rem 0.8rem; border-radius: 12px;
            font-size: 0.88rem; background: color-mix(in srgb, var(--c) 11%, transparent);}
.cd-icon {flex: none; width: 1.3rem; height: 1.3rem; border-radius: 50%; background: var(--c); color: #0f1b2d;
          display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.8rem;}
.cd-status b {margin-right: 0.3rem;}
.cd-error {--c: #e5606f;}
.cd-hint {color: var(--body-text-color-subdued); font-size: 0.75rem;}
#cd-draft textarea {border: 1.5px solid var(--border-color-primary) !important;}
#cd-draft.cd-allow textarea {border-color: #3fb27f !important;}
#cd-draft.cd-warn textarea {border-color: #e0b341 !important;}
#cd-draft.cd-block textarea {border-color: #e5606f !important;}
.cd-examples {gap: 0.5rem !important; justify-content: center;}
.cd-examples button {font-size: 0.8rem !important; font-weight: 400 !important; border-radius: 999px !important;
                     padding: 0.4rem 0.9rem !important; flex: 0 1 auto !important; min-width: 0 !important;
                     color: var(--body-text-color-subdued) !important;}
.cd-examples button:hover {color: var(--body-text-color) !important;}
/* chat: no frame around the chat area, user messages as a soft bubble, answers without a bubble */
#cd-chat, #cd-chat > div, #cd-chat .bubble-wrap {background: transparent !important; border: none !important;
                                                 box-shadow: none !important;}
#cd-chat {flex: 1 1 0 !important; min-height: 160px !important;}
#cd-chat .message {border: none !important; box-shadow: none !important;}
#cd-chat .message.user {background: var(--background-fill-secondary) !important; border-radius: 18px !important;}
#cd-chat .message.bot {background: transparent !important; padding-left: 0 !important;}
#cd-draft textarea {border-radius: 16px !important; padding: 0.8rem 1rem !important;}
.form {background: transparent !important; border: none !important; box-shadow: none !important;}
#cd-draft, #cd-details, #cd-status-box {padding: 0 !important;}
#cd-chat .top-panel, #cd-chat button[aria-label="Clear"] {display: none !important;}
/* one comfortable reading width on every screen, centred like common chat apps */
/* The page uses the full width, so the chat scrollbar sits at the right edge like on any web page.
   Everything else, and the messages inside the chat, keep one reading width in the middle. */
.main.fillable {max-width: none !important; padding-right: 0 !important;}
.cd-narrow {max-width: 880px !important; width: 100% !important;
                                         margin-left: auto !important; margin-right: auto !important;}
#cd-chat .message-wrap {max-width: 880px; margin: 0 auto !important; padding-right: 12px;}
#cd-sidebar {background: var(--background-fill-secondary) !important; border-right: 1px solid var(--border-color-primary);}
#cd-sidebar button {justify-content: flex-start; font-weight: 500;}
.cd-top-right {display: flex; align-items: center; gap: 0.5rem; position: relative;}
.cd-help summary {list-style: none !important; cursor: pointer; width: 1.9rem; height: 1.9rem; padding: 0 !important;
                  margin: 0 !important; border: 1px solid var(--border-color-primary); border-radius: 999px;
                  display: grid !important; place-items: center; line-height: 1 !important;
                  font-weight: 600; font-size: 0.85rem;}
.cd-help summary::marker {content: "";}
.cd-help summary::-webkit-details-marker {display: none;}
.cd-help[open] summary {background: var(--background-fill-secondary);}
.cd-popover {position: absolute; right: 0; top: 2.4rem; z-index: 50; width: min(440px, 90vw);
             padding: 0.9rem 1rem; border-radius: 10px; font-size: 0.88rem; line-height: 1.45;
             background: var(--background-fill-primary); border: 1px solid var(--border-color-primary);
             box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);}
.cd-popover p {margin: 0.4rem 0;}
.cd-legend-title {font-weight: 600; margin-bottom: 0.2rem;}
.cd-legend-row {display: flex; gap: 0.6rem; align-items: flex-start; margin: 0.45rem 0;}
.cd-badge {flex: none; display: inline-flex; align-items: center; gap: 0.35rem; min-width: 4.6rem;
           font-weight: 600; color: var(--c);}
.cd-badge .cd-icon {width: 1.15rem; height: 1.15rem; font-size: 0.7rem;}
/* thin, elegant scrollbar without track: soft grey in light mode, dark grey in dark mode */
* {scrollbar-width: thin; scrollbar-color: rgba(0, 0, 0, 0.22) transparent;}
.dark * {scrollbar-color: rgba(255, 255, 255, 0.16) transparent;}
"""


# Plain design: Inter font, no grey boxes, no frames around the blocks, neutral buttons.
# Every colour has a light and a dark value (the page follows the light / dark mode of the browser).
THEME = gr.themes.Base(
    primary_hue="slate",
    neutral_hue="zinc",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#ffffff", body_background_fill_dark="#111114",
    body_text_color_subdued="#6b6b74", body_text_color_subdued_dark="#9a9aa3",
    input_placeholder_color="#9a9aa3", input_placeholder_color_dark="#6b6b74",
    background_fill_primary="#ffffff", background_fill_primary_dark="#111114",
    background_fill_secondary="#f6f6f7", background_fill_secondary_dark="#18181c",
    border_color_primary="#e6e6e9", border_color_primary_dark="#2a2a30",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_shadow="none", block_shadow_dark="none",
    panel_background_fill="transparent", panel_background_fill_dark="transparent", panel_border_width="0px",
    input_background_fill="#ffffff", input_background_fill_dark="#18181c",
    input_background_fill_focus="#ffffff", input_background_fill_focus_dark="#18181c",
    input_border_width="1px", input_shadow="none", input_shadow_dark="none",
    input_shadow_focus="none", input_shadow_focus_dark="none",
    checkbox_label_background_fill="transparent", checkbox_label_background_fill_dark="transparent",
    checkbox_label_background_fill_hover="transparent", checkbox_label_background_fill_hover_dark="transparent",
    checkbox_label_border_width="0px", checkbox_label_shadow="none", checkbox_label_padding="0px",
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="#f2f2f4", button_secondary_background_fill_hover_dark="#1f1f24",
    button_secondary_border_color="#e6e6e9", button_secondary_border_color_dark="#2a2a30",
    button_secondary_shadow="none", button_secondary_shadow_hover="none", button_secondary_shadow_active="none",
    button_primary_background_fill="#18181b", button_primary_background_fill_dark="#f4f4f5",
    button_primary_background_fill_hover="#3f3f46", button_primary_background_fill_hover_dark="#d4d4d8",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#18181b",
    button_primary_border_color="transparent", button_primary_border_color_dark="transparent",
    button_primary_shadow="none", button_primary_shadow_hover="none", button_primary_shadow_active="none",
)


# ------------------------------------------------------------------ model (API or direct)
_predictor = None
_load_error = None
MODEL_URI = os.getenv("PROMPTGUARD_MODEL_URI") or None          # default: models:/promptguard@champion
_model_version = None


def load_predictor():
    """Loads the model once per server process (only used without API)."""
    global _predictor, _load_error, _model_version
    if _predictor is None and _load_error is None:
        try:
            from predict import Predictor
            adapter_dir = os.getenv("PROMPTGUARD_ADAPTER_DIR")
            if adapter_dir:
                _predictor, _model_version = Predictor(adapter_dir=adapter_dir), "local"
            else:
                _predictor = Predictor(model_uri=MODEL_URI)
                _model_version = registry_version(_predictor.source)
        except BaseException as error:       # SystemExit from predict.py if the token is missing
            _load_error = str(error) or type(error).__name__
    return _predictor


def registry_version(model_uri: str) -> str | None:
    """"models:/promptguard@champion" -> version behind the alias, "models:/promptguard/2" -> "2" (as in app/api.py)."""
    try:
        name_part = model_uri.removeprefix("models:/")
        if "@" in name_part:
            from mlflow import MlflowClient
            name, alias = name_part.split("@", 1)
            return str(MlflowClient().get_model_version_by_alias(name, alias).version)
        if "/" in name_part:
            return name_part.split("/", 1)[1]
    except Exception:                        # the model works, only the version number is unknown
        pass
    return None


def api_version() -> str | None:
    """Model version reported by the FastAPI service (GET /health)."""
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=5) as response:
            return json.loads(response.read().decode("utf-8")).get("model_version")
    except Exception:
        return None


def version_label() -> str:
    version = api_version() if API_URL else (load_predictor() and _model_version)
    if version == "local" or (version and version.startswith("local")):
        return "lokales Modell"
    return f"Modell v{version}" if version else "Modell unbekannt"


# ------------------------------------------------------------------ live statistics (memory only, no texts)
_stats_lock = threading.Lock()
_latencies: deque = deque(maxlen=10_000)      # last 10,000 response times in ms
_decisions: Counter = Counter()
_errors = 0


def record(result: dict) -> None:
    global _errors
    with _stats_lock:
        if "error" in result:
            _errors += 1
        else:
            _latencies.append(float(result["latency_ms"]))
            _decisions[result["decision"]] += 1


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile: 95 % of the checks were at most this fast."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def stats_html() -> str:
    with _stats_lock:
        latencies, decisions, errors = list(_latencies), dict(_decisions), _errors
    total = sum(decisions.values())
    if not total:
        return '<div class="cd-stats cd-small">Live-Statistik: noch keine Prüfung seit dem Start.</div>'
    shares = " · ".join(f'<span style="color: {STATUS[d][1]}">{STATUS[d][0]} {decisions.get(d, 0) / total:.0%}</span>'
                        for d in ("allow", "warn", "block"))
    value = p95(latencies)
    target = "unter dem Ziel von 100 ms" if value < 100 else "über dem Ziel von 100 ms"
    note = "" if total >= 20 else "<br>Noch wenige Prüfungen, der p95 ist erst ab etwa 20 aussagekräftig."
    error_line = f"<br>Fehler: {errors}" if errors else ""
    return (f'<div class="cd-stats"><b>Live-Statistik seit dem Start</b><br>'
            f'<span class="cd-small">{total} Prüfungen (alle Besucher, auch Entwürfe beim Tippen)</span><br>'
            f'{shares}<br>p95 Antwortzeit: <b>{value:.0f} ms</b> <span class="cd-small">({target})</span>'
            f'<span class="cd-small">{error_line}{note}</span></div>')


def check(text: str) -> dict:
    """Ask PromptGuard and count the result for the live statistics (decision and time only)."""
    result = ask(text)
    record(result)
    return result


def ask(text: str) -> dict:
    """Returns {"decision", "confidence", "latency_ms"} or {"error": "..."}."""
    if not API_URL:
        predictor = load_predictor()
        if predictor is None:
            return {"error": f"PromptGuard konnte nicht geladen werden: {_load_error}"}
        try:
            return predictor.predict_one(text)
        except Exception:                    # the text is not repeated in the message
            return {"error": "PromptGuard konnte diese Nachricht nicht prüfen."}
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


def simulated_reply(text: str) -> str:
    lowered = text.lower()
    for keywords, reply in SIMULATED_REPLIES:
        if any(k in lowered for k in keywords):
            return reply
    return DEFAULT_REPLY


# ------------------------------------------------------------------ view helpers
def status_html(result: dict | None, show_details: bool) -> str:
    if not result:
        return ""
    if "error" in result:
        return (f'<div class="cd-status cd-error"><div class="cd-icon">!</div>'
                f'<div>{escape(result["error"])}</div></div>')
    label, colour, icon, text = STATUS[result["decision"]]
    extra = (f'<div class="cd-small">{result["confidence"] * 100:.1f} % · {result["latency_ms"]:.0f} ms</div>'
             if show_details else "")
    return (f'<div class="cd-status" style="--c: {colour}"><div class="cd-icon">{icon}</div>'
            f'<div><b>{label}</b>{text}{extra}</div></div>')


def view(result: dict | None, show_details: bool, has_text: bool):
    """Status box, frame colour of the input field and which buttons are visible."""
    decision = result.get("decision") if result and "error" not in result else None
    return (
        gr.update(value=status_html(result, show_details), visible=bool(result)),
        gr.update(elem_classes=["cd-narrow", f"cd-{decision}"] if decision else ["cd-narrow"]),
        gr.update(visible=decision in (None, "allow"), interactive=has_text and not (result and "error" in result)),
        gr.update(visible=decision == "warn"),                      # Bearbeiten
        gr.update(visible=decision == "warn"),                      # Trotzdem senden
        gr.update(visible=decision == "block"),                     # Senden gesperrt
        gr.update(value=stats_html(), visible=show_details),        # live statistics in the sidebar
    )


def greeting() -> str:
    hour = datetime.now().hour
    return "Guten Morgen" if hour < 11 else ("Guten Tag" if hour < 18 else "Guten Abend")


# ------------------------------------------------------------------ events
def on_type(text: str, show_details: bool):
    """Check the draft while typing. Empty draft: no status."""
    clean = text.strip()
    result = check(clean) if clean else None
    return (clean if clean else None, result, *view(result, show_details, bool(clean)))


def on_send(text: str, checked_text, result, messages, show_details: bool, after_warning: bool = False):
    clean = text.strip()
    if clean and clean != checked_text:      # a draft is always checked before it can leave
        checked_text, result = clean, check(clean)
    can_send = (clean and result and "error" not in result
                and (result["decision"] == "allow" or (result["decision"] == "warn" and after_warning)))
    if not can_send:
        return (text, messages, checked_text, result, gr.update(visible=not messages),
                *view(result, show_details, bool(clean)))
    tick = "✓ Geprüft, nach Warnung gesendet" if after_warning else "✓ Geprüft"
    if show_details:
        tick += (f' · {STATUS[result["decision"]][0]} · {result["confidence"] * 100:.1f} %'
                 f' · {result["latency_ms"]:.0f} ms')
    messages = messages + [
        {"role": "user", "content": f'{escape(clean)}\n\n<span class="cd-tick">{tick}</span>'},
        {"role": "assistant", "content": simulated_reply(clean) + SIMULATED_NOTE},
    ]
    return ("", messages, None, None, gr.update(visible=False), *view(None, show_details, False))


def on_send_anyway(text, checked_text, result, messages, show_details):
    return on_send(text, checked_text, result, messages, show_details, after_warning=True)


def on_edit(show_details: bool):
    """Hide the warning so the user can change the text; it is checked again while typing."""
    return (None, None, *view(None, show_details, True))


def on_new_chat(show_details: bool):
    return ([], "", None, None, gr.update(visible=True), *view(None, show_details, False))


def on_details(checked_text, result, show_details: bool):
    return view(result, show_details, bool(checked_text))


# ------------------------------------------------------------------ page
def build() -> gr.Blocks:
    with gr.Blocks(title=f"{COMPANY} Assistant", analytics_enabled=False, fill_height=True) as demo:
        checked_text = gr.State(None)        # the text the current result belongs to
        result = gr.State(None)

        with gr.Sidebar(open=True, elem_id="cd-sidebar"):
            gr.HTML(f'<div class="cd-brand">{COMPANY} Assistant</div>')
            new_chat_btn = gr.Button("＋  Neuer Chat", size="sm")
            gr.HTML("".join(f'<div class="cd-section">{section}</div>'
                            + "".join(f'<div class="cd-hist">{t}</div>' for t in titles)
                            for section, titles in FAKE_HISTORY.items()))
            show_details = gr.Checkbox(label="Details anzeigen (Confidence, Antwortzeit)", value=False,
                                       elem_id="cd-details")
            stats = gr.HTML("", visible=False, padding=False)
            gr.HTML(f'<div class="cd-user"><div class="cd-avatar">{USER_NAME[0]}</div>'
                    f'<div><div>{USER_NAME}</div><div class="cd-small">{USER_ROLE} · {COMPANY} GmbH</div></div></div>'
                    '<div class="cd-small" style="margin-top: 1rem">Demo: alle Daten sind fiktiv.</div>')

        gr.HTML(top_bar(version_label()), elem_classes=["cd-narrow"])

        chatbot = gr.Chatbot(
            value=[], show_label=False, elem_id="cd-chat",
            scale=1,             # the chat fills the free height, the input field stays at the bottom
            sanitize_html=True, buttons=["copy"],
            placeholder=(f'<div class="cd-hello"><h1>{greeting()}, {USER_NAME}</h1>'
                         '<p>Wobei kann ich dir helfen? Jede Nachricht wird von PromptGuard geprüft, '
                         'bevor sie das Unternehmen verlässt.</p></div>'),
        )
        with gr.Row(elem_classes=["cd-examples", "cd-narrow"]) as examples_row:
            example_btns = [gr.Button(example, size="sm", variant="secondary", scale=0) for example in EXAMPLES]

        draft = gr.Textbox(show_label=False, lines=3, max_lines=8, elem_id="cd-draft", elem_classes=["cd-narrow"],
                           placeholder="Nachricht an den Assistant ... (nur fiktive Daten)")
        status = gr.HTML("", elem_id="cd-status-box", elem_classes=["cd-narrow"], visible=False)
        with gr.Row(elem_classes=["cd-narrow"]):
            gr.HTML('<div class="cd-hint">Geprüft wird beim Tippen und vor jedem Senden.</div>')
            send_btn = gr.Button("Senden", variant="primary", interactive=False, scale=0, min_width=130)
            edit_btn = gr.Button("Bearbeiten", visible=False, scale=0, min_width=130)
            anyway_btn = gr.Button("Trotzdem senden", variant="primary", visible=False, scale=0, min_width=190)
            locked_btn = gr.Button("✕ Senden gesperrt", interactive=False, visible=False, scale=0, min_width=200)

        view_outputs = [status, draft, send_btn, edit_btn, anyway_btn, locked_btn, stats]
        send_inputs = [draft, checked_text, result, chatbot, show_details]
        send_outputs = [draft, chatbot, checked_text, result, examples_row, *view_outputs]
        private = {"api_visibility": "private"}

        draft.input(on_type, [draft, show_details], [checked_text, result, *view_outputs],
                    trigger_mode="always_last", show_progress="hidden", **private)
        draft.submit(on_send, send_inputs, send_outputs, **private)
        send_btn.click(on_send, send_inputs, send_outputs, **private)
        anyway_btn.click(on_send_anyway, send_inputs, send_outputs, **private)
        edit_btn.click(on_edit, [show_details], [checked_text, result, *view_outputs], **private)
        new_chat_btn.click(on_new_chat, [show_details],
                           [chatbot, draft, checked_text, result, examples_row, *view_outputs],
                           **private)
        show_details.change(on_details, [checked_text, result, show_details], view_outputs, **private)
        for button, example in zip(example_btns, EXAMPLES):
            button.click(lambda d, e=example: (e, *on_type(e, d)), [show_details],
                         [draft, checked_text, result, *view_outputs], **private)
    return demo


if __name__ == "__main__":
    if not API_URL:
        load_predictor()                     # load the model before the page opens, not on the first message
    build().launch(css=CSS, theme=THEME, show_error=False)   # the Space sets host and port itself
