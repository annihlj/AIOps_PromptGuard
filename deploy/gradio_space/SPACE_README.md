---
title: PromptGuard Chat Demo
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Checks prompts for sensitive data before they are sent
---

# PromptGuard chat demo

A company AI chat where every message is checked by PromptGuard **before** it is sent:
allow (send), warn (personal data, the user decides) or block (sensitive data, sending is locked).

- The decision comes from the registered PromptGuard model (`models:/promptguard@champion`,
  XLM-RoBERTa-base + LoRA), loaded once at startup.
- The chat answers are simulated, there is no external AI service. Company and user are fictional.
- **Only enter fictional data.** Prompts are not stored or logged.

Source code: https://github.com/annihlj/AIOps_PromptGuard

## Authors

Group project in the course AI Operations, Master Business Informatics, University of Heilbronn (HHN) (winter term 2026/27):

- Ann-Kathrin Holaj
- Eren Ekici
- Ilja Eckel
- Olga Tasmali
