# AI Live Monitor Assistant

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![faster-whisper](https://img.shields.io/badge/ASR-faster--whisper%20int8-10B981)](https://github.com/SYSTRAN/faster-whisper)
[![macOS CoreAudio](https://img.shields.io/badge/Audio-macOS%20CoreAudio-000000?logo=apple&logoColor=white)](#)
[![Docker](https://img.shields.io/badge/Benchmark-Docker%20Reproducible-2496ED?logo=docker&logoColor=white)](benchmark/Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

> **100% offline, low-latency multi-channel Polish Speech-to-Text and deterministic intent extraction console for live concert monitor engineers (FOH) and broadcast intercom operators.**

*[Polska wersja opisu poniżej / Polish summary below](#-wersja-polska-pl)*

---

## Overview

During live concerts and multi-camera broadcasts, Front-of-House (FOH) and monitor engineers handle noisy talkback and intercom lines where missed mix requests (*"more vocals in my IEM"*, *"cut the highs on guitar"*) or delayed feedback warnings (*"feedback on stage, mute now!"*) immediately hurt live production quality. Cloud ASR APIs are unreliable on stage due to venue Wi-Fi dropouts, privacy constraints, and round-trip latency jitter.

**AI Live Monitor Assistant** solves this completely offline on local edge hardware (tested on Apple M4 Pro):

- **Multi-Channel Hardware Capture (`sounddevice` / CoreAudio):** Captures multiple physical mixer inputs simultaneously (e.g., Midas MR18 USB multi-track) with per-channel RMS VU meters, configurable Voice Activity Detection (VAD) gate with pre-roll, and hardware-channel deduplication (shared physical inputs are transcribed only once).
- **Local Polish ASR (`faster-whisper` CPU `int8`):** Runs quantized Whisper models (`base`, `small`, `medium`, `large-v3-turbo`) locally with `beam_size=1`, custom stage-acoustics `initial_prompt`, and silence hallucination filtering.
- **Zero-Latency Deterministic `IntentAnalyzer`:** Extracts target instrument/element, actionable intent (`volume_up`, `volume_down`, `eq_high_cut`, `eq_low_cut`, `reverb_add`, `mute_or_cut`, `foh_check`, `info`), and urgency (`urgent` stage-flash alerts for feedback, clipping, or dropped stream frames).
- **Stage-Ready OLED UI & Real-Time `/tablet` View:** Pure-black (`#000000`) high-contrast live monitor interface with native macOS standalone desktop packaging (`AI Live Monitor.app`), scene management, and WebSocket-synchronized `/tablet` companion view over local Wi-Fi.
- **Isolated Concert vs. Test Modes:** Separate production concert server (`desktop_app.py` / `run.py` on port `8000`) and standalone broadcast-intercom simulator (`run_test.py` on port `8001`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Live["Live Stage Host (macOS / Apple Silicon)"]
        M["Physical Mixer / Mics<br/>(CoreAudio / Midas MR18)"] --> C["Multi-Ch Capture<br/>(sounddevice + VAD Gate)"]
        C --> W["faster-whisper (int8)<br/>CPU 8 thr · beam=1 · PL"]
        W --> I["IntentAnalyzer<br/>Deterministic Regex (~0 ms)"]
        I --> F["FastAPI + WebSockets<br/>(Concert :8000 / Test :8001)"]
        F --> UI["macOS Desktop App<br/>& Live /tablet View"]
    end

```

---

---

## Quick Start

### 1. Setup Environment
```bash
git clone https://github.com/<YOUR-USERNAME>/ai-live-monitor-assistant.git
cd ai-live-monitor-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Concert Mode (Web Server or Native macOS App)
```bash
# Option A: Web server (Desktop FOH at http://localhost:8000, Tablet at http://<LAN-IP>:8000/tablet)
python run.py

# Option B: Native macOS desktop window + LAN /tablet server (clean teardown on window close)
python desktop_app.py

# Option C: Build standalone macOS bundle (`AI Live Monitor.app`)
python build_mac_app.py
```

### 3. Run Isolated Test / Intercom Simulation Mode (Port 8001)
```bash
python run_test.py
```
Starts an isolated test instance (`config_test.yaml`) on `http://localhost:8001` with a built-in Polish broadcast intercom simulator.

### 4. Run Unit Tests & Reproducible Offline Benchmark
```bash
# Unit tests (9/9 intent & engine lifecycle checks)
PYTHONPATH=. python tests/test_engine.py


---

## Repository Structure

```text
ai-live-monitor-assistant/
├── src/
│   ├── audio_engine.py        # Channel state, scenes, and WebSocket event dispatch
│   ├── intent_analyzer.py     # Zero-latency deterministic Polish stage intent & urgency NLP
│   ├── multichannel_stt.py    # Multi-channel CoreAudio capture, VAD gate, faster-whisper worker
│   ├── intercom_sim.py        # Test-mode Polish broadcast intercom conversation simulator
│   ├── models.py              # Pydantic schemas for channels, scenes, and intents
│   └── server.py              # FastAPI REST API + WebSocket server (FOH & /tablet)
├── static/                    # Pure-black OLED FOH console (/) & mobile companion UI (/tablet)
├── tests/                     # Unit tests for intent parsing and audio engine routing
├── desktop_app.py             # Native macOS WKWebView desktop wrapper (Concert Mode)
├── build_mac_app.py           # macOS .app bundle builder (arm64 launcher + ICNS icon + codesign)
├── run.py / run_test.py       # Concert (:8000) and Test (:8001) entrypoints
└── config.yaml / config_test.yaml
```

---

## Wersja Polska (PL)

**AI Live Monitor Assistant** to działający w 100% lokalnie (offline) asystent komunikacji scenicznej i interkomu realizatorskiego dla realizatorów dźwięku (FOH / monitory) oraz produkcji live.

- **Wielokanałowy nasłuch na żywo (CoreAudio / `sounddevice`):** równoległe przechwytywanie wielu fizycznych wejść miksera (np. Midas MR18) z miernikami VU, bramką VAD i deduplikacją wejść sprzętowych.
- **Lokalne polskie STT (`faster-whisper` CPU `int8`) + `IntentAnalyzer`:** natychmiastowa transkrypcja mowy bez internetu oraz wykrywanie intencji (`+dB`, `-dB`, EQ, reverb, wyciszenie, alerty `PILNE` jak sprzężenia/przester/gubienie klatek).
- **Minimalistyczny interfejs OLED (`#000000`) + widok `/tablet`:** natywna aplikacja na macOS (`desktop_app.py` / `build_mac_app.py`) z synchronizacją WebSocket dla tabletu w sieci lokalnej oraz osobny tryb testowy z symulatorem interkomu (`run_test.py`, port `8001`).

---

## License

Released under the [MIT License](LICENSE).
