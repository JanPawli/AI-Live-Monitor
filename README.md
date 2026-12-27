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

    subgraph Bench["Reproducible Offline Benchmark (benchmark/ + Docker)"]
        WAV["36-Clip Polish WAV Corpus<br/>(16 kHz mono · 12 Req / 10 Urg / 14 Neg)"] --> EV["evaluate.py<br/>(4 Whisper Tiers + Frozen IntentAnalyzer)"]
        EV --> OUT["WER · CER · Macro-F1 · FAR<br/>P50/P95 Latency · Pareto Chart"]
    end
```

---

## Empirical Benchmark Results (Apple M4 Pro)

To quantify the real-time latency–accuracy trade-off without cloud dependencies, the isolated harness in [`benchmark/`](benchmark/) replays a controlled **36-clip Polish audio corpus** (`16 kHz` mono WAV, mean duration `4.96 s`: 12 monitor mix requests, 10 urgent acoustic/stream alerts, 14 negative-control stage/camera banter clips) across four `faster-whisper` CPU `int8` tiers (`8` threads, `beam_size=1`, `vad_filter=True`).

![Latency–Accuracy Pareto Frontier](benchmark/results/pareto_latency_vs_accuracy.png)

| Model (`int8`) | WER (%) | CER (%) | Intent Macro-F1 | Urgent Recall (%) | False Alarm Rate (%) | P50 Latency (ms) | P95 Latency (ms) | Mean RTF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 20.41 | 5.04 | 0.9003 | 100.0 | 7.1 | 244.1 | 263.2 | 0.050 |
| **`small` (Pareto Sweet Spot)** | **10.08** | **3.16** | **0.9290** | **100.0** | **7.1** | **710.8** | **741.7** | **0.144** |
| `medium` | 3.62 | 1.80 | 0.9290 | 100.0 | 7.1 | 1966.6 | 2032.3 | 0.399 |
| `large-v3-turbo` | 3.36 | 1.76 | 0.9290 | 100.0 | 7.1 | 2517.0 | 2546.5 | 0.510 |

*0% WER Oracle ceiling of `src/intent_analyzer.py` on ground-truth transcripts: Macro-F1 = `0.9290`, Urgent Recall = `100.0%`, False Alarm Rate = `7.1%` (1/14).*

### Key Engineering Takeaways
1. **Sub-second sweet spot (`small`):** `small` hits the exact 0% WER Oracle intent ceiling (`Macro-F1 = 0.9290`, `100% Urgent Recall`) at **741.7 ms P95** (`<1000 ms` live budget) — **3.4× faster** than `large-v3-turbo` (`2546.5 ms`).
2. **Transcript readability vs. intent utility:** `medium` and `large-v3-turbo` cut WER down to `3.62%` / `3.36%` for cleaner full-text reading on `/tablet`, at the cost of >2 s P95 latency and zero additional intent-classification gain.
3. **Actionable error analysis ([`benchmark/results/error_analysis.md`](benchmark/results/error_analysis.md)):** Separating ASR errors from rule-engine limits exposed two concrete rule improvements independent of Whisper — regex precedence (`zdejmij` matching `volume_down` before `eq_low_cut`'s `zdejmij dół`) and camera-intercom lexical ambiguity (`"daj mi szeroki kadr"` causing the sole 1/14 false alarm).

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

# Native offline benchmark (replays the 36 Polish WAV clips in benchmark/corpus/wav/)
pip install -r benchmark/requirements-benchmark.txt
python benchmark/evaluate.py

# Or fully containerized via Docker
docker build -f benchmark/Dockerfile -t ai-live-monitor-benchmark .
docker run --rm -v "$(pwd)/benchmark/results:/app/benchmark/results" ai-live-monitor-benchmark
```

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
├── benchmark/                 # Isolated 36-clip Polish WAV corpus, evaluate.py, Docker & Pareto chart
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
- **Powtarzalny benchmark offline (`benchmark/`):** w pełni odizolowany zestaw testowy na 36 polskich klipach WAV (16 kHz mono) potwierdzający, że model `small` osiąga **741.7 ms P95** (<1 s), **100% Urgent Recall** oraz pełny sufit `Intent Macro-F1 = 0.9290` (3.4× szybciej niż `large-v3-turbo`).

---

## License

Released under the [MIT License](LICENSE).
