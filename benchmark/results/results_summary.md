# Offline Benchmark Results Summary — `AI Live Monitor Assistant`

- **Host Environment:** Darwin 27.0.0 (arm64), CPU threads=8
- **Inference Configuration:** `faster-whisper` CPU `int8`, `language="pl"`, `beam_size=1`, `vad_filter=True` (`min_silence_duration_ms=300`), production `ACOUSTIC_PROMPT_PL`
- **Corpus:** 36 Polish WAV clips (`16 kHz` mono, total `178.4s`, mean `4.96s/clip`): 12 mix requests, 10 urgent alerts, 14 negative controls
- **Oracle Ceiling (Frozen `IntentAnalyzer` at 0% WER):** Intent Macro-F1 = `0.9290`, Urgent Recall = `100.0%`, False Alarm Rate = `7.1%`

| Model (`int8`) | WER (%) | CER (%) | Intent Macro-F1 | Urgent Recall (%) | False Alarm Rate (%) | P50 Latency (ms) | P95 Latency (ms) | Mean RTF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 20.41 | 5.04 | 0.9003 | 100.0 | 7.1 | 244.1 | 263.2 | 0.050 |
| `small` | 10.08 | 3.16 | 0.9290 | 100.0 | 7.1 | 710.8 | 741.7 | 0.144 |
| `medium` | 3.62 | 1.80 | 0.9290 | 100.0 | 7.1 | 1966.6 | 2032.3 | 0.399 |
| `large-v3-turbo` | 3.36 | 1.76 | 0.9290 | 100.0 | 7.1 | 2517.0 | 2546.5 | 0.510 |
