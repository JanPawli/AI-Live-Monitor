#!/usr/bin/env python3
"""
Isolated Offline WAV-Replay Benchmark Harness for AI Live Monitor Assistant.
Evaluates faster-whisper (CPU int8) across [base, small, medium, large-v3-turbo]
paired with the frozen read-only src.intent_analyzer.IntentAnalyzer.

Outputs written strictly to benchmark/results/:
  - results_summary.csv
  - results_summary.md
  - per_clip_predictions.csv
  - error_analysis.md
  - pareto_latency_vs_accuracy.png (300 DPI publication/poster chart)
"""

from __future__ import annotations

import csv
import os
import platform
import re
import sys
import time
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Import frozen application modules read-only
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.intent_analyzer import IntentAnalyzer  # noqa: E402
from src.multichannel_stt import ACOUSTIC_PROMPT_PL, is_hallucination  # noqa: E402

BENCHMARK_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BENCHMARK_DIR / "corpus"
WAV_DIR = CORPUS_DIR / "wav"
GROUND_TRUTH_CSV = CORPUS_DIR / "ground_truth.csv"
RESULTS_DIR = BENCHMARK_DIR / "results"

MODELS = ["base", "small", "medium", "large-v3-turbo"]


def normalize_polish_text(text: str) -> str:
    """Normalize Polish text for fair WER/CER comparison (lowercase, strip punctuation)."""
    text = unicodedata.normalize("NFC", text or "").lower()
    # Keep Polish diacritics, ASCII letters, digits, and spaces
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein_distance(seq_a: List[str], seq_b: List[str]) -> int:
    """Standard dynamic-programming edit distance."""
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def compute_wer_cer(refs: List[str], hyps: List[str]) -> Tuple[float, float]:
    """Compute corpus-level WER (%) and CER (%) using jiwer when available, else exact Levenshtein."""
    norm_refs = [normalize_polish_text(r) for r in refs]
    norm_hyps = [normalize_polish_text(h) for h in hyps]

    try:
        import jiwer

        wer_val = jiwer.wer(norm_refs, norm_hyps) * 100.0
        cer_val = jiwer.cer(norm_refs, norm_hyps) * 100.0
        return wer_val, cer_val
    except Exception:
        total_word_edits = 0
        total_ref_words = 0
        total_char_edits = 0
        total_ref_chars = 0
        for r, h in zip(norm_refs, norm_hyps):
            rw, hw = r.split(), h.split()
            total_word_edits += levenshtein_distance(rw, hw)
            total_ref_words += len(rw)
            rc, hc = list(r), list(h)
            total_char_edits += levenshtein_distance(rc, hc)
            total_ref_chars += len(rc)
        wer_val = (total_word_edits / max(1, total_ref_words)) * 100.0
        cer_val = (total_char_edits / max(1, total_ref_chars)) * 100.0
        return wer_val, cer_val


def clip_wer_pct(ref: str, hyp: str) -> float:
    rw = normalize_polish_text(ref).split()
    hw = normalize_polish_text(hyp).split()
    return (levenshtein_distance(rw, hw) / max(1, len(rw))) * 100.0


def compute_macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    """Macro-averaged F1 over all ground-truth intent classes."""
    classes = sorted(set(y_true))
    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def load_wav_float32_16k(wav_path: Path) -> Tuple[np.ndarray, float]:
    """Read 16 kHz mono 16-bit PCM WAV into float32 numpy array in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if ch != 1 or sw != 2 or sr != 16000:
        raise ValueError(f"Expected 16kHz mono 16-bit PCM WAV for {wav_path}, got ({ch}, {sw}, {sr})")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    duration_sec = len(audio) / 16000.0
    return audio, duration_sec


def load_ground_truth() -> List[Dict[str, str]]:
    if not GROUND_TRUTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing {GROUND_TRUTH_CSV}. Run benchmark/generate_corpus.py first."
        )
    with open(GROUND_TRUTH_CSV, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_oracle_baseline(
    gt_rows: List[Dict[str, str]], analyzer: IntentAnalyzer
) -> Tuple[Dict[str, float], List[Dict[str, str]]]:
    """Evaluate frozen IntentAnalyzer directly on ground-truth reference_text (0% WER ceiling)."""
    y_true: List[str] = []
    y_pred: List[str] = []
    urg_tp = 0
    urg_total = 0
    neg_fp = 0
    neg_total = 0
    oracle_mismatches: List[Dict[str, str]] = []

    for row in gt_rows:
        res = analyzer.analyze("OracleSpeaker", row["reference_text"])
        exp_intent = row["expected_intent"]
        exp_urgent = row["is_urgent"].lower() == "true"
        pred_intent = res.action_type
        pred_urgent = res.priority == "urgent"

        y_true.append(exp_intent)
        y_pred.append(pred_intent)
        if exp_urgent:
            urg_total += 1
            if pred_urgent:
                urg_tp += 1
        if row["category"] == "negative_control":
            neg_total += 1
            if pred_intent != "info" or pred_urgent:
                neg_fp += 1

        if pred_intent != exp_intent or pred_urgent != exp_urgent:
            oracle_mismatches.append(
                {
                    "clip_id": row["clip_id"],
                    "category": row["category"],
                    "expected_intent": exp_intent,
                    "pred_intent": pred_intent,
                    "expected_urgent": str(exp_urgent),
                    "pred_urgent": str(pred_urgent),
                    "reference_text": row["reference_text"],
                    "summary": res.summary,
                }
            )

    metrics = {
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "urgent_recall_pct": (urg_tp / max(1, urg_total)) * 100.0,
        "false_alarm_rate_pct": (neg_fp / max(1, neg_total)) * 100.0,
    }
    return metrics, oracle_mismatches


def plot_pareto_chart(
    summary_rows: List[Dict[str, object]],
    oracle_metrics: Dict[str, float],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 1.0,
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
        }
    )

    models = [str(r["model"]) for r in summary_rows]
    p95 = [float(r["p95_latency_ms"]) for r in summary_rows]
    p50 = [float(r["p50_latency_ms"]) for r in summary_rows]
    wer = [float(r["wer_pct"]) for r in summary_rows]
    f1 = [float(r["intent_macro_f1"]) for r in summary_rows]
    urg = [float(r["urgent_recall_pct"]) for r in summary_rows]

    colors = ["#0284c7", "#0d9488", "#d97706", "#7c3aed"]
    markers = ["o", "s", "D", "^"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    # --- Panel A: P95 Latency vs. WER (%) (Lower-Left is Optimal) ---
    ax1.set_facecolor("#f8fafc")
    ax1.axvspan(0, 1000, color="#dcfce7", alpha=0.45, label="Live Stage Target (<1000 ms P95)")
    ax1.axvline(1000, color="#16a34a", linestyle=":", linewidth=1.5)

    # Sort by P95 for clean Pareto trajectory line
    order = np.argsort(p95)
    ax1.plot(
        [p95[i] for i in order],
        [wer[i] for i in order],
        color="#475569",
        linestyle="-",
        linewidth=1.8,
        alpha=0.75,
        zorder=2,
        label="Latency–WER Trade-off Trajectory",
    )

    panel_a_offsets = {
        "base": ((16, 4), "left"),
        "small": ((16, 12), "left"),
        "medium": ((-18, 34), "right"),
        "large-v3-turbo": ((0, 26), "center"),
    }
    for i, m in enumerate(models):
        ax1.scatter(
            p95[i],
            wer[i],
            s=140,
            color=colors[i],
            marker=markers[i],
            edgecolors="#0f172a",
            linewidths=1.2,
            zorder=4,
        )
        (offset_x, offset_y), ha = panel_a_offsets.get(m, ((12, 12), "left"))
        ax1.annotate(
            f"{m}\n(WER {wer[i]:.1f}%, P95 {p95[i]:.0f} ms)",
            xy=(p95[i], wer[i]),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=ha,
            fontsize=9.0,
            fontweight="bold",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color=colors[i], lw=1.0, shrinkA=0, shrinkB=6),
            bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec=colors[i], alpha=0.95),
        )

    ax1.set_title("A. Real-Time Pareto Frontier: P95 Latency vs. WER")
    ax1.set_xlabel("End-to-End P95 Latency per Clip (ms)  [Lower is Faster]")
    ax1.set_ylabel("Word Error Rate — WER (%)  [Lower is Better]")
    ax1.set_xlim(left=0, right=max(p95) * 1.25)
    ax1.set_ylim(bottom=0, top=max(max(wer) * 1.28, 12.0))
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.95)

    # --- Panel B: P95 Latency vs. Intent Macro-F1 (Upper-Left is Optimal) ---
    ax2.set_facecolor("#f8fafc")
    ax2.axvspan(0, 1000, color="#dcfce7", alpha=0.45, label="Live Stage Target (<1000 ms P95)")
    ax2.axvline(1000, color="#16a34a", linestyle=":", linewidth=1.5)
    ax2.axhline(
        oracle_metrics["macro_f1"],
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"0% WER Oracle Ceiling (F1 = {oracle_metrics['macro_f1']:.3f})",
    )

    ax2.plot(
        [p95[i] for i in order],
        [f1[i] for i in order],
        color="#475569",
        linestyle="-",
        linewidth=1.8,
        alpha=0.75,
        zorder=2,
        label="Latency–Macro-F1 Trajectory",
    )

    panel_b_offsets = {
        "base": ((14, -34), "left"),
        "small": ((12, 22), "left"),
        "medium": ((-6, -40), "center"),
        "large-v3-turbo": ((-10, 26), "center"),
    }
    for i, m in enumerate(models):
        ax2.scatter(
            p95[i],
            f1[i],
            s=140,
            color=colors[i],
            marker=markers[i],
            edgecolors="#0f172a",
            linewidths=1.2,
            zorder=4,
        )
        (offset_x, offset_y), ha = panel_b_offsets.get(m, ((12, 12), "left"))
        ax2.annotate(
            f"{m}\n(F1 {f1[i]:.3f}, Urg {urg[i]:.0f}%)",
            xy=(p95[i], f1[i]),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=ha,
            fontsize=9.0,
            fontweight="bold",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color=colors[i], lw=1.0, shrinkA=0, shrinkB=6),
            bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec=colors[i], alpha=0.95),
        )

    ax2.set_title("B. Downstream Utility: P95 Latency vs. Intent Macro-F1")
    ax2.set_xlabel("End-to-End P95 Latency per Clip (ms)  [Lower is Faster]")
    ax2.set_ylabel("Intent Macro-F1  [Higher is Better]")
    ax2.set_xlim(left=0, right=max(p95) * 1.25)
    ax2.set_ylim(bottom=max(0.0, min(f1) - 0.14), top=1.02)
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=9, framealpha=0.95)

    fig.suptitle(
        "AI Live Monitor Assistant — Offline Polish ASR & Intent Benchmark (36 Clips, CPU int8, beam=1)",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_benchmark() -> None:
    from faster_whisper import WhisperModel

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    gt_rows = load_ground_truth()
    analyzer = IntentAnalyzer()
    cpu_threads = max(4, min(8, os.cpu_count() or 4))

    # Pre-load all 36 WAV files into memory so disk I/O does not confound latency
    audio_cache: Dict[str, Tuple[np.ndarray, float]] = {}
    for row in gt_rows:
        wav_path = WAV_DIR / row["filename"]
        audio_cache[row["clip_id"]] = load_wav_float32_16k(wav_path)

    total_audio_sec = sum(dur for _, dur in audio_cache.values())
    oracle_metrics, oracle_mismatches = evaluate_oracle_baseline(gt_rows, analyzer)

    print(
        f"Loaded {len(gt_rows)} WAV clips (total {total_audio_sec:.1f}s, mean {total_audio_sec/len(gt_rows):.2f}s/clip)."
    )
    print(
        f"Oracle IntentAnalyzer ceiling (0% WER): Macro-F1={oracle_metrics['macro_f1']:.3f}, "
        f"Urgent Recall={oracle_metrics['urgent_recall_pct']:.1f}%, "
        f"False Alarm Rate={oracle_metrics['false_alarm_rate_pct']:.1f}%"
    )

    summary_rows: List[Dict[str, object]] = []
    all_predictions: List[Dict[str, object]] = []

    for model_name in MODELS:
        print(f"\n=== Evaluating faster-whisper '{model_name}' (CPU int8, threads={cpu_threads}) ===")
        t_load = time.perf_counter()
        try:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                local_files_only=True,
            )
        except Exception:
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
            )
        load_sec = time.perf_counter() - t_load
        print(f"Loaded '{model_name}' in {load_sec:.2f}s. Warming up...")

        # 1-second silent warmup so JIT/threadpool initialization doesn't skew clip 1 latency
        warmup_audio = np.zeros(16000, dtype=np.float32)
        warmup_segs, _ = model.transcribe(
            warmup_audio,
            language="pl",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        _ = list(warmup_segs)

        refs: List[str] = []
        hyps: List[str] = []
        y_true: List[str] = []
        y_pred: List[str] = []
        latencies_ms: List[float] = []
        rtfs: List[float] = []
        urg_tp = 0
        urg_total = 0
        neg_fp = 0
        neg_total = 0

        for row in gt_rows:
            clip_id = row["clip_id"]
            audio_16k, dur_sec = audio_cache[clip_id]
            ref_text = row["reference_text"]
            exp_intent = row["expected_intent"]
            exp_urgent = row["is_urgent"].lower() == "true"

            t0 = time.perf_counter()
            segments, _info = model.transcribe(
                audio_16k,
                language="pl",
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                initial_prompt=ACOUSTIC_PROMPT_PL,
                condition_on_previous_text=False,
            )
            raw_hyp = " ".join(seg.text.strip() for seg in segments).strip()
            hyp_text = "" if is_hallucination(raw_hyp) else raw_hyp
            intent_res = analyzer.analyze("BenchmarkSpeaker", hyp_text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred_intent = intent_res.action_type
            pred_urgent = intent_res.priority == "urgent"
            rtf = (elapsed_ms / 1000.0) / max(0.01, dur_sec)

            refs.append(ref_text)
            hyps.append(hyp_text)
            y_true.append(exp_intent)
            y_pred.append(pred_intent)
            latencies_ms.append(elapsed_ms)
            rtfs.append(rtf)

            if exp_urgent:
                urg_total += 1
                if pred_urgent:
                    urg_tp += 1
            if row["category"] == "negative_control":
                neg_total += 1
                if pred_intent != "info" or pred_urgent:
                    neg_fp += 1

            c_wer = clip_wer_pct(ref_text, hyp_text)
            all_predictions.append(
                {
                    "model": model_name,
                    "clip_id": clip_id,
                    "category": row["category"],
                    "duration_sec": round(dur_sec, 2),
                    "latency_ms": round(elapsed_ms, 1),
                    "rtf": round(rtf, 3),
                    "clip_wer_pct": round(c_wer, 1),
                    "expected_intent": exp_intent,
                    "pred_intent": pred_intent,
                    "intent_match": pred_intent == exp_intent,
                    "expected_urgent": exp_urgent,
                    "pred_urgent": pred_urgent,
                    "urgent_match": pred_urgent == exp_urgent,
                    "reference_text": ref_text,
                    "hypothesis_text": hyp_text,
                }
            )

        wer_pct, cer_pct = compute_wer_cer(refs, hyps)
        macro_f1 = compute_macro_f1(y_true, y_pred)
        urg_recall_pct = (urg_tp / max(1, urg_total)) * 100.0
        far_pct = (neg_fp / max(1, neg_total)) * 100.0
        p50_ms = float(np.percentile(latencies_ms, 50))
        p95_ms = float(np.percentile(latencies_ms, 95))
        mean_rtf = float(np.mean(rtfs))

        summary_row = {
            "model": model_name,
            "wer_pct": round(wer_pct, 2),
            "cer_pct": round(cer_pct, 2),
            "intent_macro_f1": round(macro_f1, 4),
            "urgent_recall_pct": round(urg_recall_pct, 1),
            "false_alarm_rate_pct": round(far_pct, 1),
            "p50_latency_ms": round(p50_ms, 1),
            "p95_latency_ms": round(p95_ms, 1),
            "mean_rtf": round(mean_rtf, 3),
            "load_time_sec": round(load_sec, 2),
        }
        summary_rows.append(summary_row)
        print(
            f"  -> WER={wer_pct:.2f}% | CER={cer_pct:.2f}% | Macro-F1={macro_f1:.4f} | "
            f"Urgent Recall={urg_recall_pct:.1f}% | FAR={far_pct:.1f}% | "
            f"P50={p50_ms:.1f}ms | P95={p95_ms:.1f}ms | RTF={mean_rtf:.3f}"
        )

        # Free memory before next model
        del model

    # 1. Write results_summary.csv
    summary_csv_path = RESULTS_DIR / "results_summary.csv"
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. Write per_clip_predictions.csv
    preds_csv_path = RESULTS_DIR / "per_clip_predictions.csv"
    with open(preds_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_predictions[0].keys()))
        writer.writeheader()
        writer.writerows(all_predictions)

    # 3. Write results_summary.md
    summary_md_path = RESULTS_DIR / "results_summary.md"
    host_info = f"{platform.system()} {platform.release()} ({platform.machine()}), CPU threads={cpu_threads}"
    md_lines = [
        "# Offline Benchmark Results Summary — `AI Live Monitor Assistant`",
        "",
        f"- **Host Environment:** {host_info}",
        f"- **Inference Configuration:** `faster-whisper` CPU `int8`, `language=\"pl\"`, `beam_size=1`, `vad_filter=True` (`min_silence_duration_ms=300`), production `ACOUSTIC_PROMPT_PL`",
        f"- **Corpus:** 36 Polish WAV clips (`16 kHz` mono, total `{total_audio_sec:.1f}s`, mean `{total_audio_sec/len(gt_rows):.2f}s/clip`): 12 mix requests, 10 urgent alerts, 14 negative controls",
        f"- **Oracle Ceiling (Frozen `IntentAnalyzer` at 0% WER):** Intent Macro-F1 = `{oracle_metrics['macro_f1']:.4f}`, Urgent Recall = `{oracle_metrics['urgent_recall_pct']:.1f}%`, False Alarm Rate = `{oracle_metrics['false_alarm_rate_pct']:.1f}%`",
        "",
        "| Model (`int8`) | WER (%) | CER (%) | Intent Macro-F1 | Urgent Recall (%) | False Alarm Rate (%) | P50 Latency (ms) | P95 Latency (ms) | Mean RTF |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| `{r['model']}` | {r['wer_pct']:.2f} | {r['cer_pct']:.2f} | "
            f"{r['intent_macro_f1']:.4f} | {r['urgent_recall_pct']:.1f} | "
            f"{r['false_alarm_rate_pct']:.1f} | {r['p50_latency_ms']:.1f} | "
            f"{r['p95_latency_ms']:.1f} | {r['mean_rtf']:.3f} |"
        )
    md_lines.append("")
    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 4. Write error_analysis.md
    error_md_path = RESULTS_DIR / "error_analysis.md"
    err_lines = [
        "# Structured Error Analysis — Offline Polish ASR & Deterministic Intent Extraction",
        "",
        "## 1. Separation of Error Sources (Oracle 0% WER Baseline vs. End-to-End ASR)",
        "",
        f"Running the frozen `src/intent_analyzer.py` directly on the ground-truth transcripts (0% WER ceiling) yields **Intent Macro-F1 = `{oracle_metrics['macro_f1']:.4f}`**, **Urgent Recall = `{oracle_metrics['urgent_recall_pct']:.1f}%`**, and **False Alarm Rate = `{oracle_metrics['false_alarm_rate_pct']:.1f}%`**.",
        "",
        "### Structural / Rule-Based Failures Inherent to Frozen `IntentAnalyzer` (Independent of ASR):",
        "",
    ]
    if oracle_mismatches:
        err_lines.append("| Clip ID | Category | Expected Intent | Predicted Intent | Exp/Pred Urgent | Reference Text |")
        err_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for m in oracle_mismatches:
            err_lines.append(
                f"| `{m['clip_id']}` | `{m['category']}` | `{m['expected_intent']}` | "
                f"`{m['pred_intent']}` | `{m['expected_urgent']}` / `{m['pred_urgent']}` | {m['reference_text']} |"
            )
    else:
        err_lines.append("- None (0 structural mismatches on ground-truth text).")

    err_lines.extend(
        [
            "",
            "## 2. Per-Model ASR & Downstream Intent Failure Breakdown",
            "",
        ]
    )

    for model_name in MODELS:
        m_preds = [p for p in all_predictions if p["model"] == model_name]
        intent_errs = [p for p in m_preds if not p["intent_match"]]
        urgent_misses = [p for p in m_preds if p["expected_urgent"] and not p["urgent_match"]]
        false_alarms = [
            p for p in m_preds if p["category"] == "negative_control" and (p["pred_intent"] != "info" or p["pred_urgent"])
        ]
        worst_wer = sorted(m_preds, key=lambda x: float(x["clip_wer_pct"]), reverse=True)[:5]

        err_lines.extend(
            [
                f"### Model: `{model_name}`",
                f"- **Intent mismatches:** {len(intent_errs)} / 36 | **Missed urgent alerts:** {len(urgent_misses)} / 10 | **Negative-control false alarms:** {len(false_alarms)} / 14",
                "",
                "**Top 5 Highest-WER Clips:**",
                "",
                "| Clip ID | WER (%) | Exp -> Pred Intent | Reference | Whisper Hypothesis |",
                "| :--- | ---: | :--- | :--- | :--- |",
            ]
        )
        for p in worst_wer:
            err_lines.append(
                f"| `{p['clip_id']}` | {p['clip_wer_pct']:.1f} | "
                f"`{p['expected_intent']}` -> `{p['pred_intent']}` | "
                f"{p['reference_text']} | {p['hypothesis_text'] or '(empty/filtered)'} |"
            )
        err_lines.append("")

        if intent_errs or urgent_misses:
            err_lines.append("**All Downstream Intent / Urgency Failures:**")
            err_lines.append("")
            err_lines.append("| Clip ID | Category | Exp -> Pred Intent | Exp -> Pred Urgent | Hypothesis |")
            err_lines.append("| :--- | :--- | :--- | :--- | :--- |")
            seen = set()
            for p in intent_errs + urgent_misses:
                if p["clip_id"] in seen:
                    continue
                seen.add(p["clip_id"])
                err_lines.append(
                    f"| `{p['clip_id']}` | `{p['category']}` | "
                    f"`{p['expected_intent']}` -> `{p['pred_intent']}` | "
                    f"`{p['expected_urgent']}` -> `{p['pred_urgent']}` | "
                    f"{p['hypothesis_text'] or '(empty/filtered)'} |"
                )
            err_lines.append("")

    # Confusion hotspots across all models
    err_counter = Counter(
        (str(p["clip_id"]), str(p["expected_intent"]), str(p["pred_intent"]))
        for p in all_predictions
        if not p["intent_match"]
    )
    err_lines.extend(
        [
            "## 3. Recurring Failure Hotspots Across All 4 Model Tiers",
            "",
        ]
    )
    if err_counter:
        for (cid, exp_i, pred_i), cnt in err_counter.most_common(8):
            err_lines.append(f"- **`{cid}`** (`{exp_i}` -> `{pred_i}`): occurred in **{cnt}/4** models.")
    else:
        err_lines.append("- No recurring intent failures observed.")
    err_lines.append("")

    error_md_path.write_text("\n".join(err_lines), encoding="utf-8")

    # 5. Generate 300 DPI Pareto chart
    chart_path = RESULTS_DIR / "pareto_latency_vs_accuracy.png"
    plot_pareto_chart(summary_rows, oracle_metrics, chart_path)

    print("\n=== Benchmark Artifacts Saved ===")
    print(f"- {summary_csv_path}")
    print(f"- {summary_md_path}")
    print(f"- {preds_csv_path}")
    print(f"- {error_md_path}")
    print(f"- {chart_path}")


def replot_from_csv() -> None:
    gt_rows = load_ground_truth()
    analyzer = IntentAnalyzer()
    oracle_metrics, _ = evaluate_oracle_baseline(gt_rows, analyzer)
    summary_csv_path = RESULTS_DIR / "results_summary.csv"
    with open(summary_csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    chart_path = RESULTS_DIR / "pareto_latency_vs_accuracy.png"
    plot_pareto_chart(rows, oracle_metrics, chart_path)
    print(f"Replotted {chart_path}")


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        replot_from_csv()
    else:
        run_benchmark()
