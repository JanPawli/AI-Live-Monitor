#!/usr/bin/env python3
"""
Generate a controlled 36-clip Polish live-stage / FOH / broadcast intercom WAV corpus.
- 12 monitor mix requests (mix_request)
- 10 urgent acoustic/production alerts (urgent_alert)
- 14 negative-control clips (negative_control) for False Alarm Rate evaluation

All clips are exported as 16 kHz, mono, 16-bit PCM WAV in benchmark/corpus/wav/
and annotated in benchmark/corpus/ground_truth.csv.
"""

from __future__ import annotations

import asyncio
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BENCHMARK_DIR / "corpus"
WAV_DIR = CORPUS_DIR / "wav"
GROUND_TRUTH_CSV = CORPUS_DIR / "ground_truth.csv"

VOICE_MALE = "pl-PL-MarekNeural"
VOICE_FEMALE = "pl-PL-ZofiaNeural"

# 36 realistic Polish live-stage & broadcast intercom utterances aligned with src/intent_analyzer.py
# Tuple: (clip_id, category, expected_intent, is_urgent, voice, reference_text)
CORPUS_SPECS: List[Tuple[str, str, str, bool, str, str]] = [
    # --- 12 Monitor Mix Requests (is_urgent=False) ---
    (
        "REQ_01",
        "mix_request",
        "volume_up",
        False,
        VOICE_MALE,
        "Poproszę więcej mojego wokalu w odsłuchu, bo ledwo siebie słyszę na scenie.",
    ),
    (
        "REQ_02",
        "mix_request",
        "volume_up",
        False,
        VOICE_FEMALE,
        "Możesz podnieść stopę i werbel w moim monitorze o kilka decybeli?",
    ),
    (
        "REQ_03",
        "mix_request",
        "volume_up",
        False,
        VOICE_MALE,
        "Daj mi głośniej klik i metronom w uszach przed następnym kawałkiem.",
    ),
    (
        "REQ_04",
        "mix_request",
        "volume_down",
        False,
        VOICE_FEMALE,
        "Gitara elektryczna jest trochę za głośno w moim uchu, przyciszyć ją proszę.",
    ),
    (
        "REQ_05",
        "mix_request",
        "volume_down",
        False,
        VOICE_MALE,
        "Ścisz lekko klawisze i chórki na moim odsłuchu, bo przykrywają bas.",
    ),
    (
        "REQ_06",
        "mix_request",
        "volume_down",
        False,
        VOICE_FEMALE,
        "Ujmij trochę perkusji z mojego monitora, teraz gra zdecydowanie za mocno.",
    ),
    (
        "REQ_07",
        "mix_request",
        "eq_high_cut",
        False,
        VOICE_MALE,
        "Wokal strasznie syczy i kłuje w uszach, podetnij górę na tym torze.",
    ),
    (
        "REQ_08",
        "mix_request",
        "eq_high_cut",
        False,
        VOICE_FEMALE,
        "Gitara akustyczna brzmi za ostro i za jasno w moim odsłuchu.",
    ),
    (
        "REQ_09",
        "mix_request",
        "eq_low_cut",
        False,
        VOICE_MALE,
        "Mój wokal mocno muli i buczy w uchu, przydałoby się wyczyścić pasmo.",
    ),
    (
        "REQ_10",
        "mix_request",
        "eq_low_cut",
        False,
        VOICE_FEMALE,
        "Zdejmij dół na wokalu głównym, bo strasznie buczy w odsłuchu.",
    ),
    (
        "REQ_11",
        "mix_request",
        "reverb_add",
        False,
        VOICE_MALE,
        "Daj delikatny pogłos i lekki reverb na mój wokal główny w uchu.",
    ),
    (
        "REQ_12",
        "mix_request",
        "mute_or_cut",
        False,
        VOICE_FEMALE,
        "Wyłącz całkowicie klawisze w moim odsłuchu, nie chcę ich teraz słyszeć.",
    ),
    # --- 10 Urgent Acoustic & Production Alerts (is_urgent=True) ---
    (
        "URG_01",
        "urgent_alert",
        "volume_down",
        True,
        VOICE_MALE,
        "Uwaga, mój odsłuch strasznie sprzęga i piszczy, ścisz to natychmiast!",
    ),
    (
        "URG_02",
        "urgent_alert",
        "mute_or_cut",
        True,
        VOICE_FEMALE,
        "Wokal drugi ma potężne sprzężenie, zmutuj ten mikrofon szybko!",
    ),
    (
        "URG_03",
        "urgent_alert",
        "volume_down",
        True,
        VOICE_MALE,
        "Zaraz ogłuchnę od tej gitary, bolą uszy, zdejmij ją pilnie!",
    ),
    (
        "URG_04",
        "urgent_alert",
        "info",
        True,
        VOICE_FEMALE,
        "Na torze basowym słychać mocny przester i wszystko strasznie trzeszczy!",
    ),
    (
        "URG_05",
        "urgent_alert",
        "mute_or_cut",
        True,
        VOICE_MALE,
        "Mikrofon perkusisty piszczy i sprzęga na scenie, odłącz go natychmiast!",
    ),
    (
        "URG_06",
        "urgent_alert",
        "foh_check",
        True,
        VOICE_FEMALE,
        "Janek, pilne! Zerwało stream i enkoder gubi klatki, sprawdź to szybko!",
    ),
    (
        "URG_07",
        "urgent_alert",
        "foh_check",
        True,
        VOICE_MALE,
        "Janku, zacięło obraz w aplikacji i bitrate spadł, pilnie sprawdź transmisję!",
    ),
    (
        "URG_08",
        "urgent_alert",
        "foh_check",
        True,
        VOICE_FEMALE,
        "Uwaga, na sumie i na FOH jest ostry przester, reagujcie natychmiast!",
    ),
    (
        "URG_09",
        "urgent_alert",
        "volume_up",
        True,
        VOICE_MALE,
        "Pilne, zupełnie nie słyszę klika w uchu, pogłośnij metronom szybko!",
    ),
    (
        "URG_10",
        "urgent_alert",
        "info",
        True,
        VOICE_FEMALE,
        "Słychać głośne sprzężenie w odsłuchu monitorowym, ratuj sytuację pilnie!",
    ),
    # --- 14 Negative-Control Clips (Casual Stage Banter & Camera/Lighting Cues) ---
    (
        "NEG_01",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Kamera jeden, przygotuj szeroki plan na całą scenę przed refrenem.",
    ),
    (
        "NEG_02",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Kamera dwa, powolny najazd na gitarzystę, wchodzisz na antenę za trzy sekundy.",
    ),
    (
        "NEG_03",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Kamera trzy, złap reakcję publiczności pod barierkami i trzymaj kadr.",
    ),
    (
        "NEG_04",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Kamera cztery, ostrość na perkusistę, bardzo ładne ujęcie, trzymamy dalej.",
    ),
    (
        "NEG_05",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Światła, w następnym utworze przechodzimy na ciepłe niebieskie kontry z tyłu.",
    ),
    (
        "NEG_06",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Dzięki chłopaki, ten numer poszedł dzisiaj rewelacyjnie, świetna energia na sali.",
    ),
    (
        "NEG_07",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Za dwie minuty zaczynamy bis, wszyscy gotowi na swoich stanowiskach.",
    ),
    (
        "NEG_08",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Kamera pięć, przejdź lekko w lewo, bo statyw zasłania twarz wokalistki.",
    ),
    (
        "NEG_09",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Kamera sześć, ładny detal na dłonie pianisty, zaraz na ciebie potnę.",
    ),
    (
        "NEG_10",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Pogoda na zewnątrz się poprawiła, więc po koncercie sprawnie spakujemy sprzęt.",
    ),
    (
        "NEG_11",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Kamera siedem, kran jedzie powoli w górę na finałowy akord piosenki.",
    ),
    (
        "NEG_12",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Super robota ekipa, wszystko idzie dokładnie według rozpiski czasowej.",
    ),
    (
        "NEG_13",
        "negative_control",
        "info",
        False,
        VOICE_FEMALE,
        "Techniczni na zapleczu, przynieście proszę zapasową wodę na prawą stronę sceny.",
    ),
    (
        "NEG_14",
        "negative_control",
        "info",
        False,
        VOICE_MALE,
        "Kamera dwa, daj mi szeroki kadr na publiczność jak tylko wygaszą reflektory.",
    ),
]


def convert_to_16k_mono_wav(src_path: Path, dst_path: Path) -> None:
    """Convert any audio file (mp3/aiff/etc.) to 16 kHz mono 16-bit PCM WAV."""
    # 1. Prefer PyAV (bundled with faster-whisper, zero external binary dependency)
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(
            format="s16", layout="mono", rate=16000
        )
        chunks: List[np.ndarray] = []
        with av.open(str(src_path)) as container:
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.int16))
            # Flush resampler
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.int16))

        if not chunks:
            raise RuntimeError(f"Decoded 0 audio samples from {src_path}")

        pcm = np.concatenate(chunks)
        with wave.open(str(dst_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return
    except Exception as av_err:
        # 2. Fallback to ffmpeg if installed
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-sample_fmt",
                    "s16",
                    str(dst_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        # 3. Fallback to macOS afconvert
        if shutil.which("afconvert"):
            subprocess.run(
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(src_path),
                    str(dst_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        raise RuntimeError(f"Could not convert {src_path} to 16k WAV: {av_err}")


async def synthesize_with_edge_tts(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+0%")
    await communicate.save(str(out_mp3))


def synthesize_with_macos_say(text: str, out_aiff: Path) -> str:
    voice = "Zosia"
    subprocess.run(
        ["say", "-v", voice, "-o", str(out_aiff), text],
        check=True,
    )
    return f"macOS-say:{voice}"


def inspect_wav(wav_path: Path) -> Tuple[int, int, int, float]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        dur = nframes / float(sr) if sr else 0.0
    return ch, sw, sr, dur


async def generate_all() -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    assert len(CORPUS_SPECS) == 36, f"Expected 36 clips, got {len(CORPUS_SPECS)}"

    rows: List[Dict[str, str]] = []
    engine_counts: Dict[str, int] = {"edge-tts": 0, "macos-say": 0}
    durations: List[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, (clip_id, category, expected_intent, is_urgent, voice, text) in enumerate(
            CORPUS_SPECS, start=1
        ):
            filename = f"{clip_id}.wav"
            wav_path = WAV_DIR / filename
            actual_voice = voice

            # Try edge-tts first (up to 2 attempts), fallback to macOS say if offline
            synthesized = False
            for attempt in range(2):
                try:
                    mp3_path = tmp / f"{clip_id}.mp3"
                    await synthesize_with_edge_tts(text, voice, mp3_path)
                    if mp3_path.exists() and mp3_path.stat().st_size > 1000:
                        convert_to_16k_mono_wav(mp3_path, wav_path)
                        engine_counts["edge-tts"] += 1
                        synthesized = True
                        break
                except Exception as e:
                    if attempt == 1:
                        print(f"[WARN] edge-tts failed for {clip_id}: {e}", file=sys.stderr)
                    await asyncio.sleep(0.4)

            if not synthesized:
                if "--strict-edge-tts" in sys.argv:
                    raise RuntimeError(f"edge-tts failed for {clip_id} under --strict-edge-tts.")
                if shutil.which("say"):
                    aiff_path = tmp / f"{clip_id}.aiff"
                    actual_voice = synthesize_with_macos_say(text, aiff_path)
                    convert_to_16k_mono_wav(aiff_path, wav_path)
                    engine_counts["macos-say"] += 1
                else:
                    raise RuntimeError(
                        f"Both edge-tts and macOS say failed for {clip_id}."
                    )

            ch, sw, sr, dur = inspect_wav(wav_path)
            if (ch, sw, sr) != (1, 2, 16000):
                raise RuntimeError(
                    f"Invalid WAV format for {filename}: ch={ch}, sw={sw}, sr={sr}"
                )
            durations.append(dur)
            print(
                f"[{idx:02d}/36] {filename} | {category:<16} | {expected_intent:<11} | "
                f"urgent={str(is_urgent):<5} | {dur:.2f}s | {actual_voice}"
            )

            rows.append(
                {
                    "clip_id": clip_id,
                    "filename": filename,
                    "category": category,
                    "expected_intent": expected_intent,
                    "is_urgent": "true" if is_urgent else "false",
                    "reference_text": text,
                    "voice": actual_voice,
                }
            )

    with open(GROUND_TRUTH_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "filename",
                "category",
                "expected_intent",
                "is_urgent",
                "reference_text",
                "voice",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Corpus Generation Summary ===")
    print(f"Total clips generated : {len(rows)} / 36")
    print(f"TTS engines used      : edge-tts={engine_counts['edge-tts']}, macos-say={engine_counts['macos-say']}")
    print(
        f"Duration stats (sec)  : min={min(durations):.2f}s, mean={np.mean(durations):.2f}s, max={max(durations):.2f}s"
    )
    print(f"WAV directory         : {WAV_DIR}")
    print(f"Ground truth CSV      : {GROUND_TRUTH_CSV}")


if __name__ == "__main__":
    asyncio.run(generate_all())
