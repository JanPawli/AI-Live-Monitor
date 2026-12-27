# Structured Error Analysis — Offline Polish ASR & Deterministic Intent Extraction

## 1. Separation of Error Sources (Oracle 0% WER Baseline vs. End-to-End ASR)

Running the frozen `src/intent_analyzer.py` directly on the ground-truth transcripts (0% WER ceiling) yields **Intent Macro-F1 = `0.9290`**, **Urgent Recall = `100.0%`**, and **False Alarm Rate = `7.1%`**.

### Structural / Rule-Based Failures Inherent to Frozen `IntentAnalyzer` (Independent of ASR):

| Clip ID | Category | Expected Intent | Predicted Intent | Exp/Pred Urgent | Reference Text |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `REQ_10` | `mix_request` | `eq_low_cut` | `volume_down` | `False` / `False` | Zdejmij dół na wokalu głównym, bo strasznie buczy w odsłuchu. |
| `NEG_14` | `negative_control` | `info` | `volume_up` | `False` / `False` | Kamera dwa, daj mi szeroki kadr na publiczność jak tylko wygaszą reflektory. |

## 2. Per-Model ASR & Downstream Intent Failure Breakdown

### Model: `base`
- **Intent mismatches:** 3 / 36 | **Missed urgent alerts:** 0 / 10 | **Negative-control false alarms:** 1 / 14

**Top 5 Highest-WER Clips:**

| Clip ID | WER (%) | Exp -> Pred Intent | Reference | Whisper Hypothesis |
| :--- | ---: | :--- | :--- | :--- |
| `NEG_09` | 45.5 | `info` -> `info` | Kamera sześć, ładny detal na dłonie pianisty, zaraz na ciebie potnę. | Kamera 6, ładny detalna dłoni pianisty, zaraz na ciebie potne. |
| `NEG_02` | 41.7 | `info` -> `info` | Kamera dwa, powolny najazd na gitarzystę, wchodzisz na antenę za trzy sekundy. | Kamera 2, powolny na jasna gitarzyste, wchodzisz na antenę za 3 sekundy. |
| `URG_04` | 40.0 | `info` -> `info` | Na torze basowym słychać mocny przester i wszystko strasznie trzeszczy! | na to, że basowym słuchać mocny przester i wszystko strasznie trześczy. |
| `URG_05` | 40.0 | `mute_or_cut` -> `info` | Mikrofon perkusisty piszczy i sprzęga na scenie, odłącz go natychmiast! | Mikrofon perkusisty, piszczy i sprzęga na scenie, odłąd go na tych miast. |
| `NEG_13` | 36.4 | `info` -> `info` | Techniczni na zapleczu, przynieście proszę zapasową wodę na prawą stronę sceny. | Technicznie na za pleczu przynijście proszę zapasową wodę na prawą stronę sceny. |

**All Downstream Intent / Urgency Failures:**

| Clip ID | Category | Exp -> Pred Intent | Exp -> Pred Urgent | Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `REQ_10` | `mix_request` | `eq_low_cut` -> `volume_down` | `False` -> `False` | Zdejmij dół na wokalu głównym, bo ostatnie buty w odsłuchu. |
| `URG_05` | `urgent_alert` | `mute_or_cut` -> `info` | `True` -> `True` | Mikrofon perkusisty, piszczy i sprzęga na scenie, odłąd go na tych miast. |
| `NEG_14` | `negative_control` | `info` -> `volume_up` | `False` -> `False` | Kamera 2, daj mi szeroki kadr na publiczności aktylko-wygaszą reflektory. |

### Model: `small`
- **Intent mismatches:** 2 / 36 | **Missed urgent alerts:** 0 / 10 | **Negative-control false alarms:** 1 / 14

**Top 5 Highest-WER Clips:**

| Clip ID | WER (%) | Exp -> Pred Intent | Reference | Whisper Hypothesis |
| :--- | ---: | :--- | :--- | :--- |
| `URG_05` | 40.0 | `mute_or_cut` -> `mute_or_cut` | Mikrofon perkusisty piszczy i sprzęga na scenie, odłącz go natychmiast! | Mikrofon perkusiste piszczy i sprzęga na scenie, odłącz go na tych niast. |
| `URG_01` | 30.0 | `volume_down` -> `volume_down` | Uwaga, mój odsłuch strasznie sprzęga i piszczy, ścisz to natychmiast! | Uwaga, mój odsłuch strasznie sprzęga i piszczy, ścisz to na tych niast. |
| `NEG_03` | 30.0 | `info` -> `info` | Kamera trzy, złap reakcję publiczności pod barierkami i trzymaj kadr. | Kamera 3 złap reakcję publiczności pod barierkami i trzy maj kadr. |
| `NEG_04` | 30.0 | `info` -> `info` | Kamera cztery, ostrość na perkusistę, bardzo ładne ujęcie, trzymamy dalej. | Kamera 4, ostroś na perkusiste, bardzo ładne ujęcie, trzymamy dalej. |
| `URG_07` | 27.3 | `foh_check` -> `foh_check` | Janku, zacięło obraz w aplikacji i bitrate spadł, pilnie sprawdź transmisję! | Janku zaczęła obraz w aplikacji i bitratespadu pilnie sprawdź transmisję. |

**All Downstream Intent / Urgency Failures:**

| Clip ID | Category | Exp -> Pred Intent | Exp -> Pred Urgent | Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `REQ_10` | `mix_request` | `eq_low_cut` -> `volume_down` | `False` -> `False` | Zdejmij dół na wokalu głównym, bo strasznie buczy w odsłuchu. |
| `NEG_14` | `negative_control` | `info` -> `volume_up` | `False` -> `False` | Kamera 2. Daj mi szeroki kadr na publiczność, jak tylko wygaszą reflektory. |

### Model: `medium`
- **Intent mismatches:** 2 / 36 | **Missed urgent alerts:** 0 / 10 | **Negative-control false alarms:** 1 / 14

**Top 5 Highest-WER Clips:**

| Clip ID | WER (%) | Exp -> Pred Intent | Reference | Whisper Hypothesis |
| :--- | ---: | :--- | :--- | :--- |
| `NEG_04` | 20.0 | `info` -> `info` | Kamera cztery, ostrość na perkusistę, bardzo ładne ujęcie, trzymamy dalej. | Kamera 4, ostrość na perkusiste, bardzo ładne ujęcie, trzymamy dalej. |
| `URG_06` | 18.2 | `foh_check` -> `foh_check` | Janek, pilne! Zerwało stream i enkoder gubi klatki, sprawdź to szybko! | Janek, pilne! Zerwało stream i enkoder Gubiklatki, sprawdź to szybko! |
| `NEG_02` | 16.7 | `info` -> `info` | Kamera dwa, powolny najazd na gitarzystę, wchodzisz na antenę za trzy sekundy. | Kamera 2, powolny najazd na gitarzystę, wchodzisz na antenę za 3 sekundy. |
| `URG_10` | 11.1 | `info` -> `info` | Słychać głośne sprzężenie w odsłuchu monitorowym, ratuj sytuację pilnie! | Słychać głośne sprzeżenie w odsłuchu monitorowym? Ratuj sytuację pilnie. |
| `NEG_01` | 10.0 | `info` -> `info` | Kamera jeden, przygotuj szeroki plan na całą scenę przed refrenem. | Kamera 1. Przygotuj szeroki plan na całą scenę przed refrenem. |

**All Downstream Intent / Urgency Failures:**

| Clip ID | Category | Exp -> Pred Intent | Exp -> Pred Urgent | Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `REQ_10` | `mix_request` | `eq_low_cut` -> `volume_down` | `False` -> `False` | Zdejmij dół na wokalu głównym, bo strasznie buczy w odsłuchu. |
| `NEG_14` | `negative_control` | `info` -> `volume_up` | `False` -> `False` | Kamera 2, daj mi szeroki kadr na publiczność, jak tylko wygaszą reflektory. |

### Model: `large-v3-turbo`
- **Intent mismatches:** 2 / 36 | **Missed urgent alerts:** 0 / 10 | **Negative-control false alarms:** 1 / 14

**Top 5 Highest-WER Clips:**

| Clip ID | WER (%) | Exp -> Pred Intent | Reference | Whisper Hypothesis |
| :--- | ---: | :--- | :--- | :--- |
| `NEG_12` | 22.2 | `info` -> `info` | Super robota ekipa, wszystko idzie dokładnie według rozpiski czasowej. | Superrobota Ekipa, wszystko idzie dokładnie według rozpiski czasowej. |
| `NEG_02` | 16.7 | `info` -> `info` | Kamera dwa, powolny najazd na gitarzystę, wchodzisz na antenę za trzy sekundy. | Kamera 2. Powolny najazd na gitarzystę. Wchodzisz na antenę za 3 sekundy. |
| `URG_10` | 11.1 | `info` -> `info` | Słychać głośne sprzężenie w odsłuchu monitorowym, ratuj sytuację pilnie! | Słychać głośne sprzeżenie w odsłuchu monitorowym, ratuj sytuację pilnie. |
| `NEG_01` | 10.0 | `info` -> `info` | Kamera jeden, przygotuj szeroki plan na całą scenę przed refrenem. | Kamera 1. Przygotuj szeroki plan na całą scenę przed refrenem. |
| `NEG_03` | 10.0 | `info` -> `info` | Kamera trzy, złap reakcję publiczności pod barierkami i trzymaj kadr. | Kamera 3 – złap reakcję publiczności pod barierkami i trzymaj kadr. |

**All Downstream Intent / Urgency Failures:**

| Clip ID | Category | Exp -> Pred Intent | Exp -> Pred Urgent | Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `REQ_10` | `mix_request` | `eq_low_cut` -> `volume_down` | `False` -> `False` | Zdejmij dół na wokalu głównym, bo strasznie buczy w odsłuchu. |
| `NEG_14` | `negative_control` | `info` -> `volume_up` | `False` -> `False` | Kamera 2 daj mi szeroki kadr na publiczność jak tylko wygaszą reflektory. |

## 3. Recurring Failure Hotspots Across All 4 Model Tiers

- **`REQ_10`** (`eq_low_cut` -> `volume_down`): occurred in **4/4** models.
- **`NEG_14`** (`info` -> `volume_up`): occurred in **4/4** models.
- **`URG_05`** (`mute_or_cut` -> `info`): occurred in **1/4** models.
