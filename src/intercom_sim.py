import asyncio
import random
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple


# Realistyczne rozmowy interkomowe po polsku (slang realizatorski/telewizyjny/koncertowy)
# Format dialogu: lista kroków (channel_id, tekst)
# CH 2 = BOGUSIA (Realizator Wizji), CH 3..9 = KAMERA 1..7
CAMERA_DIALOGUES: List[List[Tuple[int, str]]] = [
    [
        (2, "Uwaga jedynka, szykuj szeroki na całą scenę, zaraz cię biorę na program!"),
        (3, "Jedynka gotowa, szeroki siedzi, ostrość żyleta, możesz ciąć!"),
        (2, "Cięcie na jeden! Trzymaj statycznie przez zwrotkę."),
    ],
    [
        (2, "Dwójka, podjedź trochę szwenkiem w lewo i złap ciasny na wokal, idziesz następny!"),
        (4, "Dwójka ma ciasny na wokal, tylko dym mi wchodzi w kadr, lekko przymykam przesłonę."),
        (2, "Spoko dwójka, dobrze to wygląda, za trzy, dwa, jeden — cięcie na dwa!"),
    ],
    [
        (2, "Trójka, odjedź lekko zoomem bo obcinasz gitarzyście główkę, daj plan amerykański!"),
        (5, "Robi się Bogusia, odjeżdżam — teraz gitara w pełnym kadrze, czekam na czerwone!"),
    ],
    [
        (2, "Czwórka idziesz na wizję na refren, łap zbliżenie na twarz i nie ruszaj już kadru!"),
        (6, "Czwórka na czerwonym, trzymam wokal, światło kontrowe lekko przepala ale ogarniam irisem."),
    ],
    [
        (2, "Piątka, zjedź kranem niżej na stopę i werbel, zaraz wchodzi przejście na bębnach!"),
        (7, "Piątka zjeżdża kranem na perkę, za trzy sekundy jestem na pozycji, bierz kiedy chcesz!"),
        (2, "Pięknie piątka, wjeżdżamy na pięć — trzymaj ten najazd!"),
    ],
    [
        (2, "Szóstka na gimbalu, wbijaj bokiem od lewej na scenę tylko nie wejdź w kadr jedynce!"),
        (8, "Szóstka leci na gimbalu, pilnuję jedynki, mam kozacką kontrę zza pleców wokalisty!"),
        (2, "Sztos ujęcie szóstka, biorę cię za moment na przebitkę!"),
    ],
    [
        (2, "Siódemka, dawaj mi panoramę na publikę na refren, potrzebuję rąk w górze!"),
        (9, "Siódemka ma pełną salę, ludzie skaczą, panorama idzie płynnie, możesz ciąć!"),
    ],
    [
        (3, "Bogusia, jedynka melduje — kabel mi się lekko przyblokował przy barierce, trzymam szeroki bez jazdy."),
        (2, "Przyjęłam jedynka, nie ruszaj się, pokryję cię dwójką i czwórką."),
    ],
    [
        (8, "Bogusia, bateria w gimbalu zeszła na dwadzieścia procent, po tym kawałku lecę na szybką podmiankę!"),
        (2, "Okej szóstka, zrobimy ci okienko na zapowiedzi, wyrobisz się spokojnie."),
    ],
    [
        (2, "Uwaga wszyscy, za dziesięć sekund solówka na gitarze — trójka na ostro, piątka szykuje odjazd kranem!"),
        (5, "Trójka siedzi na gryfie, ostrość na palcach, dawaj czerwone!"),
        (7, "Piątka gotowa do odjazdu z kranu, czekam na komendę!"),
    ],
    [
        (6, "Czwórka tutaj — balans bieli mi lekko uciekł przy niebieskich parach, już koryguję na kamerze."),
        (2, "Widzę na podglądzie czwórka, teraz jest idealnie, nie ruszaj już temperatury!"),
    ],
    [
        (9, "Siódemka z backstage'u — gość specjalny już stoi w lewej kulisie i szykuje się do wejścia!"),
        (2, "Super siódemka, trzymaj go na oku! Dwójka, bądź gotowy złapać wejście z lewej strony sceny!"),
        (4, "Dwójka przyjęła, pilnuję lewej kulisy!"),
    ],
    [
        (2, "Czwórka, minimalnie wyżej kadr, za dużo powietrza nad głową wokalisty!"),
        (6, "Poprawione Bogusia, teraz kadr siedzi jak trzeba."),
    ],
    [
        (7, "Piątka z kranu — mogę zrobić szybki przelot nad publiką pod koniec refrenu?"),
        (2, "Dawaj piątka, ale płynnie bez szarpnięcia, wyjdę z ciebie prosto w jedynkę!"),
        (3, "Jedynka czeka na przejęcie szerokim!"),
    ],
]

# Pytania Bogusi (Realizator Transmisji) kierowane bezpośrednio do Janka (Administratora Streama)
BOGUSIA_TO_JANEK_QUESTIONS: List[str] = [
    "Janek, jak tam stream — wchodzi wszystko czysto do apki? Nie gubimy żadnych klatek?",
    "Ej Janek, sprawdź bitrate i czy obraz z kamer wchodzi równo z dźwiękiem na transmisji!",
    "Janek, na YouTube i w apce wszystko leci płynnie? Sprawdź proszę czy sygnał z wozu siedzi na zielono!",
    "Hej Janek, słyszysz nas dobrze na interkomie? Wszystko w aplikacji wyświetla się bez opóźnień?",
    "Janek, za dwie minuty wchodzimy w główną część transmisji — stream stabilny, wszystko działa na sto procent?",
    "Janek, z czatu pisali, że lekko rozjeżdża się dźwięk z obrazem — zerkniesz na synchronizację na streamie?",
    "Janek, pilnie zerknij na enkoder i stream — na podglądzie coś zacięło i chyba gubi klatki!",
    "Hej Janek, jak tam podgląd wszystkich kamer u ciebie — wszystko wchodzi w apce czysto czy któraś linia się tnie?",
]


class IntercomSimulator:
    """
    Stały, ciągły generator realistycznej komunikacji interkomowej (Bogusia — Realizator Wizji
    <-> Kamery 1–7) ze slangiem realizatorskim + okresowe pytania Bogusi bezpośrednio do Janka.
    """

    def __init__(
        self,
        on_utterance: Callable[[int, str], Coroutine[Any, Any, Any]],
        on_event: Optional[Callable[[str, Any], Coroutine[Any, Any, Any]]] = None,
    ):
        self.on_utterance = on_utterance
        self.on_event = on_event
        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self._dialogue_idx: int = 0
        self._janek_q_idx: int = 0
        self._exchanges_since_janek: int = 0

        # Przetasuj kolejność na starcie, żeby za każdym razem brzmiało naturalnie
        self._dialogues = list(CAMERA_DIALOGUES)
        self._janek_questions = list(BOGUSIA_TO_JANEK_QUESTIONS)
        random.shuffle(self._dialogues)
        random.shuffle(self._janek_questions)

    @property
    def running(self) -> bool:
        return self._running

    def get_status(self) -> Dict[str, Any]:
        return {"running": self._running}

    async def start(self) -> Dict[str, Any]:
        if self._running and self._task and not self._task.done():
            return self.get_status()
        self._running = True
        self._task = asyncio.create_task(self._loop())
        await self._emit("intercom_status", self.get_status())
        print("[IntercomSim] START — ciągła komunikacja Bogusia <-> Kamery 1–7 aktywna")
        return self.get_status()

    async def stop(self) -> Dict[str, Any]:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self._emit("intercom_status", self.get_status())
        print("[IntercomSim] STOP")
        return self.get_status()

    async def _speak_line(self, channel_id: int, text: str):
        if not self._running:
            return
        # Pokaż krótki status 'MÓWI' na konkretnym torze zanim pojawi się tekst (jak w prawdziwym interkomie)
        await self._emit("channel_speaking", {
            "channel_id": channel_id,
            "speaking": True,
            "state": "speaking",
        })
        await asyncio.sleep(random.uniform(0.9, 1.5))
        if not self._running:
            return
        await self.on_utterance(channel_id, text)
        await self._emit("channel_speaking", {
            "channel_id": channel_id,
            "speaking": False,
            "state": "idle",
        })

    async def _loop(self):
        try:
            # Krótkie opóźnienie po starcie serwera, żeby okno zdążyło podpiąć WebSocket
            await asyncio.sleep(2.2)

            # Przywitanie od Bogusi na start transmisji
            if self._running:
                await self._speak_line(
                    2,
                    "Próba interkomu — Bogusia realizuje transmisję! Kamerzyści 1 do 7 meldujcie kadry, a Janek sprawdź czy wszystko czysto wchodzi na stream i w apkę!",
                )
                await asyncio.sleep(random.uniform(3.5, 5.0))

            while self._running:
                # Co 2–3 wymiany między kamerami Bogusia zagaduje bezpośrednio do Janka
                if self._exchanges_since_janek >= random.randint(2, 3):
                    q_text = self._janek_questions[self._janek_q_idx % len(self._janek_questions)]
                    self._janek_q_idx += 1
                    self._exchanges_since_janek = 0
                    await self._speak_line(2, q_text)
                    await asyncio.sleep(random.uniform(5.5, 8.0))
                    continue

                dialogue = self._dialogues[self._dialogue_idx % len(self._dialogues)]
                self._dialogue_idx += 1
                self._exchanges_since_janek += 1

                for ch_id, line in dialogue:
                    if not self._running:
                        break
                    await self._speak_line(ch_id, line)
                    await asyncio.sleep(random.uniform(1.8, 3.2))

                await asyncio.sleep(random.uniform(3.5, 6.0))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[IntercomSim Error] {e}")

    async def _emit(self, event_type: str, data: Any):
        if self.on_event:
            try:
                await self.on_event(event_type, data)
            except Exception:
                pass
