import asyncio
import sys
from src.intent_analyzer import IntentAnalyzer
from src.audio_engine import AudioEngine

def test_intent_analyzer():
    analyzer = IntentAnalyzer()

    # Test 1: Perkusista chce bas
    res1 = analyzer.analyze("Perkusista", "Ej, pogłośnij mi ten bas w odsłuchu, bo nic nie słyszę z tyłu!")
    assert res1.action_type == "volume_up", f"Expected volume_up, got {res1.action_type}"
    assert "Bas" in res1.element, f"Expected Bas, got {res1.element}"
    assert res1.priority == "normal"
    print("✓ Test 1: Perkusista -> Bas (PASS)")

    # Test 2: Wokalista chce podciąć górę i dodać pogłos
    res2 = analyzer.analyze("Wokal Główny", "Piecze w uszach, podetnij mi trochę górę na wokalu i daj odrobinę pogłosu.")
    assert "Wokal" in res2.element
    assert res2.action_type == "eq_high_cut"
    assert "High-Cut" in res2.action_display
    print("✓ Test 2: Wokal -> EQ High-Cut (PASS)")

    # Test 3: Pilny alarm (sprzężenie)
    res3 = analyzer.analyze("BOGUSIA", "Piszczy i sprzęga w monitorze odsłuchowym, szybko ścisz!")
    assert res3.priority == "urgent", f"Expected urgent, got {res3.priority}"
    assert res3.action_type == "volume_down"
    print("✓ Test 3: Bogusia -> Sprzężenie / Urgent (PASS)")

    # Test 3b: Bogusia pyta Janka czy wszystko działa
    res3b = analyzer.analyze("BOGUSIA", "Janek, słyszysz mnie? Wszystko u ciebie działa na mikserze?")
    assert res3b.action_type == "foh_check", f"Expected foh_check, got {res3b.action_type}"
    print("✓ Test 3b: Bogusia -> Pytanie do Janka / FOH (PASS)")

async def test_audio_engine():
    # Test wersji KONCERTOWEJ (config.yaml — zero auto-interkomu, odporny na zapisaną scenę)
    concert_engine = AudioEngine(config_path="config.yaml", app_mode="concert")
    assert concert_engine.app_mode == "concert"
    assert concert_engine.intercom_auto is False
    assert len(concert_engine.channels) >= 1, "Expected at least 1 concert channel in config.yaml"

    first_ch_id = next(iter(concert_engine.channels))
    expected_name = concert_engine.channels[first_ch_id].name
    msg = await concert_engine.process_utterance(first_ch_id, "Daj mi więcej basu!")
    assert msg.channel_id == first_ch_id
    assert msg.musician == expected_name
    assert concert_engine.channels[first_ch_id].active_requests_count == 1

    resolved = await concert_engine.resolve_message(msg.id)
    assert resolved is True
    assert concert_engine.channels[first_ch_id].active_requests_count == 0
    print(f"✓ Test 4a: Wersja KONCERTOWA (config.yaml, {len(concert_engine.channels)} kanałów, brak symulatora) (PASS)")

    # Test wersji TESTOWEJ (config_test.yaml — JANEK + BOGUSIA + KAMERY 1-7)
    test_engine = AudioEngine(config_path="config_test.yaml", app_mode="test")
    assert test_engine.app_mode == "test"
    assert test_engine.intercom_auto is True
    assert len(test_engine.channels) == 9
    assert test_engine.channels[1].name == "JANEK"
    assert test_engine.channels[2].name == "BOGUSIA"
    print("✓ Test 4b: Wersja TESTOWA (config_test.yaml, JANEK + BOGUSIA + KAMERY 1-7) (PASS)")

    # Test 5: Wykrywanie urządzeń i routing (zwraca listę realnie podpiętych wejść CoreAudio)
    devices = concert_engine.detect_audio_devices()
    assert isinstance(devices, list)
    print(f"✓ Test 5: Wykryto {len(devices)} podpiętych urządzeń audio (PASS)")

async def test_api_endpoints():
    from src.server import get_tablet, get_info

    # Test get_tablet()
    res_tab = await get_tablet()
    assert res_tab.path == "static/tablet.html"
    print("✓ Test 6: Endpoint /tablet serwuje poprawny plik widoku tabletu (PASS)")

    # Test get_info()
    data = await get_info()
    assert "local_ip" in data
    assert "tablet_url" in data
    assert "/tablet" in data["tablet_url"]
    print("✓ Test 7: Endpoint /api/info zwraca poprawne dane sieciowe (PASS)")

def main():
    print("Uruchamianie testów weryfikacyjnych...")
    test_intent_analyzer()
    asyncio.run(test_audio_engine())
    asyncio.run(test_api_endpoints())
    print("\n🎉 Wszystkie testy przeszły pomyślnie!")

if __name__ == "__main__":
    main()
