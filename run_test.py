import os
import socket
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# Wersja TESTOWA — działa na osobnym porcie 8001 i osobnym pliku config_test.yaml
# (nie koliduje z aplikacją koncertową AI Live Monitor.app na porcie 8000!)
os.environ["AI_MONITOR_MODE"] = "test"
os.environ["AI_MONITOR_CONFIG"] = "config_test.yaml"
os.environ["AI_MONITOR_PORT"] = "8001"

import uvicorn


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    port = 8001
    host = "0.0.0.0"
    local_ip = get_local_ip()

    print("\n" + "=" * 68)
    print(" 🧪  AI LIVE MONITOR — WERSJA TESTOWA (Bogusia ↔ Kamery 1–7 + Demo)")
    print("=" * 68)
    print(f" ▶ Przeglądarka (Pulpit TEST):  http://localhost:{port}")
    print(f" ▶ Tablet / Telefon (TEST):     http://{local_ip}:{port}/tablet")
    print(f" ▶ Konfiguracja:                config_test.yaml (nie rusza koncertu!)")
    print("=" * 68)
    print(" Naciśnij Ctrl+C, aby zatrzymać wersję testową.\n")

    uvicorn.run("src.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
