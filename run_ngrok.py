"""Launch the Streamlit dashboard locally and expose it via ngrok."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from pyngrok import ngrok


def wait_for_port(host: str, port: int, timeout_s: float = 30.0) -> bool:
    """Wait until the local Streamlit TCP port accepts connections."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.5)
    return False


def main() -> int:
    port = int(os.environ.get("STREAMLIT_PORT", "8501"))
    app_path = Path(__file__).resolve().parent / "app.py"
    if not app_path.exists():
        print(f"File tidak ditemukan: {app_path}")
        return 1

    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if token:
        ngrok.set_auth_token(token)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
    ]
    print("Menyalakan server Streamlit...")
    proc = subprocess.Popen(cmd)

    try:
        if not wait_for_port("127.0.0.1", port, timeout_s=30.0):
            print("Server Streamlit gagal siap dalam 30 detik.")
            proc.terminate()
            return 1

        tunnel = ngrok.connect(port)
        print("=" * 55)
        print("Dashboard Streamlit aktif melalui ngrok:")
        print(tunnel.public_url)
        print("Tekan Ctrl+C untuk menghentikan server dan tunnel.")
        print("=" * 55)

        return proc.wait()
    except KeyboardInterrupt:
        print("\nMenghentikan ngrok dan server Streamlit...")
        return 0
    finally:
        ngrok.kill()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
