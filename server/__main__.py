"""python -m server [--port 8000] [--host 127.0.0.1] [--no-browser]"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from server.main import serve


def main() -> None:
    ap = argparse.ArgumentParser(description="Evidence Atlas web app")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 (default): this machine only. On a server keep it and put a reverse proxy "
                         "with HTTPS in front; 0.0.0.0 exposes plain HTTP to the network.")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Evidence Atlas at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    serve(args.port, args.host)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    main()
