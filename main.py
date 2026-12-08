"""SafeGuard Vision AI — Helmet & Danger Zone Detection Server Entrypoint."""

import argparse
import os
import signal
import sys
import threading
import time
import webbrowser

from detector_engine import SafetyDetectorEngine
from server import create_server


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SafeGuard Vision AI — Helmet Compliance & Danger Zone Monitoring UI"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="HTTP server port (default: 8080)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional initial video path, URL/RTSP link, or 'webcam' to start automatically",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the UI in the default web browser",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = SafetyDetectorEngine()

    if args.source:
        src = args.source.strip()
        if src.lower() == "webcam":
            engine.start_source(0, "webcam", label="Webcam #0")
        else:
            engine.start_source(src, "link", label=os.path.basename(src) or src)

    httpd = create_server(args.host, args.port, engine)
    url = f"http://{args.host}:{args.port}"

    print("=" * 64)
    print("  SafeGuard Vision AI — Helmet & Danger Zone Safety Dashboard")
    print(f"  Dashboard URL : {url}")
    print(f"  Compute Device: {engine.get_status()['device_name']}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 64, flush=True)

    if not args.no_browser:
        def _open_browser() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open_browser, daemon=True).start()

    def _shutdown_handler(signum, frame) -> None:
        print("\nShutting down SafeGuard Vision AI...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    try:
        httpd.serve_forever()
    finally:
        engine.shutdown()
        httpd.server_close()
        print("Server stopped cleanly.")


if __name__ == "__main__":
    main()