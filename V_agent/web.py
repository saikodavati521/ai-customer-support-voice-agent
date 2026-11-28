"""Serve the browser call screen and mint short lived LiveKit participant tokens."""

from __future__ import annotations

import json
import os
import secrets
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from livekit import api

from config import settings

load_dotenv()

WEB_DIR = Path(__file__).with_name("frontend")


class VoiceAgentHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/", "/index.html"):
            self.send_error(404)
            return

        page = (WEB_DIR / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/token":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            name = str(payload.get("name", "Guest")).strip()[:60] or "Guest"
            room = f"ksn-{secrets.token_urlsafe(9)}"
            token = (
                api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
                .with_identity(f"guest-{secrets.token_urlsafe(8)}")
                .with_name(name)
                .with_ttl(timedelta(hours=1))
                .with_grants(
                    api.VideoGrants(
                        room_join=True,
                        room=room,
                        can_publish=True,
                        can_subscribe=True,
                        can_publish_data=True,
                    )
                )
                .to_jwt()
            )
            self._send_json(200, {"serverUrl": settings.livekit_url, "room": room, "token": token})
        except (ValueError, TypeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid call request."})
        except Exception:
            self._send_json(500, {"error": "Could not start a call. Check the LiveKit configuration."})

    def _send_json(self, status: int, value: dict[str, str]) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[voice-ui] {args[0]}")


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("KSN_VOICE_UI_PORT", "8765"))
    print("Start the LiveKit worker separately with: python -m V_agent.main dev")
    try:
        server = ThreadingHTTPServer((host, port), VoiceAgentHandler)
    except OSError as exc:
        raise SystemExit(
            f"Could not open {host}:{port} ({exc}). Set KSN_VOICE_UI_PORT to an available port."
        ) from exc
    print(f"KSN voice UI: http://{host}:{server.server_port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
