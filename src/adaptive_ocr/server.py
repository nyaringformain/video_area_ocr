from __future__ import annotations

import json
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from adaptive_ocr.models import ValidationError, default_label_payload
from adaptive_ocr.storage import (
    DatasetError,
    DatasetPaths,
    latest_label_revisions,
    load_candidates,
    load_labels,
    read_json,
    save_label_revision,
)


_MAX_REQUEST_BYTES = 1_000_000
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class ReviewApplication:
    def __init__(self, paths: DatasetPaths):
        self.paths = paths
        self.write_lock = threading.Lock()

    def tracks_for_reviewer(self, reviewer: str | None) -> dict[str, Any]:
        candidates = load_candidates(self.paths)
        known_ids = {candidate["track_id"] for candidate in candidates}
        labels = load_labels(self.paths, known_track_ids=known_ids)
        latest = latest_label_revisions(labels)
        try:
            split_data = read_json(self.paths.splits)
            splits = split_data.get("videos", {})
        except DatasetError:
            splits = {}

        tracks = []
        for candidate in candidates:
            track_id = candidate["track_id"]
            record = {
                **candidate,
                "split": splits.get(candidate["video_id"]),
                "clip_ready": (
                    self.paths.clips / f"{candidate['track_id']}.mp4"
                ).is_file(),
                "clip_url": f"/clips/{quote(track_id, safe='')}.mp4",
                "label": (
                    latest.get((track_id, reviewer)) if reviewer is not None else None
                ),
            }
            tracks.append(record)
        return {
            "schema_version": 1,
            "reviewer": reviewer,
            "tracks": tracks,
            "default_label": default_label_payload(),
        }

    def save(
        self,
        track_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        reviewer = payload.pop("reviewer", None)
        if reviewer is None:
            raise ValidationError("reviewer", "is required")
        with self.write_lock:
            return save_label_revision(
                self.paths,
                track_id,
                reviewer,
                payload,
            )


def _handler_class(application: ReviewApplication) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        server_version = "AdaptiveOCRReview/1"

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_resource("index.html", "text/html; charset=utf-8")
                return
            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if parsed.path.startswith("/static/"):
                name = parsed.path.removeprefix("/static/")
                if "/" in name or name not in {"app.js", "style.css"}:
                    self._send_error(HTTPStatus.NOT_FOUND, "asset not found")
                    return
                media_type = (
                    "text/javascript; charset=utf-8"
                    if name.endswith(".js")
                    else "text/css; charset=utf-8"
                )
                self._send_resource(name, media_type)
                return
            if parsed.path == "/api/schema":
                try:
                    self._send_json(read_json(application.paths.schema))
                except DatasetError as exc:
                    self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
                return
            if parsed.path == "/api/tracks":
                query = parse_qs(parsed.query)
                reviewer = query.get("reviewer", [None])[0]
                try:
                    self._send_json(application.tracks_for_reviewer(reviewer))
                except (DatasetError, ValidationError) as exc:
                    self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
                return
            if parsed.path.startswith("/clips/") and parsed.path.endswith(".mp4"):
                encoded_track_id = parsed.path[len("/clips/") : -len(".mp4")]
                self._send_clip(unquote(encoded_track_id))
                return
            self._send_error(HTTPStatus.NOT_FOUND, "route not found")

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            prefix = "/api/labels/"
            if not parsed.path.startswith(prefix):
                self._send_error(HTTPStatus.NOT_FOUND, "route not found")
                return
            track_id = unquote(parsed.path[len(prefix) :])
            try:
                payload = self._read_json_body()
                revision = application.save(track_id, payload)
                self._send_json(revision, status=HTTPStatus.CREATED)
            except (DatasetError, ValidationError, ValueError) as exc:
                self._send_error(HTTPStatus.BAD_REQUEST, str(exc))

        def do_HEAD(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path.startswith("/clips/") and parsed.path.endswith(".mp4"):
                encoded_track_id = parsed.path[len("/clips/") : -len(".mp4")]
                self._send_clip(unquote(encoded_track_id), include_body=False)
                return
            self._send_error(HTTPStatus.NOT_FOUND, "route not found")

        def _read_json_body(self) -> dict[str, Any]:
            length_text = self.headers.get("Content-Length")
            if length_text is None:
                raise ValueError("Content-Length is required")
            try:
                length = int(length_text)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length < 0 or length > _MAX_REQUEST_BYTES:
                raise ValueError("request body is too large")
            raw = self.rfile.read(length)
            try:
                value = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("request body must be valid UTF-8 JSON") from exc
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def _send_resource(self, name: str, media_type: str) -> None:
            content = (
                files("adaptive_ocr")
                .joinpath("static", name)
                .read_bytes()
            )
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; media-src 'self'; "
                "script-src 'self'; style-src 'self'",
            )
            self.end_headers()
            self.wfile.write(content)

        def _send_clip(self, track_id: str, *, include_body: bool = True) -> None:
            try:
                candidates = load_candidates(application.paths)
            except (DatasetError, ValidationError) as exc:
                self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
                return
            if track_id not in {
                candidate["track_id"] for candidate in candidates
            }:
                self._send_error(HTTPStatus.NOT_FOUND, "unknown track")
                return
            path = application.paths.clips / f"{track_id}.mp4"
            if not path.is_file():
                self._send_error(HTTPStatus.NOT_FOUND, "clip has not been prepared")
                return

            size = path.stat().st_size
            start, end = 0, max(size - 1, 0)
            status = HTTPStatus.OK
            range_header = self.headers.get("Range")
            if range_header:
                match = _RANGE_RE.fullmatch(range_header.strip())
                if not match:
                    self._send_range_error(size)
                    return
                first, last = match.groups()
                if not first and not last:
                    self._send_range_error(size)
                    return
                if first:
                    start = int(first)
                    end = int(last) if last else size - 1
                else:
                    suffix_length = int(last)
                    if suffix_length <= 0:
                        self._send_range_error(size)
                        return
                    start = max(0, size - suffix_length)
                    end = size - 1
                if start >= size or end < start:
                    self._send_range_error(size)
                    return
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

            content_length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_length))
            self.send_header("Cache-Control", "private, max-age=3600")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not include_body or content_length == 0:
                return
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = content_length
                while remaining:
                    chunk = handle.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _send_range_error(self, size: int) -> None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send_json(
            self, value: Any, *, status: HTTPStatus = HTTPStatus.OK
        ) -> None:
            content = (
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                .encode("utf-8")
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _send_error(self, status: HTTPStatus, message: str) -> None:
            self._send_json({"error": message}, status=status)

        def log_message(self, format_string: str, *args: object) -> None:
            print(f"[review-ui] {self.address_string()} {format_string % args}")

    return ReviewHandler


def create_server(
    paths: DatasetPaths,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    application = ReviewApplication(paths)
    return ThreadingHTTPServer((host, port), _handler_class(application))


def serve(
    paths: DatasetPaths,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server = create_server(paths, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    print(f"Review UI: http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review UI.")
    finally:
        server.server_close()
