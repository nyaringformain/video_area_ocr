from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path

from adaptive_ocr.server import create_server
from adaptive_ocr.storage import import_candidates, init_dataset
from tests.helpers import candidate, editable_label


class ReviewServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.paths = init_dataset(Path(self.temporary.name) / "corpus")
        import_candidates(self.paths, [candidate()])
        (self.paths.clips / "track-000.mp4").write_bytes(b"0123456789")
        self.server = create_server(self.paths, host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.port = self.server.server_address[1]

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        result = (
            response.status,
            {key.lower(): value for key, value in response.getheaders()},
            response.read(),
        )
        connection.close()
        return result

    def test_tracks_endpoint_and_label_save(self) -> None:
        status, _headers, body = self.request(
            "GET", "/api/tracks?reviewer=reviewer-a"
        )
        data = json.loads(body)

        self.assertEqual(status, 200)
        self.assertEqual(data["tracks"][0]["track_id"], "track-000")
        self.assertIsNone(data["tracks"][0]["label"])

        payload = {"reviewer": "reviewer-a", **editable_label()}
        status, _headers, body = self.request(
            "PUT",
            "/api/labels/track-000",
            body=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        revision = json.loads(body)

        self.assertEqual(status, 201)
        self.assertEqual(revision["reviewer"], "reviewer-a")

    def test_clip_endpoint_supports_byte_ranges(self) -> None:
        status, headers, body = self.request(
            "GET", "/clips/track-000.mp4", headers={"Range": "bytes=2-5"}
        )

        self.assertEqual(status, 206)
        self.assertEqual(headers["content-range"], "bytes 2-5/10")
        self.assertEqual(body, b"2345")

    def test_favicon_request_is_empty_success(self) -> None:
        status, headers, body = self.request("GET", "/favicon.ico")

        self.assertEqual(status, 204)
        self.assertEqual(headers["content-length"], "0")
        self.assertEqual(body, b"")


if __name__ == "__main__":
    unittest.main()
