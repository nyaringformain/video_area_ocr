#!/usr/bin/env python3
"""Tiny read-only HTTP dashboard for the remote OCR batch."""

import argparse
import json
import re
import socket
import subprocess
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parent
SHARDS = (
    ("shard 0", "video-ocr-shard-0.service", PROJECT_ROOT / "runs/production-shard-0/batch_manifest.json"),
    ("shard 1", "video-ocr-shard-1.service", PROJECT_ROOT / "runs/production-shard-1/batch_manifest.json"),
)


def command(*args: str) -> str:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception as error:
        return f"error: {error}"
    if result.returncode:
        return f"error: {result.stderr.strip() or f'exit {result.returncode}'}"
    return result.stdout.strip() or "(no output)"


def manifest_summary(path: Path) -> str:
    try:
        with path.open(encoding="utf-8") as file:
            manifest = json.load(file)
        total = int(manifest["total"])
        completed = int(manifest["completed"])
        percent = completed / total * 100 if total else 0.0
        summary = (
            f"progress={completed}/{total} ({percent:.1f}%) "
            f"succeeded={manifest['succeeded']} failed={manifest['failed']}"
        )
        if manifest.get("videos"):
            last = manifest["videos"][-1]
            summary += f"\nlast_completed={last['relative_path']} status={last['status']}"
        return summary
    except Exception as error:
        return f"manifest=error: {error}"


def worker_status(name: str, unit: str, manifest: Path) -> str:
    service = command(
        "systemctl",
        "--user",
        "show",
        unit,
        "-p",
        "ActiveState",
        "-p",
        "SubState",
        "-p",
        "MainPID",
        "-p",
        "NRestarts",
    )
    match = re.search(r"^MainPID=(\d+)$", service, re.MULTILINE)
    process = "not-running"
    if match and int(match.group(1)):
        process = command(
            "ps",
            "-p",
            match.group(1),
            "-o",
            "pid=,stat=,etime=,%cpu=,%mem=,rss=,cmd=",
        )
    latest = command(
        "journalctl",
        "--user",
        "-u",
        unit,
        "--grep=decoded=",
        "-n",
        "1",
        "--no-pager",
        "-o",
        "short-iso",
    )
    return f"[{name}]\n{service}\n{manifest_summary(manifest)}\nprocess={process}\nlatest={latest}"


def collect_status() -> str:
    sections = [
        f"host={socket.gethostname()}",
        f"time={datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "[system]",
        command("uptime"),
        "",
        "[memory]",
        command("free", "-h"),
        "",
        "[filesystems]",
        command("df", "-hT", "/", "/mnt/videos-nfs"),
        "",
        worker_status(*SHARDS[0]),
        "",
        worker_status(*SHARDS[1]),
        "",
        "[gpu]",
        command(
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader",
        ),
    ]
    return "\n".join(sections) + "\n"


PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OCR status</title><style>
:root{color-scheme:dark;font-family:ui-monospace,monospace;background:#0d1117;color:#e6edf3}
body{max-width:1100px;margin:0 auto;padding:20px}header{display:flex;justify-content:space-between;gap:12px;align-items:end}
h1{font:700 22px system-ui;margin:0}.muted{color:#8b949e}pre{white-space:pre-wrap;word-break:break-word;line-height:1.45;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:18px}
</style></head><body><header><div><h1>linux02 OCR status</h1><div class="muted">1초 자동 갱신</div></div><div id="updated" class="muted">연결 중…</div></header>
<pre id="status">불러오는 중…</pre><script>
let busy=false;async function refresh(){if(busy)return;busy=true;try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);document.getElementById('status').textContent=await r.text();document.getElementById('updated').textContent=new Date().toLocaleString()}catch(e){document.getElementById('status').textContent='상태 조회 실패: '+e}finally{busy=false}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/api/status":
            self.reply(collect_status().encode(), "text/plain; charset=utf-8")
        elif path == "/health":
            self.reply(b'{"ok":true}', "application/json")
        else:
            self.reply(b'{"error":"not found"}', "application/json", HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving OCR status on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
