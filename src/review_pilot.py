"""Review selected recordings locally. Run python src/review_pilot.py 01F."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Lock
import webbrowser

DATA = Path(__file__).resolve().parents[1] / "data"
CHECKS = {
    "mouth_visible": "Mouth and chin visible",
    "image_clear": "Image clear and well lit",
    "audio_clear": "Speech clear",
    "sync_ok": "Audio and lips appear in sync",
    "transcript_matches": "Transcript matches speech",
    "speech_complete": "Speech complete",
}
FIELDS = ["speaker_id", "recording_id", "utterance_id", "camera_angle", "video_path",
          *CHECKS, "head_movement", "qc_status", "notes"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sentence(path):
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return " ".join(re.sub(r"^\s*\d+\s+\d+\s+", "", line).strip() for line in lines)


def make_server(speaker, data=DATA):
    folder = data / "pilot" / speaker
    raw = (data / "raw" / "pilot" / speaker).resolve()
    output = folder / "pilot_qc.csv"
    selected = read_csv(folder / "pilot_selection.csv")
    saved = read_csv(output) if output.exists() else []
    for review in saved:
        review.setdefault("head_movement", "")  # Earlier reviews were not rated for movement.
    reviews = {r["recording_id"]: r for r in saved}
    if len(reviews) != len(saved) or any(set(r) != set(FIELDS) for r in saved):
        raise ValueError("Unexpected QC columns or duplicate recording IDs. Check pilot_qc.csv.")
    videos, items = [], []
    ids = set()
    for row in selected:
        key = row["recording_id"]
        if row["speaker_id"] != speaker or key in ids:
            raise ValueError(f"Wrong speaker or duplicate recording: {key}")
        ids.add(key)
        video = (raw / row["video_path"]).resolve()
        transcript = (raw / row["transcript_path"]).resolve()
        if not video.is_relative_to(raw) or not transcript.is_relative_to(raw):
            raise ValueError("File outside speaker folder")
        if video.suffix.lower() != ".mp4" or not video.is_file():
            raise ValueError(f"Missing MP4: {video}")
        videos.append(video)
        items.append(dict(row, transcript=sentence(transcript)))
    if not items:
        raise ValueError("Empty pilot selection")
    page = Path(__file__).with_name("review_pilot.html").read_bytes()
    prefix = "/" + secrets.token_hex(16) + "/"
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, mime="text/plain", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == prefix:
                return self.reply(page, "text/html; charset=utf-8")
            if self.path == prefix + "items":
                with lock:
                    body = json.dumps(dict(items=items, checks=CHECKS, reviews=reviews))
                return self.reply(body.encode(), "application/json")
            match = re.fullmatch(prefix + r"video/(\d+)", self.path)
            if not match or int(match[1]) >= len(videos):
                return self.send_error(404)
            path = videos[int(match[1])]
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                span = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
                if not span:
                    return self.send_error(416)
                start, end = int(span[1]), min(end, int(span[2] or end))
                if start > end:
                    return self.send_error(416)
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            remaining = end - start + 1
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            try:
                with path.open("rb") as file:
                    file.seek(start)
                    while remaining:
                        chunk = file.read(min(remaining, 262144))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except ConnectionError:
                pass  # Seeking or switching videos cancels the previous request.

        def do_POST(self):
            if self.path != prefix + "save" or self.headers.get_content_type() != "application/json":
                return self.send_error(400)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 65536:
                    raise ValueError
                values = json.loads(self.rfile.read(length))
                item = next(r for r in items if r["recording_id"] == values["recording_id"])
                if any(values[k] not in ("Yes", "No", "Unsure") for k in CHECKS):
                    raise ValueError
                if values["head_movement"] not in ("", "None", "Mild", "Moderate", "Severe"):
                    raise ValueError
                if values["qc_status"] not in ("Pass", "Review", "Fail") or not isinstance(values["notes"], str):
                    raise ValueError
            except (ValueError, TypeError, KeyError, StopIteration):
                return self.reply(b"Invalid or incomplete review.", code=400)
            row = {k: item[k] if k in item else values[k] for k in FIELDS}
            with lock:
                updated = {**reviews, row["recording_id"]: row}
                tmp = output.with_suffix(".csv.tmp")
                try:
                    with tmp.open("w", newline="", encoding="utf-8") as file:
                        writer = csv.DictWriter(file, fieldnames=FIELDS)
                        writer.writeheader()
                        writer.writerows(updated.values())
                    tmp.replace(output)
                except OSError as error:
                    return self.reply(str(error).encode(), code=500)
                reviews.update(updated)
            self.reply(b"Saved")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    return server, f"http://127.0.0.1:{server.server_port}{prefix}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speaker")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.speaker):
        parser.error("Invalid speaker ID")
    try:
        server, url = make_server(args.speaker)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    with server:
        print(f"Open {url} in your browser. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
