"""A mobile-friendly web remote control: a small embedded HTTP server
serving one self-contained page with buttons mirroring the slideshow's
keyboard shortcuts (everything except help). Like the download link and
casting, this is a convenience for a trusted home LAN - reachable by any
device on the same network, never the internet, with no authentication
beyond that."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PySide6.QtCore import QObject, Signal

from .download_server import local_ip

ACTIONS = {"next", "prev", "pause", "rotate", "cast", "quit"}

PAGE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>Slideshow Remote</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; padding: 24px; min-height: 100vh; box-sizing: border-box;
    background: #000; color: #fff; font-family: -apple-system, system-ui, sans-serif;
    display: flex; flex-direction: column; gap: 16px;
  }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 8px; text-align: center; opacity: 0.8; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  button {
    font-size: 20px; padding: 22px 12px; border-radius: 12px; border: none;
    background: #222; color: #fff; font-weight: 600;
    -webkit-tap-highlight-color: transparent;
  }
  button:active { background: #3a3a3a; }
  button:disabled { opacity: 0.35; }
  button.pending { opacity: 0.5; }
  button.cmd-ok { background: #1f5c2e; }
  button.cmd-err { background: #7a1f1f; }
  .wide { grid-column: 1 / -1; }
  .danger { background: #4a1515; }
  .danger:active { background: #6a1e1e; }
  #status { text-align: center; font-size: 13px; opacity: 0.6; min-height: 16px; }
  #connDot { font-size: 12px; vertical-align: middle; transition: color 0.2s, opacity 0.2s; }
  #filterPanel { display: none; flex-direction: column; gap: 10px; }
  #filterPanel input {
    font-size: 16px; padding: 12px; border-radius: 8px; border: none;
    background: #222; color: #fff; width: 100%; box-sizing: border-box;
  }
  #filterPanel .row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
</style>
</head>
<body>
<h1>Photo Slideshow Remote <span id="connDot" style="opacity:0.4;">●</span></h1>
<div class="grid">
  <button class="wide" data-action="pause" id="pauseBtn">⏯ Pause / Resume</button>
  <button data-action="prev">⏮ Previous</button>
  <button data-action="next">⏭ Next</button>
  <button class="wide" data-action="rotate">↻ Rotate</button>
  <button class="wide" data-action="cast" id="castBtn">📺 Cast</button>
  <button class="wide" id="filterToggleBtn">🔎 Filter</button>
  <div id="filterPanel">
    <input id="filterInput" list="wordList" placeholder="Word(s), comma-separated…">
    <datalist id="wordList"></datalist>
    <div class="row">
      <button id="filterApplyBtn">Apply</button>
      <button id="filterClearBtn">Clear</button>
    </div>
  </div>
  <button class="wide danger" data-action="quit" id="quitBtn">⏻ Quit slideshow</button>
</div>
<div id="status"></div>
<script>
function setConnected(ok) {
  const dot = document.getElementById("connDot");
  dot.style.color = ok ? "#2ecc71" : "#e74c3c";
  dot.style.opacity = ok ? "0.4" : "1";
}

function flashButton(btn, cls) {
  if (!btn) return;
  btn.classList.remove("pending", "cmd-ok", "cmd-err");
  btn.classList.add(cls);
  if (cls !== "pending") setTimeout(() => btn.classList.remove(cls), 500);
}

// Every button press gets a definite outcome shown ON the button itself
// (pending -> green tick or red flash), not just silence until the next
// 3-second poll - and a network/server failure is now visibly different
// from "nothing happened yet" instead of being swallowed silently.
async function sendCommand(action, btn) {
  flashButton(btn, "pending");
  try {
    const res = await fetch("/cmd/" + action, { method: "POST" });
    if (res.ok) {
      applyState(await res.json());
      flashButton(btn, "cmd-ok");
      setConnected(true);
    } else {
      flashButton(btn, "cmd-err");
    }
  } catch (e) {
    flashButton(btn, "cmd-err");
    setConnected(false);
  }
}

async function sendFilter(word, btn) {
  flashButton(btn, "pending");
  try {
    const res = await fetch("/filter", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ word: word }),
    });
    if (res.ok) {
      applyState(await res.json());
      flashButton(btn, "cmd-ok");
      setConnected(true);
    } else {
      flashButton(btn, "cmd-err");
    }
  } catch (e) {
    flashButton(btn, "cmd-err");
    setConnected(false);
  }
}

async function loadWords() {
  try {
    const res = await fetch("/words");
    if (!res.ok) return;
    const { words } = await res.json();
    const list = document.getElementById("wordList");
    list.innerHTML = "";
    words.forEach((w) => {
      const opt = document.createElement("option");
      opt.value = w.display;
      list.appendChild(opt);
    });
  } catch (e) {}
}

document.getElementById("filterToggleBtn").addEventListener("click", () => {
  const panel = document.getElementById("filterPanel");
  panel.style.display = panel.style.display === "flex" ? "none" : "flex";
});
document.getElementById("filterApplyBtn").addEventListener("click", (e) => {
  sendFilter(document.getElementById("filterInput").value, e.currentTarget);
});
document.getElementById("filterClearBtn").addEventListener("click", (e) => {
  document.getElementById("filterInput").value = "";
  sendFilter("", e.currentTarget);
});

function applyState(state) {
  document.getElementById("pauseBtn").textContent = state.paused ? "▶ Resume" : "⏸ Pause";
  const castBtn = document.getElementById("castBtn");
  castBtn.disabled = !state.cast_available;
  castBtn.textContent = state.casting ? "📺 Stop casting" : "📺 Start casting";
  document.getElementById("status").textContent = state.active_filter
    ? `Filtered: ${state.active_filter} · ${state.active_filter_count} photos`
    : "";
}

async function pollStatus() {
  try {
    const res = await fetch("/status");
    if (res.ok) {
      applyState(await res.json());
      setConnected(true);
    } else {
      setConnected(false);
    }
  } catch (e) {
    setConnected(false);
  }
}

document.querySelectorAll("button[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const action = btn.dataset.action;
    if (action === "quit") {
      if (!confirm("Quit the slideshow app?")) return;
    }
    sendCommand(action, btn);
  });
});

pollStatus();
setInterval(pollStatus, 3000);
loadWords();
</script>
</body>
</html>
"""


class _Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler_cls, owner: "RemoteControlServer"):
        super().__init__(address, handler_cls)
        self.owner = owner


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(PAGE_HTML)
        elif self.path == "/status":
            self._send_json(self.server.owner.get_state())
        elif self.path == "/words":
            self._send_json({"words": self.server.owner.get_words()})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/cmd/"):
            action = self.path.removeprefix("/cmd/")
            if action in ACTIONS:
                self.server.owner.command.emit(action)
                self._send_json(self.server.owner.get_state())
                return
        elif self.path == "/filter":
            word = self._read_json_body().get("word")
            if word is not None and not isinstance(word, str):
                self.send_error(400)
                return
            self.server.owner.filter_selected.emit((word or "").strip())
            self._send_json(self.server.owner.get_state())
            return
        self.send_error(404)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    def _send_html(self, html: str):
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RemoteControlServer(QObject):
    command = Signal(str)  # one of ACTIONS
    filter_selected = Signal(str)  # a category word from /photos, or "" to clear

    def __init__(self, port: int):
        super().__init__()
        self._state = {
            "paused": False, "casting": False, "cast_available": False,
            "active_filter": None, "active_filter_count": None,
        }
        self._words: list[dict] = []
        self._lock = threading.Lock()
        self._httpd = _Server(("0.0.0.0", port), _Handler, owner=self)
        self.port = self._httpd.server_port  # actual bound port, may differ from `port` if 0 (OS-assigned)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._started = False

    def start(self):
        self._thread.start()
        self._started = True

    def stop(self):
        # shutdown() waits for serve_forever()'s loop to acknowledge the
        # stop request - which never happens, hanging forever, if that
        # loop was never started in the first place.
        if self._started:
            self._httpd.shutdown()
        self._httpd.server_close()

    def set_state(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def set_words(self, words: list[dict]):
        with self._lock:
            self._words = list(words)

    def get_words(self) -> list[dict]:
        with self._lock:
            return list(self._words)

    def build_url(self) -> str:
        return f"http://{local_ip()}:{self.port}/"
