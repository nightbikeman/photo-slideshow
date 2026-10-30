"""Standalone, independent photo-browsing web server. Unlike the kiosk's
embedded download/remote-control/chromecast servers, this one doesn't
mirror or control the kiosk at all - each browser that opens the page gets
its own auto-advancing, independently shuffled slideshow, tracked by a
session cookie. Meant to run as its own process (see ../web_main.py) so it
keeps working even when the kiosk app isn't running - trusted-LAN, no-auth,
same posture as the other embedded servers.

Supports a subset of the kiosk's keyboard shortcuts (left/right navigate,
space/p pause, r rotate, i photo info, h help, v face highlighting, f
category/place filter, l hill/protected-area filter) - not the ones that need a kiosk-only subsystem
this standalone process doesn't have any equivalent for (casting and the
"scan this to open the web viewer" QR don't mean anything from inside the
web viewer itself). Face highlighting and the category filter reuse the
same InferenceService/ClassifyService clients as the kiosk app (see
inference.py/classify.py) - both turn out to be Qt-independent under the
hood (plain threading.Thread + queue.Queue, Signal emission is a no-op
with nothing connected), so they work fine driven by this thread-per-
request HTTP server instead of Qt's event loop.

Every photo is rendered on request (decode + resize + JPEG-encode, see
image_render.render_captioned_image) rather than served as a static file,
so navigating cold is only as fast as that render - slow on a Raspberry Pi
over NFS with full-resolution phone photos. Two mitigations, both mirroring
fixes the kiosk app already has for the same problem:

- A small shared cache plus a background thread pool that renders the
  playlist's `peek_next()` entry as soon as any navigation response is
  sent (see app.py's `_preload`/`_pixmap_cache`), so by the time a session
  actually asks for that photo it's usually already done.
- If `resize_host` is configured, the render itself is offloaded to that
  LAN box (see resize_client.py/resize_service.py) instead of running
  locally - lets a beefier machine with fast local disk access to the
  same library do the decode/resize/encode work instead of a
  Raspberry Pi over NFS."""

from __future__ import annotations

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .classify import ClassifyService
from .geocode import cache_key
from .image_render import _EXIF_ORIENTATION_ROTATION, render_captioned_image, render_error_placeholder
from .indexer import (
    PhotoEntry,
    Playlist,
    build_relative_index,
    format_date,
    read_exif_dump,
    read_video_metadata_dump,
)
from .inference import InferenceService
from .places import PlacesService, describe_place, format_place, place_labels
from .prefs import format_partial_date
from .prefs_client import PrefsClient
from .resize_client import ResizeClient, build_identity_relative_path_map

SESSION_COOKIE_NAME = "photoviewer_session"
IMAGE_CACHE_SIZE = 16  # rendered (path, rotation) -> JPEG bytes; shared across all sessions
PRELOAD_WORKERS = 2
SESSION_TTL_SECONDS = 6 * 3600  # an idle session (e.g. a closed browser tab) is dropped after this long

PAGE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Photo Viewer</title>
<style>
  :root { color-scheme: dark; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #000; font-family: -apple-system, system-ui, sans-serif;
  }
  #stage { position: fixed; inset: 0; background: #000; touch-action: manipulation; }
  #stage img {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: contain; opacity: 0; transition: opacity __FADE_MS__ms ease-in-out;
  }
  #stage img.visible { opacity: 1; }
  #bottomBar {
    position: fixed; left: 0; right: 0; bottom: 0; z-index: 5;
    display: flex; flex-direction: column;
    padding-bottom: env(safe-area-inset-bottom);
  }
  #caption {
    padding: 14px calc(20px + env(safe-area-inset-right)) 14px calc(20px + env(safe-area-inset-left));
    background: rgba(0, 0, 0, 0.55); color: #fff; font-size: 15px; min-height: 1.2em;
    white-space: pre-line;  /* a description (see _build_caption) goes on its own line */
  }
  /* Touch-only control bar - a mouse/keyboard visitor never needs it (all
     of it duplicates keyboard shortcuts), so it starts hidden and only a
     tap on the photo (see toggleControlBar in the script below) reveals
     it; it auto-hides again after a few seconds of inactivity. */
  #controlBar {
    padding: 10px calc(10px + env(safe-area-inset-right)) 6px calc(10px + env(safe-area-inset-left));
    display: flex; flex-direction: column; gap: 8px; align-items: center;
    background: linear-gradient(to top, rgba(0, 0, 0, 0.55), rgba(0, 0, 0, 0));
    opacity: 0; max-height: 0; overflow: hidden; pointer-events: none;
    transition: opacity 0.2s ease-in-out;
  }
  #controlBar.visible { opacity: 1; max-height: 200px; pointer-events: auto; }
  .cbRow { display: flex; gap: 10px; }
  .cbBtn {
    width: 48px; height: 48px; border-radius: 50%; border: none;
    background: rgba(255, 255, 255, 0.15); color: #fff; font-size: 20px;
    display: flex; align-items: center; justify-content: center;
    -webkit-tap-highlight-color: transparent;
  }
  .cbBtn:active { background: rgba(255, 255, 255, 0.35); }
  #pauseBadge, #faceStatus, #filterBadge {
    position: fixed; padding: 6px 12px; border-radius: 4px;
    background: rgba(0, 0, 0, 0.6); color: #fff; font-size: 13px; display: none;
  }
  #pauseBadge.visible, #faceStatus.visible, #filterBadge.visible { display: block; }
  #pauseBadge { top: calc(14px + env(safe-area-inset-top)); left: calc(14px + env(safe-area-inset-left)); }
  #faceStatus { top: calc(14px + env(safe-area-inset-top)); right: calc(14px + env(safe-area-inset-right)); }
  #filterBadge {
    top: calc(52px + env(safe-area-inset-top)); right: calc(14px + env(safe-area-inset-right));
    max-width: 60%; text-align: right;
  }
  #infoPanel, #helpPanel, #filterPanel {
    position: fixed;
    inset: calc(24px + env(safe-area-inset-top)) calc(24px + env(safe-area-inset-right))
           calc(24px + env(safe-area-inset-bottom)) calc(24px + env(safe-area-inset-left));
    padding: 20px; overflow: auto; border-radius: 6px;
    background: rgba(0, 0, 0, 0.85); color: #fff; display: none;
  }
  #infoPanel.visible, #helpPanel.visible { display: block; }
  #filterPanel.visible { display: flex; flex-direction: column; }
  /* position: fixed (not absolute/sticky) so the close button stays put
     relative to the viewport regardless of the panel's own scroll position -
     the panel it belongs to is always the topmost one open. */
  .panelClose {
    position: fixed;
    top: calc(24px + 8px + env(safe-area-inset-top)); right: calc(24px + 8px + env(safe-area-inset-right));
    width: 36px; height: 36px; border-radius: 50%; border: none;
    background: rgba(255, 255, 255, 0.15); color: #fff; font-size: 20px; line-height: 1;
    display: flex; align-items: center; justify-content: center;
    -webkit-tap-highlight-color: transparent; z-index: 1;
  }
  .panelClose:active { background: rgba(255, 255, 255, 0.35); }
  #infoText {
    font-family: ui-monospace, monospace; font-size: 13px;
    white-space: pre-wrap; word-break: break-word;
  }
  #helpPanel, #filterPanel { font-size: 15px; }
  #helpPanel h2, #filterPanel h2 { margin-top: 0; padding-right: 44px; }
  #helpPanel ul { padding-left: 20px; }
  #helpPanel kbd {
    background: rgba(255, 255, 255, 0.15); padding: 2px 6px; border-radius: 3px;
    font-family: ui-monospace, monospace;
  }
  #filterList { overflow: auto; flex: 1 1 auto; min-height: 0; }
  #filterHint { flex: none; margin-top: 10px; opacity: 0.7; font-size: 12px; }
  /* padding alone (not a fixed height) keeps this comfortably above the
     ~44px minimum touch target size regardless of font metrics. */
  .filterRow { padding: 13px 10px; border-radius: 3px; cursor: pointer; }
  .filterRow.current { background: #3a6ea5; }
  @media (max-width: 600px) {
    #infoText { font-size: 15px; }
  }
  #faceOverlay { position: fixed; inset: 0; pointer-events: none; }
  .faceBox { position: absolute; border: 2px solid #999; box-sizing: border-box; }
  .faceBox.named { border-color: #ffe14d; }
  .faceLabel {
    position: absolute; background: rgba(0, 0, 0, 0.75); color: #fff; font-size: 12px;
    padding: 2px 6px; border-radius: 2px; white-space: nowrap;
  }
</style>
</head>
<body>
<div id="stage">
  <img id="imgA" alt="">
  <img id="imgB" alt="">
</div>
<div id="faceOverlay"></div>
<div id="bottomBar">
  <div id="controlBar">
    <div class="cbRow">
      <button class="cbBtn" id="cbPrev" aria-label="Previous">⏮</button>
      <button class="cbBtn" id="cbPause" aria-label="Pause">⏸</button>
      <button class="cbBtn" id="cbNext" aria-label="Next">⏭</button>
    </div>
    <div class="cbRow">
      <button class="cbBtn" id="cbRotate" aria-label="Rotate">↻</button>
      <button class="cbBtn" id="cbInfo" aria-label="Info">ℹ️</button>
      <button class="cbBtn" id="cbFaces" aria-label="Faces">🙂</button>
      <button class="cbBtn" id="cbFilter" aria-label="Filter">🔎</button>
      <button class="cbBtn" id="cbPlaces" aria-label="Filter by hill or area">🏔️</button>
      <button class="cbBtn" id="cbHelp" aria-label="Help">❓</button>
    </div>
  </div>
  <div id="caption"></div>
</div>
<div id="pauseBadge">Paused</div>
<div id="faceStatus"></div>
<div id="filterBadge"></div>
<div id="infoPanel">
  <button class="panelClose" data-close="info" aria-label="Close">×</button>
  <pre id="infoText"></pre>
</div>
<div id="helpPanel">
  <button class="panelClose" data-close="help" aria-label="Close">×</button>
  <h2>Keyboard shortcuts</h2>
  <ul>
    <li><kbd>&larr;</kbd> / <kbd>&rarr;</kbd> - previous / next photo</li>
    <li><kbd>Space</kbd> / <kbd>P</kbd> - pause / resume</li>
    <li><kbd>R</kbd> - rotate photo</li>
    <li><kbd>I</kbd> - photo info</li>
    <li><kbd>V</kbd> - highlight faces</li>
    <li><kbd>F</kbd> - filter by category/place</li>
    <li><kbd>L</kbd> - filter by hill / national park or other protected area</li>
    <li><kbd>H</kbd> - this help</li>
  </ul>
  <h2>Touch gestures</h2>
  <ul>
    <li>Swipe left / right - next / previous photo</li>
    <li>Tap the photo - show / hide the control bar</li>
    <li>Control bar - pause, rotate, info, faces, filter, hills/areas</li>
  </ul>
</div>
<div id="filterPanel">
  <button class="panelClose" data-close="filter" aria-label="Close">×</button>
  <h2 id="filterHeading">Filter by category or place</h2>
  <div id="filterList"></div>
  <div id="filterHint">&uarr;/&darr; move &middot; Space toggle &middot; Enter apply &middot; F/L close</div>
</div>
<script>
const INTERVAL_MS = __INTERVAL_MS__;
const imgs = [document.getElementById("imgA"), document.getElementById("imgB")];
let front = 0;
let timer = null;
let userPaused = false;
let infoVisible = false;
let helpVisible = false;
let facesVisible = false;
let facePollTimer = null;
let filterPanelVisible = false;
let filterScope = "all"; // "all" for F, "places" for L - which list the shared panel shows
let filterOptions = [];
let filterCursor = 0;
let filterSelected = new Set();
let filterCategoryPollTimer = null;
let filterBadgeTimer = null;
let currentActiveFilter = null;

function timerShouldRun() {
  return !userPaused && !infoVisible && !helpVisible && !facesVisible && !filterPanelVisible;
}

// Mirrors the kiosk app's _update_timer_state: (re)starts the countdown if
// nothing is holding it back (paused, or an overlay open), else stops it.
function updateTimerState() {
  clearInterval(timer);
  timer = timerShouldRun() ? setInterval(() => step("/api/next"), INTERVAL_MS) : null;
}

function renderState(state) {
  const back = imgs[1 - front];
  back.onload = () => {
    imgs[front].classList.remove("visible");
    back.classList.add("visible");
    front = 1 - front;
    document.getElementById("caption").textContent = state.caption;
    if (infoVisible) fetchInfo();
    if (facesVisible) {
      document.getElementById("faceOverlay").innerHTML = "";
      fetchFaces();
    }
  };
  back.src = "/photo/" + state.id + ".jpg?rot=" + state.rotation;
  currentActiveFilter = state.active_filter;
  updateFilterBadge(currentActiveFilter);
}

function step(url) {
  fetch(url, { credentials: "same-origin" })
    .then((res) => res.json())
    .then(renderState)
    .catch(() => {});
}

function togglePause() {
  userPaused = !userPaused;
  document.getElementById("pauseBadge").classList.toggle("visible", userPaused);
  document.getElementById("cbPause").textContent = userPaused ? "▶" : "⏸";
  updateTimerState();
  resetControlsTimer();
}

function fetchInfo() {
  const panel = document.getElementById("infoText");
  fetch("/api/info", { credentials: "same-origin" })
    .then((res) => res.json())
    .then((data) => { panel.textContent = data.lines.join("\\n"); })
    .catch(() => { panel.textContent = "Failed to load photo info."; });
}

function toggleInfo() {
  infoVisible = !infoVisible;
  document.getElementById("infoPanel").classList.toggle("visible", infoVisible);
  if (infoVisible) {
    document.getElementById("infoText").textContent = "Loading…";
    fetchInfo();
  }
  updateTimerState();
  resetControlsTimer();
}

function toggleHelp() {
  helpVisible = !helpVisible;
  document.getElementById("helpPanel").classList.toggle("visible", helpVisible);
  updateTimerState();
  resetControlsTimer();
}

// -- face highlighting ('v') -------------------------------------------

function showFaceStatus(data) {
  const badge = document.getElementById("faceStatus");
  badge.classList.add("visible");
  if (data.status === "ok") {
    badge.textContent = data.faces.length ? `Faces: ${data.faces.length} found` : "Faces: none found";
  } else if (data.status === "loading") {
    badge.textContent = "Faces: loading…";
  } else {
    badge.textContent = data.message || "Faces: unavailable";
  }
}

function renderFaceBoxes(data) {
  const overlay = document.getElementById("faceOverlay");
  overlay.innerHTML = "";
  if (data.status !== "ok" || !data.faces || !data.faces.length) return;
  const stage = document.getElementById("stage");
  const cw = stage.clientWidth, ch = stage.clientHeight;
  const w = data.width, h = data.height;
  if (!w || !h || !cw || !ch) return;
  const rotation = data.rotation;
  const rw = (rotation === 90 || rotation === 270) ? h : w;
  const rh = (rotation === 90 || rotation === 270) ? w : h;
  const scale = Math.min(cw / rw, ch / rh);
  const offX = (cw - rw * scale) / 2;
  const offY = (ch - rh * scale) / 2;

  function rotatePoint(x, y) {
    if (rotation === 90) return [h - y, x];
    if (rotation === 180) return [w - x, h - y];
    if (rotation === 270) return [y, w - x];
    return [x, y];
  }

  data.faces.forEach((face) => {
    const box = face.box;
    if (!box) return;
    const p1 = rotatePoint(box[0], box[1]);
    const p2 = rotatePoint(box[2], box[3]);
    const rx1 = Math.min(p1[0], p2[0]) * scale + offX;
    const rx2 = Math.max(p1[0], p2[0]) * scale + offX;
    const ry1 = Math.min(p1[1], p2[1]) * scale + offY;
    const ry2 = Math.max(p1[1], p2[1]) * scale + offY;

    const box_div = document.createElement("div");
    box_div.className = "faceBox" + (face.name ? " named" : "");
    box_div.style.left = rx1 + "px";
    box_div.style.top = ry1 + "px";
    box_div.style.width = (rx2 - rx1) + "px";
    box_div.style.height = (ry2 - ry1) + "px";
    overlay.appendChild(box_div);

    const label = document.createElement("div");
    label.className = "faceLabel";
    label.textContent = `${face.name || "Unknown"} ${Math.round((face.confidence || 0) * 100)}%`;
    overlay.appendChild(label);
    // Measured after appending (unpositioned) so its real size is known -
    // matches the kiosk app's _clamp_label_position: sits just above the
    // box by default, but stays fully inside the viewport instead of
    // getting clipped off the top/right/left edges.
    const lw = label.offsetWidth, lh = label.offsetHeight;
    let left = rx1, top = ry1 - lh;
    if (top < 0) top = ry1;
    if (left + lw > cw) left = cw - lw;
    if (left < 0) left = 0;
    label.style.left = left + "px";
    label.style.top = top + "px";
  });
}

function fetchFaces() {
  fetch("/api/faces", { credentials: "same-origin" })
    .then((res) => res.json())
    .then((data) => {
      if (!facesVisible) return; // toggled off while this was in flight
      showFaceStatus(data);
      renderFaceBoxes(data);
      if (data.status === "loading") {
        facePollTimer = setTimeout(fetchFaces, 700);
      }
    })
    .catch(() => {});
}

function toggleFaces() {
  facesVisible = !facesVisible;
  if (facePollTimer) {
    clearTimeout(facePollTimer);
    facePollTimer = null;
  }
  if (facesVisible) {
    fetchFaces();
  } else {
    document.getElementById("faceOverlay").innerHTML = "";
    document.getElementById("faceStatus").classList.remove("visible");
  }
  updateTimerState();
  resetControlsTimer();
}

// -- category/place filter ('f') ----------------------------------------

function optionKey(opt) {
  return opt.label + "|" + opt.kind;
}

function showFilterStatus(text) {
  if (filterBadgeTimer) {
    clearTimeout(filterBadgeTimer);
    filterBadgeTimer = null;
  }
  const badge = document.getElementById("filterBadge");
  badge.textContent = text;
  badge.classList.add("visible");
}

function flashFilterBadge(text) {
  showFilterStatus(text);
  filterBadgeTimer = setTimeout(() => {
    filterBadgeTimer = null;
    updateFilterBadge(currentActiveFilter);
  }, 3000);
}

function updateFilterBadge(activeFilter) {
  if (filterBadgeTimer) {
    clearTimeout(filterBadgeTimer);
    filterBadgeTimer = null;
  }
  const badge = document.getElementById("filterBadge");
  if (!activeFilter) {
    badge.classList.remove("visible");
    return;
  }
  badge.textContent = `Filtered: ${activeFilter.names} · ${activeFilter.count} photos (f/l to change)`;
  badge.classList.add("visible");
}

function renderFilterPanel() {
  const list = document.getElementById("filterList");
  list.innerHTML = "";

  const allRow = document.createElement("div");
  allRow.className = "filterRow" + (filterCursor === 0 ? " current" : "");
  allRow.textContent = "All photos (clear selection)";
  allRow.addEventListener("click", () => { filterCursor = 0; applyFilterSelection(); });
  list.appendChild(allRow);

  filterOptions.forEach((opt, i) => {
    const row = document.createElement("div");
    row.className = "filterRow" + (filterCursor === i + 1 ? " current" : "");
    const checked = filterSelected.has(optionKey(opt)) ? "☑" : "☐";
    row.textContent = `${checked} ${opt.display}  (${opt.count})`;
    row.addEventListener("click", () => toggleFilterCheck(i + 1));
    list.appendChild(row);
  });

  const current = list.children[filterCursor];
  if (current) current.scrollIntoView({ block: "nearest" });
}

function moveFilterCursor(delta) {
  filterCursor = Math.max(0, Math.min(filterCursor + delta, filterOptions.length));
  renderFilterPanel();
}

function toggleFilterCheck(cursor) {
  if (cursor === 0) {
    filterSelected.clear();
  } else {
    const key = optionKey(filterOptions[cursor - 1]);
    if (filterSelected.has(key)) filterSelected.delete(key); else filterSelected.add(key);
  }
  filterCursor = cursor;
  renderFilterPanel();
}

function loadFilterCategories() {
  fetch(`/api/filter/categories?scope=${filterScope}`, { credentials: "same-origin" })
    .then((res) => res.json())
    .then((data) => {
      if (!filterPanelVisible) return; // closed while this was in flight
      if (data.status === "unavailable") {
        closeFilterPanel();
        flashFilterBadge(data.message);
        return;
      }
      if (data.status === "loading") {
        filterCategoryPollTimer = setTimeout(loadFilterCategories, 700);
        return;
      }
      filterOptions = data.suggestions;
      filterCursor = Math.min(filterCursor, filterOptions.length);
      renderFilterPanel();
      if (data.message) {
        const note = document.createElement("div");
        note.style.opacity = "0.6";
        note.textContent = data.message;
        document.getElementById("filterList").appendChild(note);
      }
    })
    .catch(() => {});
}

function toggleFilterPanel(scope) {
  if (filterPanelVisible) {
    closeFilterPanel();
    return;
  }
  filterScope = scope;
  document.getElementById("filterHeading").textContent =
    scope === "places" ? "Filter by hill or area" : "Filter by category or place";
  filterPanelVisible = true;
  filterCursor = 0;
  document.getElementById("filterList").textContent = "Loading…";
  document.getElementById("filterPanel").classList.add("visible");
  updateTimerState();
  resetControlsTimer();
  loadFilterCategories();
}

function closeFilterPanel() {
  filterPanelVisible = false;
  if (filterCategoryPollTimer) {
    clearTimeout(filterCategoryPollTimer);
    filterCategoryPollTimer = null;
  }
  document.getElementById("filterPanel").classList.remove("visible");
  updateTimerState();
  resetControlsTimer();
}

function applyFilterSelection() {
  let chosen;
  if (filterCursor === 0) {
    chosen = [];
  } else if (filterSelected.size) {
    chosen = filterOptions.filter((opt) => filterSelected.has(optionKey(opt)));
  } else {
    chosen = [filterOptions[filterCursor - 1]];
  }
  filterSelected.clear();
  closeFilterPanel();
  submitFilter(chosen);
}

function finishFilterResult(data) {
  if (data.status === "error") {
    flashFilterBadge(data.message);
    return;
  }
  if (data.entry) {
    renderState(data.entry);
  } else {
    updateFilterBadge(data.active_filter);
  }
}

function pollFilterStatus(names) {
  fetch("/api/filter/status", { credentials: "same-origin" })
    .then((res) => res.json())
    .then((data) => {
      if (data.status === "loading") {
        setTimeout(() => pollFilterStatus(names), 700);
        return;
      }
      finishFilterResult(data);
    })
    .catch(() => {});
}

function submitFilter(selections) {
  const names = selections.map((s) => s.display).join(", ");
  fetch("/api/filter", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ selections }),
  })
    .then((res) => res.json())
    .then((data) => {
      if (data.status === "loading") {
        showFilterStatus(`Loading “${names}”…`);
        setTimeout(() => pollFilterStatus(names), 700);
        return;
      }
      finishFilterResult(data);
    })
    .catch(() => {});
}

// -- touch (mobile) ------------------------------------------------------
//
// Entirely additive: every button/gesture below just calls the same
// functions the keyboard handler already calls, so desktop keyboard/mouse
// behavior is untouched. The control bar starts hidden and is irrelevant
// to a keyboard user (resetControlsTimer no-ops while it's not visible).

let controlBarVisible = false;
let controlBarHideTimer = null;

function showControlBar() {
  controlBarVisible = true;
  document.getElementById("controlBar").classList.add("visible");
  resetControlsTimer();
}

function hideControlBar() {
  controlBarVisible = false;
  document.getElementById("controlBar").classList.remove("visible");
  if (controlBarHideTimer) {
    clearTimeout(controlBarHideTimer);
    controlBarHideTimer = null;
  }
}

function toggleControlBar() {
  if (controlBarVisible) hideControlBar(); else showControlBar();
}

// Re-arms the auto-hide timer on every control-bar interaction; keeps the
// bar up for as long as a panel it opened stays open, same idea as
// timerShouldRun() above for the slideshow's own advance timer.
function resetControlsTimer() {
  if (controlBarHideTimer) {
    clearTimeout(controlBarHideTimer);
    controlBarHideTimer = null;
  }
  if (!controlBarVisible || infoVisible || helpVisible || filterPanelVisible) return;
  controlBarHideTimer = setTimeout(hideControlBar, 4000);
}

const SWIPE_THRESHOLD_PX = 50;
const TAP_MAX_MOVEMENT_PX = 10;
const TAP_MAX_DURATION_MS = 400;
let touchStartX = null, touchStartY = null, touchStartTime = 0;

const stageEl = document.getElementById("stage");

stageEl.addEventListener("touchstart", (e) => {
  if (e.touches.length !== 1) return;
  touchStartX = e.touches[0].clientX;
  touchStartY = e.touches[0].clientY;
  touchStartTime = Date.now();
}, { passive: true });

stageEl.addEventListener("touchend", (e) => {
  if (touchStartX === null) return;
  const touch = e.changedTouches[0];
  const dx = touch.clientX - touchStartX;
  const dy = touch.clientY - touchStartY;
  const duration = Date.now() - touchStartTime;
  touchStartX = null;

  if (Math.abs(dx) > SWIPE_THRESHOLD_PX && Math.abs(dx) > Math.abs(dy)) {
    step(dx < 0 ? "/api/next" : "/api/prev");
    updateTimerState();
    return;
  }
  if (Math.abs(dx) < TAP_MAX_MOVEMENT_PX && Math.abs(dy) < TAP_MAX_MOVEMENT_PX && duration < TAP_MAX_DURATION_MS) {
    toggleControlBar();
  }
});

document.getElementById("cbPrev").addEventListener("click", () => {
  step("/api/prev");
  updateTimerState();
  resetControlsTimer();
});
document.getElementById("cbNext").addEventListener("click", () => {
  step("/api/next");
  updateTimerState();
  resetControlsTimer();
});
document.getElementById("cbPause").addEventListener("click", togglePause);
document.getElementById("cbRotate").addEventListener("click", () => {
  step("/api/rotate");
  resetControlsTimer();
});
document.getElementById("cbInfo").addEventListener("click", toggleInfo);
document.getElementById("cbFaces").addEventListener("click", toggleFaces);
document.getElementById("cbFilter").addEventListener("click", () => toggleFilterPanel("all"));
document.getElementById("cbPlaces").addEventListener("click", () => toggleFilterPanel("places"));
document.getElementById("cbHelp").addEventListener("click", toggleHelp);

document.querySelectorAll(".panelClose").forEach((btn) => {
  btn.addEventListener("click", () => {
    switch (btn.dataset.close) {
      case "info": toggleInfo(); break;
      case "help": toggleHelp(); break;
      case "filter": closeFilterPanel(); break;
    }
  });
});

document.addEventListener("keydown", (e) => {
  if (filterPanelVisible) {
    switch (e.key) {
      case "ArrowUp":
        moveFilterCursor(-1);
        break;
      case "ArrowDown":
        moveFilterCursor(1);
        break;
      case " ":
        toggleFilterCheck(filterCursor);
        break;
      case "Enter":
        applyFilterSelection();
        break;
      case "f":
      case "F":
      case "l":
      case "L":
        closeFilterPanel();
        break;
      default:
        return;
    }
    e.preventDefault();
    return;
  }

  switch (e.key) {
    case "ArrowRight":
      step("/api/next");
      updateTimerState();
      break;
    case "ArrowLeft":
      step("/api/prev");
      updateTimerState();
      break;
    case " ":
    case "p":
    case "P":
      togglePause();
      break;
    case "r":
    case "R":
      step("/api/rotate");
      break;
    case "i":
    case "I":
      toggleInfo();
      break;
    case "v":
    case "V":
      toggleFaces();
      break;
    case "f":
    case "F":
      toggleFilterPanel("all");
      break;
    case "l":
    case "L":
      toggleFilterPanel("places");
      break;
    case "h":
    case "H":
      toggleHelp();
      break;
    default:
      return;
  }
  e.preventDefault();
});

step("/api/next");
updateTimerState();
</script>
</body>
</html>
"""


def _build_caption(entry: PhotoEntry, server: "_Server") -> str:
    caption = "  ·  ".join(p for p in (server.caption_place_for(entry), server.date_for(entry)) if p)
    description = server.description_by_path.get(entry.path)
    if description:
        caption = f"{caption}\n{description}" if caption else description
    return caption


def _get_metadata_dump(entry: PhotoEntry, resize_client: "ResizeClient | None") -> list[tuple[str, str]]:
    """EXIF tags (photos) or container/stream metadata (videos) - tries the
    resize service first when configured (it may have fast local disk
    access to a file this machine can only reach slowly, e.g. over NFS),
    falling back to reading the file directly on any failure, same posture
    as rendering (see _Server.render_photo)."""
    if resize_client is not None:
        try:
            if entry.is_video:
                return resize_client.get_video_metadata(entry)
            return resize_client.get_exif(entry)
        except Exception:
            pass
    return read_video_metadata_dump(entry.path) if entry.is_video else read_exif_dump(entry.path)


def _build_info_lines(entry: PhotoEntry, server: "_Server") -> list[str]:
    """Trimmed version of the kiosk app's EXIF overlay: same file/GPS/EXIF
    details, minus the inference (scene/object/face) lines, since this
    standalone process has no inference service configured."""
    lines = [
        f"File: {entry.path}",
        f"Dimensions: {entry.width} x {entry.height}" if entry.width else "Dimensions: unknown",
        f"Taken: {entry.taken_dt.isoformat() if entry.taken_dt else 'unknown'}"
        + (" (guessed from file date, not EXIF/Takeout/QuickTime)" if entry.date_is_guess else ""),
    ]
    entered_date = server.date_by_path.get(entry.path)
    if entered_date:
        lines.append(f"Date entered: {format_partial_date(entered_date)} ({entered_date})")
    if entry.lat is not None and entry.lon is not None:
        lines.append(f"GPS: {entry.lat:.6f}, {entry.lon:.6f}")
    else:
        lines.append("GPS: none")
    location = server.location_by_path.get(entry.path)
    place = location or server.place_for(entry)
    if place:
        lines.append(f"Location: {place}" + (" (entered manually)" if location else ""))
    if server.places is not None and entry.lat is not None and entry.lon is not None:
        described = describe_place(server.places.cached(entry.lat, entry.lon))
        if described:
            lines.append(f"Place: {described}")
    description = server.description_by_path.get(entry.path)
    if description:
        lines.append(f"Description: {description}")
    if entry.is_video:
        lines.append("Video: still frame shown, EXIF not applicable - see video metadata below")

    lines.append("")
    lines.append("Video metadata:" if entry.is_video else "EXIF tags:")
    exif_rows = _get_metadata_dump(entry, server.resize_client)
    if exif_rows:
        lines.extend(f"  {name}: {value}" for name, value in sorted(exif_rows))
    else:
        lines.append("  (none found)")
    return lines


def _location_suggestions(server: "_Server") -> list[dict]:
    """Location filter options - unlike the kiosk app's live-resolving
    Geocoder, this process's geocode_cache is a fixed snapshot loaded once
    at startup, so (unlike the kiosk's organically-growing list) this is
    just whatever was already resolved by the time the process started
    (plus any location entered manually via the kiosk's 'e' key)."""
    counts: dict[str, int] = {}
    for entry in server.entries:
        place = server.place_for(entry)
        if place:
            counts[place] = counts.get(place, 0) + 1
    return [{"label": name, "kind": "location", "count": count, "display": name} for name, count in counts.items()]


def _location_matches(server: "_Server", label: str) -> set[str]:
    return {e.path for e in server.entries if server.place_for(e) == label}


def _place_suggestions(server: "_Server") -> list[dict]:
    """Hill/protected-area filter options ('L') from whatever the places
    service has resolved so far - areas first (fewer, broader), then hills,
    each alphabetical, matching the kiosk's 'l' picker."""
    counts: dict[tuple[str, str], int] = {}
    for entry in server.entries:
        if entry.lat is None or entry.lon is None:
            continue
        for label_kind in place_labels(server.places.cached(entry.lat, entry.lon)):
            counts[label_kind] = counts.get(label_kind, 0) + 1
    suggestions = [
        {"label": label, "kind": kind, "count": count, "display": f"{label} ({kind})"}
        for (label, kind), count in counts.items()
    ]
    suggestions.sort(key=lambda s: (s["kind"] != "area", s["label"].casefold()))
    return suggestions


def _place_matches(server: "_Server", label: str, kind: str) -> set[str]:
    return {
        e.path for e in server.entries
        if e.lat is not None and e.lon is not None
        and (label, kind) in place_labels(server.places.cached(e.lat, e.lon))
    }


def _relative_paths_to_entry_paths(server: "_Server", relative_paths) -> set[str]:
    return {
        server.entries_by_relative_path[p].path
        for p in relative_paths
        if p in server.entries_by_relative_path
    }


def _active_filter_state(session: "_Session") -> dict | None:
    if session.active_filter is None:
        return None
    names = ", ".join(s.get("display") or s.get("label") for s in session.active_filter)
    return {"names": names, "count": session.active_filter_count}


class _Session:
    __slots__ = (
        "playlist",
        "history",
        "hist_pos",
        "active_filter",
        "active_filter_count",
        "pending_filter_selections",
        "pending_filter_labels",
        "pending_filter_paths",
        "last_seen",
    )

    def __init__(self, playlist: Playlist):
        self.playlist = playlist
        self.history: list[PhotoEntry] = []
        self.hist_pos = -1
        self.active_filter: list[dict] | None = None
        self.active_filter_count: int | None = None
        self.pending_filter_selections: list[dict] | None = None
        self.pending_filter_labels: set[str] = set()
        self.pending_filter_paths: set[str] = set()
        self.last_seen = time.monotonic()

    def current(self) -> PhotoEntry | None:
        return self.history[self.hist_pos] if self.hist_pos >= 0 else None

    def go_next(self) -> PhotoEntry:
        if self.hist_pos < len(self.history) - 1:
            self.hist_pos += 1
        else:
            self.history.append(self.playlist.next())
            self.hist_pos = len(self.history) - 1
        return self.history[self.hist_pos]

    def go_prev(self) -> PhotoEntry:
        if self.hist_pos > 0:
            self.hist_pos -= 1
        return self.history[self.hist_pos]


class _Server(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        handler_cls,
        entries: list[PhotoEntry],
        geocode_cache: dict[str, str],
        interval_ms: int,
        fade_ms: int,
        photo_root: Path | None = None,
        inference: InferenceService | None = None,
        classify: ClassifyService | None = None,
        places: PlacesService | None = None,
        resize_host: str | None = None,
        resize_port: int = 8424,
        rotation_by_path: dict[str, int] | None = None,
        prefs_client: PrefsClient | None = None,
        location_by_path: dict[str, str] | None = None,
        description_by_path: dict[str, str] | None = None,
        date_by_path: dict[str, str] | None = None,
    ):
        super().__init__(address, handler_cls)
        self.entries = entries
        self.entry_id_by_path = {entry.path: i for i, entry in enumerate(entries)}
        self.entries_by_relative_path = build_relative_index(entries, photo_root)
        self.geocode_cache = geocode_cache
        self.interval_ms = interval_ms
        self.fade_ms = fade_ms
        self.inference = inference
        self.classify = classify
        self.places = places
        self.has_locations = any(e.lat is not None and e.lon is not None for e in entries)
        # Shared across every session, not per-visitor - a photo's rotation
        # is its own property, not a viewing session's (matches the kiosk
        # app). Seeded once at startup (see web_main.py) from either the
        # prefs service or the local cache file it falls back to.
        self.rotation_by_path: dict[str, int] = dict(rotation_by_path or {})
        # Read-only here - set from the kiosk app's 'e' key, and only picked
        # up by this process on its next restart, same as `hidden`.
        self.location_by_path: dict[str, str] = dict(location_by_path or {})
        self.description_by_path: dict[str, str] = dict(description_by_path or {})
        self.date_by_path: dict[str, str] = dict(date_by_path or {})
        self.prefs_client = prefs_client
        self.sessions: dict[str, _Session] = {}
        self.lock = threading.Lock()
        self._image_cache: dict[tuple[str, int], bytes] = {}
        self._image_cache_lock = threading.Lock()
        self._preload_pool = ThreadPoolExecutor(max_workers=PRELOAD_WORKERS, thread_name_prefix="web-viewer-preload")
        relative_path_by_path = (
            {entry.path: rel for rel, entry in self.entries_by_relative_path.items()}
            if photo_root is not None
            else build_identity_relative_path_map(entries)
        )
        self.resize_client = ResizeClient(resize_host, resize_port, relative_path_by_path) if resize_host else None

    def place_for(self, entry: PhotoEntry) -> str | None:
        """A manually-entered location wins over the geocoded place name."""
        location = self.location_by_path.get(entry.path)
        if location:
            return location
        if entry.lat is None or entry.lon is None:
            return None
        return self.geocode_cache.get(cache_key(entry.lat, entry.lon))

    def caption_place_for(self, entry: PhotoEntry) -> str | None:
        """Same as the kiosk's caption: a manually-entered location wins
        outright, otherwise the places service's hill/area goes ahead of
        the geocoded town/country."""
        location = self.location_by_path.get(entry.path)
        if location:
            return location
        place = None
        if self.places is not None and entry.lat is not None and entry.lon is not None:
            place = format_place(self.places.lookup(entry.lat, entry.lon))
        return " · ".join(p for p in (place, self.place_for(entry)) if p) or None

    def date_for(self, entry: PhotoEntry) -> str:
        """A manually-entered date wins over the photo's own."""
        entered = self.date_by_path.get(entry.path)
        return format_partial_date(entered) if entered else format_date(entry)

    def render_photo(self, entry: PhotoEntry, rotation: int) -> bytes:
        """Renders (or returns the already-cached bytes for) `entry` at
        `rotation` - the expensive part of serving a photo (decode, resize,
        JPEG-encode), shared across every session since most photos are
        viewed at rotation 0. Always returns valid JPEG bytes - a total
        render failure (only possible in remote-library mode, where
        there's no local file to fall back to at all) yields a clear
        placeholder rather than raising into the request handler; that
        failure is never cached, so the very next request tries again
        fresh instead of getting stuck showing the placeholder forever."""
        key = (entry.path, rotation)
        with self._image_cache_lock:
            cached = self._image_cache.get(key)
        if cached is not None:
            return cached
        try:
            data = render_captioned_image(entry, "", rotation, resize_client=self.resize_client)
        except Exception:
            return render_error_placeholder("Photo unavailable - resize service unreachable")
        with self._image_cache_lock:
            self._image_cache[key] = data
            while len(self._image_cache) > IMAGE_CACHE_SIZE:
                del self._image_cache[next(iter(self._image_cache))]
        return data

    def preload(self, entry: PhotoEntry | None):
        """Kicks off a background render of `entry` at its currently-known
        rotation (0 if it has none - rotation_by_path is shared across
        sessions now, so a not-yet-seen-by-this-session entry can still
        already have one from another session or the prefs service) if it
        isn't already cached, so it's ready by the time a session actually
        asks for it. Mirrors the kiosk app's own `_preload`/`_pixmap_cache`
        fix for the same cold-render latency, applied every time any
        navigation response is built - see _Handler._entry_state."""
        if entry is None:
            return
        rotation = self.rotation_by_path.get(entry.path, 0)
        with self._image_cache_lock:
            if (entry.path, rotation) in self._image_cache:
                return
        self._preload_pool.submit(self._preload_task, entry, rotation)

    def _preload_task(self, entry: PhotoEntry, rotation: int):
        try:
            self.render_photo(entry, rotation)
        except OSError:
            pass

    def rotate(self, entry: PhotoEntry) -> int:
        """Rotates `entry` 90° further and returns the new value - shared
        across every session (a photo's rotation is its own property, not
        a per-viewer setting, matching the kiosk app), persisted to the
        prefs service if configured."""
        new_rotation = (self.rotation_by_path.get(entry.path, 0) + 90) % 360
        self.rotation_by_path[entry.path] = new_rotation
        if self.prefs_client is not None:
            self.prefs_client.patch(entry.path, rotation_degrees=new_rotation)
        return new_rotation

    def get_or_create_session(self, session_id: str | None) -> tuple[str, _Session]:
        now = time.monotonic()
        with self.lock:
            stale = [sid for sid, s in self.sessions.items() if now - s.last_seen > SESSION_TTL_SECONDS]
            for sid in stale:
                del self.sessions[sid]

            if session_id and session_id in self.sessions:
                session = self.sessions[session_id]
                session.last_seen = now
                return session_id, session

            new_id = secrets.token_urlsafe(16)
            session = _Session(Playlist(self.entries))
            self.sessions[new_id] = session
            return new_id, session


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format, *args):
        pass

    def _session_id_from_cookie(self) -> str | None:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        jar = cookies.SimpleCookie()
        jar.load(raw)
        morsel = jar.get(SESSION_COOKIE_NAME)
        return morsel.value if morsel else None

    def _set_session_cookie(self, session_id: str):
        self.send_header("Set-Cookie", f"{SESSION_COOKIE_NAME}={session_id}; Path=/; Max-Age={SESSION_TTL_SECONDS}")

    def do_GET(self):
        parts = urlparse(self.path)
        if parts.path in ("/", "/index.html"):
            self._handle_index()
        elif parts.path == "/api/next":
            self._handle_step(lambda session: session.go_next())
        elif parts.path == "/api/prev":
            self._handle_step(lambda session: session.go_prev())
        elif parts.path == "/api/rotate":
            self._handle_rotate()
        elif parts.path == "/api/info":
            self._handle_info()
        elif parts.path == "/api/faces":
            self._handle_faces()
        elif parts.path == "/api/filter/categories":
            scope = parse_qs(parts.query).get("scope", ["all"])[0]
            if scope == "places":
                self._handle_place_categories()
            else:
                self._handle_filter_categories()
        elif parts.path == "/api/filter/status":
            self._handle_filter_status()
        elif parts.path.startswith("/photo/"):
            self._handle_photo(parts.path.removeprefix("/photo/"))
        else:
            self.send_error(404)

    def do_POST(self):
        parts = urlparse(self.path)
        if parts.path == "/api/filter":
            self._handle_apply_filter()
        else:
            self.send_error(404)

    def _handle_index(self):
        session_id, _ = self.server.get_or_create_session(self._session_id_from_cookie())
        html = PAGE_HTML.replace("__INTERVAL_MS__", str(self.server.interval_ms)).replace(
            "__FADE_MS__", str(max(self.server.fade_ms, 1))
        )
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._set_session_cookie(session_id)
        self.end_headers()
        self.wfile.write(data)

    def _entry_state(self, session: _Session, entry: PhotoEntry) -> dict:
        self.server.preload(session.playlist.peek_next())
        return {
            "id": self.server.entry_id_by_path[entry.path],
            "caption": _build_caption(entry, self.server),
            "is_video": entry.is_video,
            "rotation": self.server.rotation_by_path.get(entry.path, 0),
            "active_filter": _active_filter_state(session),
        }

    def _write_json(self, payload: dict, session_id: str):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._set_session_cookie(session_id)
        self.end_headers()
        self.wfile.write(body)

    def _handle_step(self, advance):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        entry = advance(session)
        self._write_json(self._entry_state(session, entry), session_id)

    def _handle_rotate(self):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        entry = session.current()
        if entry is None:
            self.send_error(409)
            return
        self.server.rotate(entry)
        self._write_json(self._entry_state(session, entry), session_id)

    def _handle_info(self):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        entry = session.current()
        if entry is None:
            self.send_error(409)
            return
        lines = _build_info_lines(entry, self.server)
        self._write_json({"lines": lines}, session_id)

    def _handle_photo(self, id_str: str):
        id_str = id_str.removesuffix(".jpg")
        if not id_str.isdigit():
            self.send_error(404)
            return
        idx = int(id_str)
        if idx >= len(self.server.entries):
            self.send_error(404)
            return
        entry = self.server.entries[idx]
        rotation = self.server.rotation_by_path.get(entry.path, 0)
        data = self.server.render_photo(entry, rotation)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # -- face highlighting ---------------------------------------------

    def _handle_faces(self):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        entry = session.current()
        if entry is None:
            self.send_error(409)
            return
        if self.server.inference is None:
            self._write_json(
                {"status": "unavailable", "message": "Face highlighting not configured (no --inference-host)"},
                session_id,
            )
            return
        if entry.is_video:
            self._write_json({"status": "unavailable", "message": "Faces: not available for videos"}, session_id)
            return
        result = self.server.inference.lookup(entry)
        if result is None:
            self._write_json({"status": "loading"}, session_id)
            return
        if result.error and not result.faces:
            self._write_json({"status": "unavailable", "message": f"Faces: unavailable ({result.error})"}, session_id)
            return
        # The served photo (render_photo) always bakes in EXIF-orientation
        # correction on top of the manual 'r'-key rotation - the face boxes
        # (in raw, un-rotated pixel space) need that same combined rotation
        # to land in the right place on the displayed image, not just the
        # manual part. Matches the kiosk app's _render_faces formula.
        total_rotation = (
            _EXIF_ORIENTATION_ROTATION.get(entry.exif_orientation, 0)
            + self.server.rotation_by_path.get(entry.path, 0)
        ) % 360
        self._write_json(
            {
                "status": "ok",
                "faces": result.faces,
                "width": entry.width or 0,
                "height": entry.height or 0,
                "rotation": total_rotation,
            },
            session_id,
        )

    # -- category/place filter ------------------------------------------

    def _handle_filter_categories(self):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        if self.server.classify is None and not self.server.has_locations:
            self._write_json(
                {
                    "status": "unavailable",
                    "message": "Category filter not configured (no --inference-host, no GPS data)",
                },
                session_id,
            )
            return

        suggestions = _location_suggestions(self.server)
        if self.server.classify is not None:
            self.server.classify.ensure_categories_loading()  # cheap no-op if already loaded/pending
            categories = self.server.classify.cached_categories()
            if categories is None:
                self._write_json({"status": "loading"}, session_id)
                return
            suggestions += [
                {"label": s.label, "kind": s.kind, "count": s.count, "display": s.display} for s in categories
            ]
        suggestions.sort(key=lambda s: s["display"].casefold())
        self._write_json({"status": "ok", "suggestions": suggestions}, session_id)

    def _handle_place_categories(self):
        session_id, _ = self.server.get_or_create_session(self._session_id_from_cookie())
        places = self.server.places
        if places is None:
            self._write_json(
                {"status": "unavailable", "message": "Place filter not configured (no --places-host)"}, session_id
            )
            return
        if places.sweep_failed():
            places.start_sweep(self.server.entries)  # retry a sweep the service was down for
        suggestions = _place_suggestions(self.server)
        result = {"status": "ok", "suggestions": suggestions}
        if not suggestions:
            if places.is_sweeping():
                result = {"status": "loading"}
            elif places.sweep_failed():
                result["message"] = "Couldn't reach the places service - try again shortly."
            else:
                result["message"] = "No photos taken near a known hill or protected area."
        self._write_json(result, session_id)

    def _handle_apply_filter(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            selections = json.loads(raw or b"{}").get("selections", [])
        except json.JSONDecodeError:
            self.send_error(400)
            return
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        self._write_json(self._start_filter(session, selections), session_id)

    def _handle_filter_status(self):
        session_id, session = self.server.get_or_create_session(self._session_id_from_cookie())
        self._write_json(self._poll_filter(session), session_id)

    def _start_filter(self, session: _Session, selections: list[dict]) -> dict:
        """Filters to photos matching ANY of `selections` (their union) -
        an empty list clears back to the full library. Mirrors the kiosk
        app's apply_filter/_finish_apply_filter split: resolves whatever's
        already cached immediately, and returns "loading" (to be polled via
        /api/filter/status) for anything that needs a fresh classify-service
        round trip."""
        if not selections:
            return self._clear_filter(session)

        needs_classify = any(s.get("kind") not in ("location", "hill", "area") for s in selections)
        if needs_classify and self.server.classify is None:
            return {"status": "error", "message": "Category filter not configured (no --inference-host)"}

        matching_paths: set[str] = set()
        pending_labels: set[str] = set()
        for s in selections:
            label, kind = s.get("label"), s.get("kind")
            if kind == "location":
                matching_paths |= _location_matches(self.server, label)
                continue
            if kind in ("hill", "area"):
                if self.server.places is not None:
                    matching_paths |= _place_matches(self.server, label, kind)
                continue
            cached = self.server.classify.lookup_filter(label)
            if cached is None:
                pending_labels.add(label)
            else:
                matching_paths |= _relative_paths_to_entry_paths(self.server, cached)

        session.pending_filter_selections = selections
        session.pending_filter_labels = pending_labels
        session.pending_filter_paths = matching_paths
        if pending_labels:
            return {"status": "loading"}
        return self._finish_filter(session)

    def _poll_filter(self, session: _Session) -> dict:
        if session.pending_filter_selections is None:
            return {"status": "ok", "active_filter": _active_filter_state(session)}
        if session.pending_filter_labels:
            still_pending: set[str] = set()
            for label in session.pending_filter_labels:
                cached = self.server.classify.lookup_filter(label)
                if cached is None:
                    still_pending.add(label)
                else:
                    session.pending_filter_paths |= _relative_paths_to_entry_paths(self.server, cached)
            session.pending_filter_labels = still_pending
            if still_pending:
                return {"status": "loading"}
        return self._finish_filter(session)

    def _finish_filter(self, session: _Session) -> dict:
        selections = session.pending_filter_selections
        matches = [e for e in self.server.entries if e.path in session.pending_filter_paths]
        session.pending_filter_selections = None
        session.pending_filter_labels = set()
        session.pending_filter_paths = set()

        names = ", ".join(s.get("display") or s.get("label") for s in selections)
        if not matches:
            return {"status": "error", "message": f"No photos found for “{names}”"}

        session.active_filter = selections
        session.active_filter_count = len(matches)
        session.playlist = Playlist(matches)
        entry = session.go_next()
        return {
            "status": "ok",
            "active_filter": _active_filter_state(session),
            "entry": self._entry_state(session, entry),
        }

    def _clear_filter(self, session: _Session) -> dict:
        session.pending_filter_selections = None
        session.pending_filter_labels = set()
        session.pending_filter_paths = set()
        if session.active_filter is None:
            return {"status": "ok", "active_filter": None}
        session.active_filter = None
        session.active_filter_count = None
        session.playlist = Playlist(self.server.entries)
        entry = session.go_next()
        return {"status": "ok", "active_filter": None, "entry": self._entry_state(session, entry)}


class WebViewerServer:
    def __init__(
        self,
        entries: list[PhotoEntry],
        geocode_cache: dict[str, str],
        port: int,
        interval_ms: int,
        fade_ms: int,
        photo_root: Path | None = None,
        inference: InferenceService | None = None,
        classify: ClassifyService | None = None,
        places: PlacesService | None = None,
        resize_host: str | None = None,
        resize_port: int = 8424,
        rotation_by_path: dict[str, int] | None = None,
        prefs_client: PrefsClient | None = None,
        location_by_path: dict[str, str] | None = None,
        description_by_path: dict[str, str] | None = None,
        date_by_path: dict[str, str] | None = None,
        host: str = "0.0.0.0",
    ):
        self._httpd = _Server(
            (host, port),
            _Handler,
            entries,
            geocode_cache,
            interval_ms,
            fade_ms,
            photo_root,
            inference,
            classify,
            places,
            resize_host,
            resize_port,
            rotation_by_path,
            prefs_client,
            location_by_path,
            description_by_path,
            date_by_path,
        )
        self.port = self._httpd.server_port  # actual bound port, may differ from `port` if 0 (OS-assigned)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._started = False

    def start(self):
        self._thread.start()
        self._started = True

    def serve_forever(self):
        """Blocking variant for the standalone entry point - runs on the
        calling thread instead of a background one."""
        self._httpd.serve_forever()

    def stop(self):
        # shutdown() waits for serve_forever()'s loop to acknowledge the
        # stop request - which never happens, hanging forever, if that
        # loop was never started in the first place.
        if self._started:
            self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd._preload_pool.shutdown(wait=False)
        if self._httpd.prefs_client is not None:
            self._httpd.prefs_client.stop()
