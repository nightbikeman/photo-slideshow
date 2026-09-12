# Photo Slideshow

Fullscreen random slideshow of your photos, captioned with the place name
and date each was taken.

## Why this doesn't talk to the Google Photos API live

Google locked down the Photos API in March 2025: apps can no longer list or
browse your whole library. They can only see photos the app itself uploaded,
or photos you hand-pick one at a time through Google's own picker UI. There's
no way for a background app to say "give me a random photo from my account"
anymore.

So this works from a **local copy** of your library instead, via
[Google Takeout](https://takeout.google.com/), which also happens to give you
richer metadata (exact GPS + timestamp per photo, even for photos whose EXIF
was stripped by Google's compression) than the API ever would.

## 1. Get your photos

1. Go to [takeout.google.com](https://takeout.google.com/), deselect
   everything except **Google Photos**, and start an export (zip, whatever
   max file size is convenient).
2. Google emails you a download link once it's ready (can take minutes to
   hours depending on library size).
3. Extract the zip(s) somewhere, e.g. `~/Photos/Takeout`. You'll get a
   `Google Photos/` folder full of year/album subfolders, each photo sitting
   next to a `.json` sidecar with its GPS + timestamp.

Takeout is a manual export, not a live sync — re-run it periodically (Google
Takeout also supports scheduled exports every 2 months for up to a year) if
you want new photos to show up.

## 2. Install dependencies

```bash
python3 -m pip install --user -r requirements.txt
```

Optional, not required to run:
- `pillow-heif` — if your library has HEIC/HEIF photos (e.g. from iPhone)
- `opencv-python-headless` — extracts a still frame from `.mp4`/`.mov`/`.m4v`
  files (Live Photos, video clips) so they show up in the slideshow instead
  of being skipped
- `pychromecast` — casts the current photo to a Chromecast with the `c` key

Everything including these optionals, plus the test suite's own dependencies,
is in `requirements-dev.txt`.

## 3. Run it

```bash
python3 main.py --dir "~/Photos/Takeout/Google Photos" --interval 10
```

First run scans every photo and caches the result (in
`~/.cache/photo-slideshow/`), so it can take a while for a large library —
subsequent runs are near-instant unless files changed. Pass `--rebuild-index`
to force a full rescan (e.g. after a fresh Takeout export).

Place names are looked up in the background from OpenStreetMap's free
Nominatim service as photos are shown (rate-limited to ~1 request/sec per
its usage policy, and cached to disk so each location is only looked up
once ever). A photo's caption shows the date immediately and the place name
fills in a moment later, or omits it entirely if the photo has no GPS data or
you're offline.

### Config file

Every setting below can also go in a YAML config file instead of a CLI flag
— see `config.example.yaml`. `~/.config/photo-slideshow/config.yaml` is used
automatically if present, or point at another one with `--config`. CLI flags
always override the config file, which overrides the built-in defaults. This
matters most for the systemd/Ansible setup below: edit the config file and
restart the service, no need to touch the unit file or re-run Ansible for a
routine settings change.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--dir` | *required* | Folder to scan recursively for photos |
| `--config` | `~/.config/photo-slideshow/config.yaml` if present | Path to a YAML config file |
| `--interval` | `8` | Seconds each photo is shown |
| `--fade-ms` | `600` | Crossfade duration between photos, `0` to disable |
| `--cache-dir` | `~/.cache/photo-slideshow` | Where the photo index, geocode cache, and extracted video thumbnails live |
| `--rebuild-index` | off | Ignore the cached index and rescan every file |
| `--min-size` | `640` | Skip photos smaller than this on their shortest side (pixels); `0` disables filtering |
| `--burst-thin-seconds` | `5` | Within a rapid-fire burst or time-lapse, keep roughly one photo every this many seconds, so a single 8000-frame time-lapse doesn't dominate the shuffle; `0` disables thinning |
| `--exclude` | none | Glob pattern (matched against file/directory names) to skip, e.g. `--exclude Trash --exclude 'Screenshot*'`. Repeatable; a matched directory is skipped entirely rather than just its contents being filtered out. Adds to the config file's `exclude` list rather than replacing it |
| `--active-hours` | none (always active) | Only show the slideshow during this window, e.g. `"07:00-23:00"` (overnight ranges like `"20:00-06:00"` work too); outside it the screen just goes black |
| `--contact` | none | Optional name/email/URL appended to the User-Agent sent to Nominatim, per its usage policy — helps if you ever hit rate-limit issues |
| `--no-download` | download enabled | Disable the QR-code download link on the `i` overlay |
| `--download-port` | `8420` | Port for the local-network photo download server |
| `--download-ttl` | `300` | Seconds a download QR code stays valid; each one also only works once, whichever limit hits first |
| `--chromecast-name` | none (casting disabled) | Friendly name of a Chromecast on the local network to cast to with the `c` key |
| `--chromecast-port` | `8421` | Port used to serve the currently-cast photo to the Chromecast |
| `--no-remote-control` | remote control enabled | Disable the mobile web remote control page |
| `--remote-control-port` | `8422` | Port for the mobile web remote control page |
| `--inference-host` | none (disabled) | Host/IP of a LAN box running the scene/object/face detection services (see below); adds that info to the `i` overlay |
| `--inference-image-port` | `8092` | Port of image-service's `/analyze` endpoint (object + face detection) on `--inference-host` |
| `--inference-scene-port` | `8093` | Port of scene-service's `/classify` endpoint (scene classification) on `--inference-host` |
| `--inference-classify-port` | `8095` | Port of the category/keyword-filter service's endpoints (see below) on `--inference-host`, used by the `f` filter picker |
| `--video-burst-seconds` | `5` | When a video's turn comes up, play this many seconds of it live (silently, from a random start offset) instead of just showing its still frame; `0` disables this, keeping videos as always-a-still |
| `--video-burst-exclude-category` | none | Category label (scene/object/face, as classified by the service on `--inference-classify-port`) whose videos should never live-burst, only ever show their still frame. Repeatable; requires `--inference-host` |

### Controls

- `Esc` / `q` — quit (asks "Quit the slideshow?" first, so a stray keypress
  on a kiosk with a keyboard nearby can't take it down unnoticed)
- `→` — next photo
- `←` — previous photo
- `Space` / `p` — pause/resume (shows a "⏸ Paused" badge while paused)
- `i` — toggle an overlay dumping the current photo's full EXIF data (file
  path, dimensions, date, GPS, resolved location, every EXIF tag found) —
  for examining photos, not meant to look nice; auto-advance pauses while
  it's open and the overlay updates as you navigate with `←`/`→`. It also
  shows a QR code for downloading the original file from another device on
  the same local network (e.g. scan it with a phone) — see below for what
  "local" means here. With `--inference-host` set, it also shows a scene
  guess, detected objects, and detected/recognized faces — see below.
- `f` — open a scrollable picker of suggested scene/object/face keywords
  (needs `--inference-host`; see below) and/or locations (needs GPS data,
  works regardless of `--inference-host`; see below) — `↑`/`↓`/`PgUp`/`PgDn`
  to move, `Space` to check/uncheck the highlighted entry (pick several to
  filter down to photos matching *any* of them), `Enter` to apply whatever's
  checked (or, with nothing checked, just the highlighted entry - so a
  plain arrow-down-then-`Enter` still works for a single pick) or clear
  back to the full library via the pinned "All photos" entry, `f` again to
  cancel without changing anything. A badge near the top-left shows the
  active filter(s) and match count until cleared.
- `v` — highlight every face on the current photo with a box and its name
  (or "Unknown"), using the same live detection as the `i` overlay's
  `Faces:` line (needs `--inference-host`; see below) — not available for
  video entries. `v` again to hide.
- `c` — cast the current photo to a Chromecast (needs `--chromecast-name`
  and the `pychromecast` package; see below)
- `r` — rotate the current photo 90° clockwise (display only, doesn't
  touch the file on disk); remembered per-photo for the rest of the run,
  so it stays rotated if that photo comes up again
- `h` — toggle a help overlay listing all of these
- While casting, a QR code near the top-left links to a mobile web remote
  with buttons for everything above except help — see below
- A small "▶" badge appears on video entries, whether shown as a still or
  actually playing a live burst (see below)
- A date shown with a trailing `*` (e.g. "March 5, 2020*") means it's a
  guess — the file's last-modified time, because neither Takeout JSON nor
  the photo's own EXIF had a real date. Unmarked dates come from one of
  those two, both treated as reliable.

### About casting

Pressing `c` sends the current photo — with the same date/location caption
the local window shows, burned into the image itself — to the named
Chromecast's own built-in photo viewer via its Default Media Receiver.
This is **not** screen-mirroring or a video stream: no encoding, no extra
system dependencies, just a fresh JPEG served over the local network each
time the slideshow advances (timer or manual `←`/`→`), so the TV follows
along in lockstep with the local display. Consequences of that approach
worth knowing: transitions on the TV are a hard cut, not the local
crossfade, and video entries cast their still frame rather than actually
playing the video. Press `c` again to stop; the Chromecast returns to its
idle screen. Requires `pip install pychromecast` (not in the base
`requirements.txt` — it's optional, see the comments there) and the TV
already set up and named in the Google Home app.

If the device's name has spaces in it, `-e slideshow_chromecast_name="Back door TV"`
on the Ansible command line won't work as you'd expect — Ansible's `-e key=value`
parser splits on whitespace inside the value too, silently truncating it.
Use the JSON form instead: `-e '{"slideshow_chromecast_name": "Back door TV"}'`.

### About the web remote control

A small built-in web page — no login, same "trusted home LAN, not a
hardened server" stance as the download link and casting above — with big
touch-friendly buttons for every keyboard shortcut except `h`: previous,
next, pause/resume, rotate, toggle casting, and quit (behind a
confirmation prompt, since accidentally quitting a kiosk deployment from a
stray tap on your phone would be annoying). It's on by default at
`http://<device-ip>:8422/`; disable it with `--no-remote-control` or
`remote_control_enabled: false`.

Its QR code only appears on the local screen while a cast is active — the
idea being you're across the room looking at the TV, not standing next to
the Pi, so that's when you actually want your phone in hand. Nothing
about the remote page itself requires casting to be configured or active;
it always works, the QR is just contextual.

### About the QR download link

Reachable by any device on the same local network as whatever's running the
slideshow (e.g. a phone on the same WiFi) — never the internet, since
nothing here does port forwarding or a cloud relay; if you *do* want it
unreachable even from other devices on the LAN, `--no-download` disables it
entirely. Each QR code encodes a random, single-use link that also expires
after `--download-ttl` seconds, whichever comes first — scanning an old
QR code (or a screenshot of one) won't work a second time or after it's
expired. There's no login or password beyond the token itself, so treat
this as a convenience for a trusted home network, not a hardened file
server.

For a photo, the link opens a page with the image displayed full-size,
rather than forcing a file download directly — **iPhone/iPad: tap and
hold the photo, then choose "Add to Photos" or "Save Image."** A
"Download" button is also shown for every other browser (Android,
desktop) — the page detects iOS client-side and hides that button there,
since it wouldn't do anything (iOS Safari ignores the button's `download`
attribute) and would just be confusing. This exists specifically because
iOS Safari's forced-download response (`Content-Disposition: attachment`)
doesn't reliably save images to Photos — it's inconsistent and, when it
does something, saves to the Files app instead, which isn't what most
people mean by "download a photo." Non-image files (e.g. a video) and
unusually large images (>20MB) skip the landing page and download
directly as before, since the "save to Photos" concern is specific to
browser-displayed images.

### About scene/object/face detection

With `--inference-host` (or `inference_host` in the config file) pointed at
a LAN box running this project's companion image-service and scene-service
(FastAPI services exposing `/analyze` and `/classify` respectively — see
that project's own README/`openapi.yaml`, typically browsable at
`http://<inference-host>:8094/`), the `i` overlay adds three lines for the
current photo:

- `Scene:` — top 3 Places365 scene guesses with confidence (e.g. "beach
  82%, coast 11%, ocean 4%")
- `Objects:` — every object YOLOv8n detected, with confidence
- `Faces:` — every face insightface detected; recognized ones show the
  enrolled name (enrolled via the image-service's own tester page, not
  from here), unrecognized ones show as "unknown", each with confidence

Analysis runs in the background the first time a photo's overlay is shown
and is cached for the rest of the run, so re-visiting a photo (or
navigating back to it) doesn't re-request it. The photo is downscaled and
re-encoded as JPEG before upload, so this works for HEIC/PNG/etc originals
too. If the service is unreachable or errors, the line just reads
"unavailable" instead of anything failing — this is a nice-to-have, not
load-bearing. Unset (the default), nothing here ever makes a network
request.

### About face highlighting

The `v` key draws what the `i` overlay's `Faces:` line already tells you as
boxes directly on the photo instead — same live per-photo request to
image-service's `/analyze` (see "About scene/object/face detection" above),
same cache, just a different way of showing the same detection. Recognized
faces get a yellow box and their name; unrecognized ones get a gray box
labeled "Unknown"; both show confidence. Boxes correctly track the photo's
own manual rotation (`r`), EXIF orientation, and stay aligned on window
resize. Only works for photos — video entries flash a message and show
nothing (image-service was never designed to analyze a moving subject).
Off entirely (flashes "not configured") without `--inference-host` set,
same as the `i` overlay's detection section; any request failure shows a
brief error message rather than crashing.

### About the keyword filter

With `--inference-host` set, the `f` key (see Controls above) also talks to
a separate companion service on `--inference-classify-port` (default
`8095`) that has pre-classified the *entire* photo library up front, rather
than one photo at a time like the `i` overlay's detectors. It exposes two
endpoints: `/categories` (every scene/object/face label it knows, with how
many photos match each) and `/photos?category=<label>` (which photos match
one label). The `f` picker merges all three label types into one
alphabetically-sorted list, with face labels marked (e.g. "Steve (face)"); the
service's own bucket of *unrecognized* faces is excluded from suggestions
since it isn't a meaningful word to filter by. You can check several
entries at once (see Controls above) - the slideshow then shows photos
matching *any* of them, not all of them, since intersecting different
scenes or objects would usually mean zero matches. Applying fetches every
matching photo (paginated in the background for popular categories) and
swaps the slideshow to just those; each word's match set is cached for the
rest of the run, so re-selecting it later is instant. The mobile remote
control page has the same filter (a text field with suggestions - type or
pick several, comma-separated - plus Apply/Clear buttons) so it can be
driven from a phone too. As with scene/object/face detection, an
unreachable or erroring service just shows an inline message rather than
failing anything, and unset (the default) makes no requests.

The picker also suggests **locations**, merged into the same ranked list -
this part needs no `--inference-host` at all, since it's built entirely
from the reverse-geocoded place names already used for each photo's caption
(see the `i` overlay and captions above). Unlike scene/object/face, there's
no bulk "fetch everything up front" step: a location only becomes a
suggestion once its place name has actually been resolved, which normally
happens lazily as photos are shown (respecting Nominatim's ~1 request/sec
usage policy) and is cached to disk permanently, so the list of suggested
places grows on its own the longer the slideshow runs and never needs
re-resolving. On a fresh library with lots of GPS data, this means the
location suggestions start sparse and fill in gradually rather than all at
once - deliberately, since eagerly resolving every distinct spot up front
would both take a long time (thousands of rate-limited requests) and starve
caption lookups for whatever photo happens to be on screen.

### About video bursts

By default, when a video's turn comes up in the shuffle it plays `--video-
burst-seconds` (default `5`) seconds of it live, silently, starting from a
random offset within the video - rather than just showing its extracted
still frame the whole time, like it used to always do. The rest of that
photo's normal slot (pause, `←`/`→`, the caption overlay, per-photo
rotation) works exactly the same during a burst as for any other entry -
pausing freezes the video in place, and navigating away cuts it short
immediately. Set `--video-burst-seconds 0` to disable this entirely and go
back to always showing a still, as before. There's no audio - this is the
same "trusted, unobtrusive kiosk" design as the rest of the app, and adding
an audio pipeline for a silent home slideshow isn't worth the complexity.

There's no way to ask for "the interesting part" of a video - the
classification services described above only know a video's overall
scene/object/face tags (from periodically-sampled frames, see that
project's own `video_scan.py`), not timestamps - so the random offset is
the best available choice. What those tags *can* do is keep certain videos
from ever bursting: with `--inference-host` set, `--video-burst-exclude-
category` (repeatable) names a category whose videos should always stay as
a still, e.g. `--video-burst-exclude-category unknown_face`. This is purely
a live-playback restriction - excluded videos still show up in the shuffle,
same as before, just never playing. It requires `--inference-host`; setting
it without that just prints a startup warning and bursts everything,
unfiltered.

**Raspberry Pi OS note:** PySide6's bundled ffmpeg Qt Multimedia backend can
fail to load there (its own libavformat build's SONAME doesn't match the
system's) - Qt doesn't fall back to another backend on its own, so this
silently leaves *no* working video backend at all rather than an error;
videos just never burst, still showing a static frame as before. The fix,
confirmed working (with V4L2 hardware decode) on a Raspberry Pi: set
`QT_MEDIA_BACKEND=gstreamer` in the process environment before launch (see
`systemd/photo-slideshow.service`'s commented-out line, or Ansible's
`slideshow_qt_media_backend` variable below) - GStreamer is installed by
default on Raspberry Pi OS. Don't set this on a desktop Linux box where the
default backend already works; forcing GStreamer there can crash instead of
helping.

## Running it automatically

### Option A: systemd --user service (manual)

```bash
mkdir -p ~/.config/systemd/user ~/.config/photo-slideshow
cp systemd/photo-slideshow.service ~/.config/systemd/user/
cp config.example.yaml ~/.config/photo-slideshow/config.yaml   # then edit it — see above
systemctl --user daemon-reload
systemctl --user enable --now photo-slideshow.service
```

It's tied to `graphical-session.target`, so it starts with your desktop
session and stops when it ends. The unit file itself never needs editing —
all settings live in the config file, so changing one is just
`systemctl --user restart photo-slideshow.service` after editing it. Logs
(`Environment=PYTHONUNBUFFERED=1` in the unit means they show up live, not
just on exit): `journalctl --user -u photo-slideshow.service -f`.

### Option B: Ansible (installs dependencies + the service)

```bash
cd ansible
ansible-playbook -i inventory.ini install.yml
```

This creates a venv in the repo, installs `requirements.txt` into it,
templates `~/.config/photo-slideshow/config.yaml` and the systemd unit from
Option A, and enables the service. Override the photo directory, interval,
excludes, etc. with `-e` — the service is automatically restarted whenever
the rendered config file changes, so re-running the playbook is all that's
needed to reconfigure an already-installed instance:

```bash
ansible-playbook -i inventory.ini install.yml \
  -e photo_dir=~/Photos/Takeout/"Google Photos" \
  -e slideshow_interval=10 \
  -e slideshow_active_hours="07:00-23:00" \
  -e '{"slideshow_exclude": ["Trash", "Screenshots"]}' \
  -e slideshow_contact="you@example.com"
```

See the comments at the top of `ansible/install.yml` for all variables. By
default it targets `localhost` (the machine you run it from) and runs the
venv/service directly out of this checkout, no copying involved.

To deploy to a different host — one with its own desktop session you'll be
logged into, same as this one; for a headless single-purpose box like a Pi
see Option C instead — add it under `[photo_slideshow]` in
`ansible/inventory.ini`:

```ini
[photo_slideshow]
localhost ansible_connection=local
kiwi ansible_user=steve
```

then run the same command with `-i inventory.ini install.yml` — that host
needs to already have SSH access + sudo set up. The code reaches it the
same way Option C's does: rsync'd from this checkout by default (needs
`ansible-galaxy collection install ansible.posix` and the `rsync` binary on
both ends) to `~/.local/share/photo-slideshow` there, or set
`photo_slideshow_git_repo` to a git URL to clone from that instead if you'd
rather. Everything else — the venv, the config file, the systemd `--user`
service — is set up the same way as the `localhost` case, just on `kiwi`.

(This remote-host path has been run for real against `kiwi`, a Raspberry
Pi 4 with its own desktop session — worth knowing if you hit a
first-install slowdown: `pip install`ing PySide6's ~200MB+ wheel onto an SD
card can spike load high enough that even `systemctl --user status` briefly
stalls. It clears on its own once the install finishes; it isn't a hang.)

This option (A or B) is for running the slideshow under your own
already-logged-in desktop session. For a dedicated single-purpose machine
like a Raspberry Pi with nobody normally logged in, use Option C instead.

### Option C: dedicated kiosk user (headless Raspberry Pi)

`ansible/kiosk.yml` sets up its own `pictures` OS user that boots straight
into the slideshow fullscreen — getty autologin on tty1 → `startx` → a
minimal openbox session → the app — with nobody ever needing to
interactively log into that account. Built for Raspberry Pi OS **Lite**
(no desktop) on a Pi 4, though it should work on any Debian/apt machine.

Unlike Option B, this one hasn't been run against real hardware yet — only
syntax-checked and template-rendered. Treat the first run as the real test.

Prerequisites:
- SSH access to the device with a sudo-capable admin user (enable SSH and
  set a user/key via Raspberry Pi Imager's advanced options when flashing).
- The `ansible.posix` collection: `ansible-galaxy collection install ansible.posix`
- Your photo library already on the device at wherever `photo_dir` will
  point (e.g. a mounted USB SSD — recommended over the SD card for a
  library this size, both for speed and wear). Getting it there is a
  separate, much bigger transfer than this playbook's job of syncing the
  source code; a starting point:
  ```bash
  rsync -av ~/Photos/Takeout/ pi@raspberrypi.local:~/Pictures/
  ```
- Add the device to `ansible/inventory.ini`'s `[photo_slideshow_kiosk]`
  group first.

```bash
ansible-playbook -i inventory.ini kiosk.yml \
  -e photo_dir=/home/pictures/Pictures \
  -e slideshow_active_hours="07:00-23:00"
```

Re-running the playbook re-syncs the code and re-renders the config, and
restarts the kiosk session automatically if anything changed — same
reconfigure-by-re-running story as Option B.

If X fails to start with a permissions error, check that
`/etc/X11/Xwrapper.config` has `allowed_users=anybody` (Raspberry Pi OS
ships this by default).

## Testing

```bash
python3 -m pip install --user -r requirements-dev.txt
python3 -m pytest
```

Covers the EXIF/Takeout metadata extraction, the index cache (including its
auto-upgrade path when `PhotoEntry` gains new fields — the same mechanism
that made the `--min-size` rollout painless), exclude-pattern pruning, video
still extraction, geocoding (mocked network calls), config precedence, the
slideshow window's navigation/pause/active-hours/fade-animation state
machines (headless, via `QT_QPA_PLATFORM=offscreen`), the download/cast/
remote-control embedded HTTP servers (real requests over real sockets, not
mocked), and casting's caption rendering + rotation handling.

## Notes

- Supported image formats: JPEG, PNG, WebP, GIF, BMP, TIFF, and HEIC/HEIF (if
  `pillow-heif` is installed). Videos (`.mp4`/`.mov`/`.m4v`) are skipped
  unless `opencv-python-headless` is installed, in which case a still frame
  is shown (with a "▶" badge) rather than the video actually playing.
- If a photo has no GPS data, the caption just shows the date. If it has no
  reliable date either, the file's modified time is used as a last resort.
- Google Takeout sometimes truncates the JSON sidecar's filename for photos
  with long names; the indexer falls back to matching sidecars by their
  internal `title` field when the direct filename match fails, but a handful
  of mismatches in a very large export are possible — those photos just fall
  back to EXIF or show without a caption.

## Known issues

- The "⏸ Paused" badge's Unicode glyph (U+23F8) doesn't render correctly on
  Raspberry Pi OS, unlike on a typical desktop Linux install — likely a font
  coverage gap in whatever Qt falls back to there. Not yet fixed; the video
  badge ("▶", U+25B6) and cast badge use similarly "exotic" glyphs and may
  have the same problem, untested. If picking this up: swapping to plain
  text ("PAUSED") or a font known to cover these glyphs are the two most
  likely fixes.
