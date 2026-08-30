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
# optional, only needed if your library has HEIC/HEIF photos (e.g. from iPhone):
python3 -m pip install --user pillow-heif
```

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

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--dir` | *required* | Folder to scan recursively for photos |
| `--interval` | `8` | Seconds each photo is shown |
| `--fade-ms` | `600` | Crossfade duration between photos, `0` to disable |
| `--cache-dir` | `~/.cache/photo-slideshow` | Where the photo index + geocode cache live |
| `--rebuild-index` | off | Ignore the cached index and rescan every file |
| `--min-size` | `640` | Skip photos smaller than this on their shortest side (pixels); `0` disables filtering |
| `--contact` | none | Optional name/email/URL appended to the User-Agent sent to Nominatim, per its usage policy — helps if you ever hit rate-limit issues |

### Controls

- `Esc` / `q` — quit
- `→` — next photo
- `←` — previous photo
- `Space` / `p` — pause/resume (shows a "⏸ Paused" badge while paused)

## Running it automatically

### Option A: systemd --user service (manual)

```bash
mkdir -p ~/.config/systemd/user
cp systemd/photo-slideshow.service ~/.config/systemd/user/
# edit the ExecStart line in there first if ~/Pictures isn't where your photos are
systemctl --user daemon-reload
systemctl --user enable --now photo-slideshow.service
```

It's tied to `graphical-session.target`, so it starts with your desktop
session and stops when it ends. Logs: `journalctl --user -u photo-slideshow.service -f`.

### Option B: Ansible (installs dependencies + the service)

```bash
cd ansible
ansible-playbook -i inventory.ini install.yml
```

This creates a venv in the repo, installs `requirements.txt` into it, and
templates + enables the systemd unit from Option A for you. Override the
photo directory, interval, etc. with `-e`:

```bash
ansible-playbook -i inventory.ini install.yml \
  -e photo_dir=~/Photos/Takeout/"Google Photos" \
  -e slideshow_interval=10 \
  -e slideshow_contact="you@example.com"
```

See the comments at the top of `ansible/install.yml` for all variables. By
default it targets `localhost` (the machine you run it from); to deploy to a
different host, add it to `ansible/inventory.ini` and set
`photo_slideshow_git_repo` so Ansible knows where to clone the code from.

## Notes

- Supported image formats: JPEG, PNG, WebP, GIF, BMP, TIFF, and HEIC/HEIF (if
  `pillow-heif` is installed). Videos in your Takeout export are skipped.
- If a photo has no GPS data, the caption just shows the date. If it has no
  reliable date either, the file's modified time is used as a last resort.
- Google Takeout sometimes truncates the JSON sidecar's filename for photos
  with long names; the indexer falls back to matching sidecars by their
  internal `title` field when the direct filename match fails, but a handful
  of mismatches in a very large export are possible — those photos just fall
  back to EXIF or show without a caption.
