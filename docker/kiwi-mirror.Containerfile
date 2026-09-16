# Mirrors kiwi's actual runtime versions (Debian 12 bookworm, Python 3.11.2,
# PySide6 6.8.0.2) so test_app.py's segfault flakiness can be checked
# against kiwi's exact stack, not just whatever's on a given dev machine.
# Confirmed 2026-09-14: the same class of segfault (and, once, an outright
# hang) reproduces here too, at roughly the same rate as on the Fedora dev
# machine (Python 3.14) - so this isn't a dev-machine-only issue.
#
# Note: this is x86_64, not kiwi's aarch64 - a same-arch check would need
# qemu-user-static emulation on top of this. Version-matched, not
# architecture-matched.
#
# Build (from the repo root):
#   podman build -f docker/kiwi-mirror.Containerfile -t kiwi-mirror .
# Run the suite once:
#   podman run --rm kiwi-mirror
# Run it a bunch of times to check flakiness rates (add `timeout 60` per
# run - it has been observed to hang outright, not just crash):
#   for i in $(seq 1 10); do timeout 60 podman run --rm kiwi-mirror; done
FROM docker.io/library/debian:12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip \
    libgl1 libegl1 libxkbcommon0 libxkbcommon-x11-0 \
    libfontconfig1 libfreetype6 fonts-dejavu-core \
    libdbus-1-3 libx11-6 libxext6 libxrender1 libsm6 libice6 \
    libxcb1 libxcb-cursor0 libxcb-glx0 libxcb-icccm4 libxcb-image0 \
    libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-render0 \
    libxcb-shape0 libxcb-shm0 libxcb-sync1 libxcb-util1 libxcb-xfixes0 \
    libxcb-xinerama0 libxcb-xkb1 \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
    gstreamer1.0-libav libgstreamer1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pinned to kiwi's exact `pip freeze` output (captured 2026-09-14 via
# ~/.local/share/photo-slideshow/.venv/bin/pip freeze on kiwi), not just
# requirements.txt's floor versions - the whole point is reproducing kiwi's
# stack, not "a" compatible stack. Override PYSIDE6_VERSION at build time
# (--build-arg PYSIDE6_VERSION=6.x.y) to test a different version without
# editing this file.
ARG PYSIDE6_VERSION=6.8.0.2
RUN python3 -m venv /venv && \
    /venv/bin/pip install --no-cache-dir --upgrade pip && \
    /venv/bin/pip install --no-cache-dir \
      PySide6==${PYSIDE6_VERSION} PySide6_Addons==${PYSIDE6_VERSION} \
      PySide6_Essentials==${PYSIDE6_VERSION} shiboken6==${PYSIDE6_VERSION} \
      pillow==12.3.0 pillow_heif==1.6.0 opencv-python-headless==5.0.0.93 \
      PyYAML==6.0.3 qrcode==8.2 requests==2.34.2 PyChromecast==14.0.10 numpy==2.4.6 \
      zeroconf==0.151.3 casttube==0.2.1 ifaddr==0.2.0 protobuf==7.36.0 \
      pytest piexif

COPY . .

ENV QT_QPA_PLATFORM=offscreen
ENV QT_MEDIA_BACKEND=gstreamer
ENV PYTHONUNBUFFERED=1

CMD ["/venv/bin/python3", "-m", "pytest", "tests/test_app.py", "-q"]
