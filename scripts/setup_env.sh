#!/usr/bin/env bash
# Recreate the `distill` env from scratch (on shared NFS; the home/root disk is full).
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -x "$DISTILL_ENV/bin/python" ] || conda create -y -p "$DISTILL_ENV" python=3.12 pip
"$DISTILL_ENV/bin/pip" install -r "$DISTILL_ROOT/requirements.txt"
# bfcl-eval hard-pins numpy==1.26.4 and many API SDKs we do not use -> install without deps.
"$DISTILL_ENV/bin/pip" install --no-deps bfcl-eval==2026.3.23
