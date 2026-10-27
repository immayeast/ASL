#!/usr/bin/env bash
# Build the ZIP for the workshop host: ./deploy/workshop/build_zip.sh  ->  deploy/workshop/dist/asl-bridge.zip
# Holds the server, the built web app, the trained models (deploy/models) and this folder's setup files. No .env, no
# training data, no installed packages. The host allows 20 MiB compressed and 128 MiB unpacked.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$REPO/deploy/workshop"
OUT="$HERE/dist"
STAGE="$OUT/asl-bridge"
rm -rf "$OUT" && mkdir -p "$STAGE/backend/assets" "$STAGE/scripts"

(cd "$REPO/frontend" && { [ -d node_modules ] || npm ci; } && npm run build)
cp -R "$REPO/frontend/dist" "$STAGE/backend/static"
cp -R "$REPO/backend/app" "$STAGE/backend/app" && find "$STAGE/backend/app" -name __pycache__ -prune -exec rm -rf {} +
cp "$REPO/scripts/download_models.py" "$STAGE/scripts/"
cp -R "$REPO/deploy/models/sign_model" "$REPO/deploy/models/fingerspell" "$STAGE/backend/assets/"
cp -R "$REPO/deploy/models/sign_refs" "$STAGE/backend/assets/sign_refs"
# MediaPipe's hand tracker goes in the ZIP so signs are read even if the host cannot download; main.py fetches the rest
python3 -c "import sys; sys.path.insert(0, '$REPO/scripts'); import download_models as d; from pathlib import Path; \
p = Path('$REPO/backend/assets/mediapipe/hand_landmarker.task'); p.parent.mkdir(parents=True, exist_ok=True); \
p.exists() or d.fetch(d.MODELS['hand_landmarker.task'], p)"
mkdir -p "$STAGE/backend/assets/mediapipe" && cp "$REPO/backend/assets/mediapipe/hand_landmarker.task" "$STAGE/backend/assets/mediapipe/"
cp "$HERE/main.py" "$HERE/pyproject.toml" "$HERE/uv.lock" "$HERE/.python-version" "$HERE/README.md" \
   "$HERE/workshop-app.json" "$HERE/.env.example" "$STAGE/"
cp "$REPO/LICENSE" "$STAGE/" 2>/dev/null || true
find "$STAGE" -name .DS_Store -delete

(cd "$STAGE" && zip -qr -X "$OUT/asl-bridge.zip" .)
zipped=$(stat -c %s "$OUT/asl-bridge.zip" 2>/dev/null || stat -f %z "$OUT/asl-bridge.zip")
unpacked=$(du -sk "$STAGE" | cut -f1)
printf 'asl-bridge.zip: %.1f MiB compressed, %.1f MiB unpacked\n' "$(echo "$zipped/1048576" | bc -l)" "$(echo "$unpacked/1024" | bc -l)"
if [ "$zipped" -gt $((20 * 1024 * 1024)) ]; then echo "Too big for the workshop host (20 MiB)." >&2; exit 1; fi
