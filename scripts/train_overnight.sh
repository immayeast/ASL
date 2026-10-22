#!/usr/bin/env bash
# Retrain the sign model unattended, e.g. overnight on a Mac:
#
#   caffeinate -i scripts/train_overnight.sh
#
# The Kaggle downloads are read as they are, no unzipping: ASL_SIGNS (default ~/Downloads/asl-signs.zip) and
# ASL_FINGERSPELLING (default ~/Downloads/asl-fingerspelling.zip). A download still in progress is waited for.
# ASL_CITIZEN (no default) is the unzipped ASL Citizen folder; when set, data/sign_clips is brought up to date from it.
# Steps (each skipped when its data is missing; finished extraction is only redone for clips without hand depth):
#   1. convert the asl-signs landmarks into data/sign_clips_islr (and ASL Citizen into data/sign_clips)
#   2. train the body-v3 sign model on every clip folder there is, plus your corrections from backend/data/personal
#   3. install it only if it beats the installed model on ASL Citizen's unseen signers (the old one is kept in
#      backend/assets/sign_model/previous/)
#   4. export sign animations for the agent's ASL replies from the clips
#   5. train the fingerspelling reader on asl-fingerspelling for up to FS_HOURS (default 4) hours, installed
#      only if it reads letters better than the one installed
# Everything is logged to runs/overnight-<date>.log. Restart the backend afterwards to use the new models.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-backend/.venv/bin/python}"
ASL_SIGNS="${ASL_SIGNS:-$HOME/Downloads/asl-signs.zip}"
ASL_FINGERSPELLING="${ASL_FINGERSPELLING:-$HOME/Downloads/asl-fingerspelling.zip}"
FS_HOURS="${FS_HOURS:-4}"
mkdir -p runs
LOG="runs/overnight-$(date +%Y%m%d-%H%M).log"
exec > >(tee -a "$LOG") 2>&1
echo "== $(date) training run, log: $LOG"

"$PY" -m pip install -q -r scripts/requirements-sign-training.txt || echo "== could not install the training packages; trying with what is installed"

# wait (up to 4 hours) while a browser is still downloading $1
wait_for() {
  local f="$1" waited=0
  while [ ! -e "$f" ] && { [ -e "$f.crdownload" ] || [ -e "$f.download" ] || ls "$f".*.crdownload >/dev/null 2>&1; }; do
    [ $waited -eq 0 ] && echo "== $(date) waiting for $f to finish downloading"
    [ $waited -ge 240 ] && break
    sleep 60; waited=$((waited + 1))
  done
}

wait_for "$ASL_SIGNS"
if [ -f "$ASL_SIGNS" ] || [ -f "$ASL_SIGNS/train.csv" ]; then
  echo "== $(date) converting asl-signs from $ASL_SIGNS"
  "$PY" scripts/extract_sign_clips.py --asl-signs "$ASL_SIGNS" --out data/sign_clips_islr || echo "== asl-signs conversion failed, see above"
else
  echo "== asl-signs not found at $ASL_SIGNS (set ASL_SIGNS=...); training without it"
fi

if [ -n "${ASL_CITIZEN:-}" ]; then
  if [ -d "$ASL_CITIZEN" ]; then
    echo "== $(date) extracting ASL Citizen from $ASL_CITIZEN (only clips that are missing or lack hand depth)"
    "$PY" scripts/extract_sign_clips.py --asl-citizen "$ASL_CITIZEN" --out data/sign_clips || echo "== ASL Citizen extraction failed, see above"
  else
    echo "== ASL_CITIZEN=$ASL_CITIZEN is not a folder; data/sign_clips left as it is"
  fi
fi

CLIPS=()
for d in data/sign_clips data/sign_clips_islr; do
  [ -f "$d/train.csv" ] && CLIPS+=("$d")
done
if [ ${#CLIPS[@]} -eq 0 ]; then
  echo "== no sign clip folders found (run scripts/extract_sign_clips.py); sign model skipped"
else
  echo "== $(date) training on ${CLIPS[*]}"
  "$PY" scripts/train_sign_model.py --clips "${CLIPS[@]}" --out "runs/sign_model-$(date +%Y%m%d)" --install-if-better \
    || echo "== sign model training failed, see above"
  if [ -f data/sign_clips/train.csv ]; then
    echo "== $(date) exporting sign animations"
    "$PY" scripts/export_sign_refs.py --clips data/sign_clips || echo "== exporting sign animations failed"
  fi
fi

wait_for "$ASL_FINGERSPELLING"
if [ -e "$ASL_FINGERSPELLING" ]; then
  echo "== $(date) training the fingerspelling reader on $ASL_FINGERSPELLING (up to $FS_HOURS hours)"
  "$PY" scripts/train_fingerspelling.py --data "$ASL_FINGERSPELLING" --hours "$FS_HOURS" --install-if-better \
    --out "runs/fingerspell-$(date +%Y%m%d)" || echo "== fingerspelling training failed, see above"
else
  echo "== asl-fingerspelling not found at $ASL_FINGERSPELLING (set ASL_FINGERSPELLING=...); skipped"
fi

echo "== $(date) done. Restart the backend to use the new models."
