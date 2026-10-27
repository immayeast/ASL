"""Train the fingerspelling reader (backend/app/vision/fingerspell.py) on Kaggle's asl-fingerspelling landmarks.

  python scripts/train_fingerspelling.py --data ~/Downloads/asl-fingerspelling.zip            # prepare, train, install
  python scripts/train_fingerspelling.py --data ~/Downloads/asl-fingerspelling.zip --hours 4  # stop after 4 hours

--data is the Kaggle download as it is (the .zip, nothing to unzip) or its unzipped folder. Step 1 keeps only the
hands, nose and shoulders of every recording in --cache (a few GB instead of 158), one parquet file at a time, so
it never needs the whole set unpacked; finished files are not redone. Step 2 trains a CTC model (no letter
timing needed: it learns to turn a stretch of frames into a string) at the app's frame rate, with signers kept
out for validation. The score is the character error rate (CER) on those signers.

The best weights so far are saved to <out>/best.pt after every round. If a run is cut short (the Mac restarted, the
disk filled up), --from-checkpoint <out>/best.pt exports and installs them without training again, and --init
<out>/best.pt trains on from them.

To fit the reader to your own hand, spell words with the Practice button on the call page (20 or more spellings;
they are saved in backend/data/spelling_practice), then fine-tune from the run's weights, mixed with Kaggle recordings
so it keeps the rest of the alphabet:

  python scripts/train_fingerspelling.py --personal --init runs/fingerspell-20261026/best.pt --data ~/Downloads/asl-fingerspelling.zip

Every 4th practice spelling is held out, and the result is installed only if it reads those better.

The model is installed as backend/assets/fingerspell/fingerspell.onnx (+ .json); the app uses it after a
restart. With --install-if-better it replaces an installed model only when its CER is lower (the old one goes
to previous/). Needs: pip install -r scripts/requirements-sign-training.txt
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

from app.vision import fingerspell as F  # noqa: E402

SOURCE_FPS = 30.0  # the Kaggle recordings
TRAIN_FPS = 15.0  # kept in memory; augmentation resamples it to about 10-20 frames a second (the app sends 12)
_PARTS = [("left_hand", range(21)), ("right_hand", range(21)), ("pose", (0, 11, 12))]
COLUMNS = [f"{a}_{part}_{i}" for part, idx in _PARTS for i in idx for a in ("x", "y")]
METADATA = ("train.csv", "supplemental_metadata.csv")


# ------------------------------------------------------------------ step 1: keep only what the reader uses
class Source:
    """The Kaggle folder or its zip, read the same way."""

    def __init__(self, path: Path):
        self.path = Path(path).expanduser()
        self.zip = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None
        names = set(self.zip.namelist()) if self.zip else None
        self.has = (lambda n: n in names) if self.zip else (lambda n: (self.path / n).exists())

    def text(self, name: str) -> str:
        return self.zip.read(name).decode() if self.zip else (self.path / name).read_text()

    def parquet(self, name: str, tmp: Path):
        """A local path to read with pyarrow: unpacked one at a time from the zip (parquet needs to seek)."""
        if not self.zip:
            return self.path / name
        out = tmp / Path(name).name
        with self.zip.open(name) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
        return out


def read_recordings(path: Path) -> np.ndarray:
    """One parquet file -> its rows as (sequence_id, frame, 45 points x 2) arrays."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["sequence_id", "frame", *COLUMNS])
    seq = t["sequence_id"].to_numpy()
    frame = t["frame"].to_numpy()
    xy = np.stack([t[c].to_numpy(zero_copy_only=False) for c in COLUMNS], 1).astype(np.float32)
    order = np.lexsort((frame, seq))
    return seq[order], xy[order].reshape(len(seq), F.N_RAW, 2)


def prepare(src: Source, cache: Path, max_files: int = 0) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for meta in METADATA:
        if src.has(meta):
            rows += list(csv.DictReader(io.StringIO(src.text(meta))))
    if not rows:
        raise SystemExit(f"{src.path} has no train.csv; --data should be asl-fingerspelling.zip or its unzipped folder")
    files = sorted({r["path"] for r in rows})
    if max_files:
        files = files[:max_files]
    todo = [f for f in files if not (cache / (Path(f).stem + ".npz")).exists()]
    print(f"{len(files) - len(todo)} of {len(files)} landmark files already prepared in {cache}", flush=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        for n, name in enumerate(todo, 1):
            if not src.has(name):
                print(f"missing {name}", file=sys.stderr)
                continue
            local = src.parquet(name, Path(tmp))
            seq, raw = read_recordings(local)
            if local.parent == Path(tmp):
                local.unlink()
            ids, starts = np.unique(seq, return_index=True)
            out = cache / (Path(name).stem + ".npz")
            np.savez(str(out) + ".tmp.npz", raw=raw.astype(np.float16), ids=ids, starts=starts)
            os.replace(str(out) + ".tmp.npz", out)
            left = (time.time() - t0) / n * (len(todo) - n)
            print(f"prepared {n}/{len(todo)} files ({len(ids)} recordings in {name}), about {left / 60:.0f} min left", flush=True)
    keep = {Path(f).stem for f in files}
    return [r for r in rows if Path(r["path"]).stem in keep]


def load(cache: Path, rows: list[dict], chars: list[str]) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """(raw frames at TRAIN_FPS, label ids, participant) for every recording with a usable hand."""
    index = {c: i + 1 for i, c in enumerate(chars)}  # 0 is the CTC blank
    by_file: dict[str, list[dict]] = {}
    for r in rows:
        by_file.setdefault(Path(r["path"]).stem, []).append(r)
    step = max(1, round(SOURCE_FPS / TRAIN_FPS))
    out, skipped = [], 0
    for stem, recs in by_file.items():
        f = cache / f"{stem}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        raw, ids, starts = z["raw"], z["ids"], z["starts"]
        ends = np.append(starts[1:], len(raw))
        where = {int(i): (s, e) for i, s, e in zip(ids, starts, ends)}
        for r in recs:
            span = where.get(int(r["sequence_id"]))
            label = np.array([index[c] for c in r["phrase"] if c in index], np.int64)
            if span is None or not len(label):
                continue
            clip = raw[span[0]:span[1]:step]
            hands = F._hand_seen(clip[:, :21].astype(np.float32)) | F._hand_seen(clip[:, 21:42].astype(np.float32))
            if hands.sum() < len(label):  # too few frames with a hand to hold the letters
                skipped += 1
                continue
            out.append((clip, label, r["participant_id"]))
    print(f"{len(out)} recordings loaded ({skipped} skipped: too few frames with a hand for their letters)", flush=True)
    return out


def train_aspect(cache: Path, per_file: int = 50) -> float | None:
    """Median frame height / width (fingerspell.frame_aspect) of the prepared training recordings, so the app can make
    its camera's picture look like theirs."""
    found = []
    for f in sorted(cache.glob("*.npz")):
        z = np.load(f)
        raw, starts = z["raw"], z["starts"]
        ends = np.append(starts[1:], len(raw))
        for s, e in list(zip(starts, ends))[:per_file]:
            a = F.frame_aspect(raw[s:e].astype(np.float32))
            if a:
                found.append(a)
    return round(float(np.median(found)), 4) if found else None


def measure_aspect(cache: Path) -> int:
    """Add train_aspect to the installed model's .json (models trained before it was recorded)."""
    a = train_aspect(cache)
    if a is None:
        raise SystemExit(f"No prepared recordings with shoulders in {cache}")
    print(f"Training videos: frame height / width about {a:.2f} ({'tall' if a > 1 else 'wide'})")
    info_path = BACKEND / "assets" / "fingerspell" / F.INFO_FILE
    if info_path.exists():
        info = json.loads(info_path.read_text())
        info["train_aspect"] = a
        info_path.write_text(json.dumps(info, indent=1))
        print(f"Added to {info_path}. Restart the backend to use it.")
    return 0


# ------------------------------------------------------------------ step 2: train
def augment(raw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Different speeds (about 10-20 frames a second), camera aspect ratios, tilts and positions."""
    raw = raw.astype(np.float32)
    rate = rng.uniform(0.67, 1.33)
    idx = np.round(np.arange(0, len(raw) - 0.5, rate)).astype(int).clip(0, len(raw) - 1)
    raw = raw[idx]
    centre = np.nanmean(raw.reshape(-1, 2), axis=0) if np.isfinite(raw).any() else np.array([0.5, 0.5])
    a = rng.uniform(-0.25, 0.25)
    sx = math.exp(rng.uniform(-0.35, 0.35))
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    raw = ((raw - centre) * np.array([sx, 1.0], np.float32)) @ rot.T * rng.uniform(0.8, 1.2) + centre
    raw = raw + rng.uniform(-0.1, 0.1, 2).astype(np.float32)
    if rng.random() < 0.5:  # a few frames where the hand was lost
        lost = rng.random(len(raw)) < 0.05
        raw[lost, :42] = np.nan
    return raw


PAD_FRAMES = 64
MAX_FRAMES = 384  # longer recordings are cut (about 25 seconds at 15 frames a second); a few are much longer


def batches(data, size: int, rng: np.random.Generator | None):
    order = rng.permutation(len(data)) if rng is not None else np.arange(len(data))
    for i in range(0, len(order), size):
        items = [data[j] for j in order[i:i + size]]
        xs = [F.features(augment(c, rng) if rng is not None else c.astype(np.float32))[:MAX_FRAMES] for c, _, _ in items]
        # padded to a multiple of PAD_FRAMES: every new batch length makes the GPU (MPS) build and keep another graph,
        # which used gigabytes of memory and filled the disk with its cache
        T = -(-max(len(x) for x in xs) // PAD_FRAMES) * PAD_FRAMES
        x = np.zeros((len(xs), T, F.N_FEATURES), np.float32)
        mask = np.zeros((len(xs), T), bool)
        for k, f in enumerate(xs):
            x[k, :len(f)] = f
            mask[k, :len(f)] = True
        yield x, mask, [lab for _, lab, _ in items]


def build_model(n_out: int, dim: int, layers: int):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.expand = nn.Linear(dim, 2 * dim)
            self.conv = nn.Conv1d(dim, dim, 11, padding=5, groups=dim)
            self.bn = nn.BatchNorm1d(dim)
            self.out = nn.Linear(dim, dim)
            self.drop = nn.Dropout(0.1)

        def forward(self, x, keep):
            y = nn.functional.glu(self.expand(self.norm(x)), dim=-1) * keep
            y = self.bn(self.conv(y.transpose(1, 2))).transpose(1, 2)
            return x + self.drop(self.out(nn.functional.silu(y)))

    class AttentionBlock(nn.Module):
        """Pre-norm self-attention + feed-forward, written out so it exports to ONNX for any number of frames."""

        def __init__(self, heads: int = 4):
            super().__init__()
            self.heads = heads
            self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
            self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * dim, dim))
            self.drop = nn.Dropout(0.1)

        def forward(self, x, mask):
            b = x.shape[0]
            q, k, v = self.qkv(self.norm1(x)).reshape(b, -1, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) * (dim // self.heads) ** -0.5
            if mask is not None:
                att = att.masked_fill(~mask[:, None, None, :], float("-inf"))
            y = (att.softmax(-1) @ v).transpose(1, 2).reshape(b, -1, dim)
            x = x + self.drop(self.proj(y))
            return x + self.drop(self.ff(self.norm2(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F.N_FEATURES, dim), nn.LayerNorm(dim))
            self.blocks = nn.ModuleList()
            for i in range(layers):
                self.blocks.append(ConvBlock())
                if i % 3 == 2:
                    self.blocks.append(AttentionBlock())
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.1), nn.Linear(dim, n_out))

        def forward(self, x, mask=None):
            keep = (mask if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool, device=x.device))
            keep = keep[..., None].to(x.dtype)
            h = self.inp(x)
            for b in self.blocks:
                if isinstance(b, ConvBlock):
                    h = b(h, keep)
                else:
                    h = b(h, mask)
            return self.head(h)

    return Net()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(model, data, chars, device) -> tuple[float, list[tuple[str, str]]]:
    import torch

    model.eval()
    errors, total, samples = 0, 0, []
    with torch.no_grad():
        for x, mask, labels in batches(data, 64, None):
            logits = model(torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)).float().cpu().numpy()
            for k, lab in enumerate(labels):
                got, _ = F.greedy_decode(logits[k, :mask[k].sum()], chars)
                want = "".join(chars[i - 1] for i in lab)
                errors += edit_distance(got, want)
                total += len(want)
                if len(samples) < 8:
                    samples.append((want, got))
    model.train()
    return errors / max(1, total), samples


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="asl-fingerspelling.zip or its unzipped folder")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "fingerspell")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / f"fingerspell-{time.strftime('%Y%m%d')}")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hours", type=float, default=0, help="stop training after this long (0 = run all epochs)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--val-signers", type=int, default=6, help="participants kept out of training to measure CER")
    ap.add_argument("--max-files", type=int, default=0, help="use only this many landmark files (a quick test)")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--init", type=Path, help="start from these weights (a best.pt from an earlier run) instead of from scratch")
    ap.add_argument("--from-checkpoint", type=Path,
                    help="no training: export and install the weights in this best.pt (e.g. after a run was interrupted)")
    ap.add_argument("--measure-aspect", action="store_true",
                    help="only measure the training videos' camera shape from --cache and add it to the installed model")
    ap.add_argument("--install-if-better", action="store_true",
                    help="install only if its CER is lower than the installed model's (the replaced one goes to previous/)")
    ap.add_argument("--personal", type=Path, nargs="?", const=BACKEND / "data" / "spelling_practice",
                    help="fine-tune the installed reader on your own practice spellings (the call page's Practice "
                         "button saves them in backend/data/spelling_practice); needs --init, the run's best.pt")
    ap.add_argument("--mine-only", action="store_true", help="with --personal: no Kaggle recordings mixed in (not advised)")
    args = ap.parse_args(argv)

    if args.measure_aspect:
        return measure_aspect(args.cache)
    if args.personal:
        return personal(args)
    if args.data is None:
        ap.error("--data is required (or --personal, --measure-aspect)")
    src = Source(args.data)
    rows = prepare(src, args.cache, args.max_files)
    if args.prepare_only:
        return 0
    chars_map = json.loads(src.text("character_to_prediction_index.json"))
    chars = [c for c, _ in sorted(chars_map.items(), key=lambda kv: kv[1])]

    import torch

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    data = load(args.cache, rows, chars)
    signers = sorted({p for _, _, p in data}, key=lambda p: (sum(q == p for _, _, q in data), p))
    val_ids = set(signers[:args.val_signers]) if len(signers) > args.val_signers else set()
    train = [d for d in data if d[2] not in val_ids]
    val = [d for d in data if d[2] in val_ids] or data[: max(1, len(data) // 20)]
    print(f"train {len(train)} recordings, validation {len(val)} from {len(val_ids) or 'no separate'} signers, "
          f"{len(chars)} characters, device {device}", flush=True)

    model = build_model(len(chars) + 1, args.dim, args.layers).to(device)
    start = args.from_checkpoint or args.init
    if start:  # an earlier run's best weights: training is saved as it goes, so an interrupted run is not lost
        model.load_state_dict(torch.load(start, map_location=device))
        print(f"Weights from {start}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps, warm = args.epochs * steps_per_epoch, min(1000, steps_per_epoch)
    budget = args.hours * 3600 or float("inf")
    t0, step, best, best_state = time.time(), 0, float("inf"), None
    args.out.mkdir(parents=True, exist_ok=True)
    epoch = 0
    if args.from_checkpoint:
        best, _ = evaluate(model, val, chars, device)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"validation CER {best:.3f}", flush=True)
    elif args.init:  # only weights that beat the ones we started from are kept
        best, _ = evaluate(model, val, chars, device)
        print(f"starting validation CER {best:.3f}", flush=True)
    for epoch in range(1, 0 if args.from_checkpoint else args.epochs + 1):
        seen, loss_sum = 0, 0.0
        for x, mask, labels in batches(train, args.batch, rng):
            progress = max(step / total_steps, (time.time() - t0) / budget)
            if progress >= 1:
                break
            lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * progress))
            for g in opt.param_groups:
                g["lr"] = lr
            logits = model(torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device))
            logp = logits.float().log_softmax(-1).transpose(0, 1)
            if device == "mps":  # CTC loss runs on the CPU there
                logp = logp.cpu()
            loss = ctc(logp, torch.from_numpy(np.concatenate(labels)), torch.from_numpy(mask.sum(1)),
                       torch.tensor([len(lab) for lab in labels]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            seen += 1
            loss_sum += loss.item()
        if not seen:
            break
        cer, samples = evaluate(model, val, chars, device)
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch}: loss {loss_sum / seen:.3f}, validation CER {cer:.3f} ({mins:.0f} min)", flush=True)
        for want, got in samples[:3]:
            print(f"    {want!r} -> {got!r}")
        if cer < best:
            best, best_state = cer, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out / "best.pt")
        if device == "mps":
            torch.mps.empty_cache()
        if (time.time() - t0) >= budget:
            break
    if best_state is None:
        raise SystemExit("No round beat the starting weights; nothing saved or installed." if args.init else "No training happened.")

    info = {"input": F.INPUT, "chars": chars, "train_aspect": train_aspect(args.cache),
            "version": f"fingerspell-{time.strftime('%Y%m%d-%H%M')}",
            "report": {"val_cer": round(best, 4), "train_recordings": len(train), "val_recordings": len(val),
                       "val_signers": len(val_ids), "epochs": epoch, "minutes": round((time.time() - t0) / 60)}}
    dest = BACKEND / "assets" / "fingerspell"
    old = None
    try:
        old = json.loads((dest / F.INFO_FILE).read_text())["report"]["val_cer"]
    except (OSError, ValueError, KeyError):
        pass
    install = not args.no_install
    if args.install_if_better and old is not None and not best < old:
        print(f"Not installing: CER {best:.3f} is not lower than the installed model's {old:.3f}. The new one is in {args.out}.")
        install = False
    export(model, best_state, val[0][0], info, args.out, install)
    return 0


def load_personal(folder: Path, chars: list[str], aspect: float | None) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Practice spellings (<word>__<time>.npy, holistic landmarks as the app records them) as training recordings:
    made into what the reader sees in the app (hands by arm, camera shape matched), labelled with their word."""
    index = {c: i + 1 for i, c in enumerate(chars)}
    out = []
    for f in sorted(Path(folder).glob("*__*.npy")):
        word = f.name.split("__")[0]
        label = np.array([index[c] for c in word if c in index], np.int64)
        hol = np.load(f).astype(np.float32)
        raw = F.match_aspect(F.raw_from_holistic(F.reslot_by_arm(hol)), aspect)
        if len(label) and (F._hand_seen(raw[:, :21]) | F._hand_seen(raw[:, 21:42])).sum() >= len(label):
            out.append((raw, label, word))
    return out


def personal(args) -> int:
    """Fine-tune the installed reader on the signer's own practice spellings, mixed with Kaggle recordings (with
    --data) so it keeps the rest of the alphabet. Installs only if it reads held-out practice spellings better."""
    import torch

    dest = BACKEND / "assets" / "fingerspell"
    try:
        installed = json.loads((dest / F.INFO_FILE).read_text())
    except (OSError, ValueError):
        raise SystemExit(f"No installed reader in {dest}: train one first.") from None
    if not args.init:
        raise SystemExit("--personal needs --init <the run's best.pt> (for example runs/fingerspell-20261026/best.pt): "
                         "the installed .onnx cannot be trained further.")
    if not args.data and not args.mine_only:
        raise SystemExit("--personal needs --data (the Kaggle asl-fingerspelling zip or folder): its recordings are mixed in so "
                         "the reader keeps every other letter and word. Without them it would learn to read everything as "
                         "your practice words; --mine-only does that anyway.")
    chars, aspect = installed["chars"], installed.get("train_aspect")
    mine = load_personal(args.personal, chars, aspect)
    words = sorted({w for _, _, w in mine})
    if len(mine) < 8:
        raise SystemExit(f"Only {len(mine)} practice spellings in {args.personal}: spell at least 8 (better 20+) with "
                         "the Practice button on the call page first.")
    # every 4th spelling of each word is held out to measure the gain
    held, train_mine = [], []
    for w in words:
        same = [d for d in mine if d[2] == w]
        out = set(range(3, len(same), 4)) or ({len(same) - 1} if len(same) >= 2 else set())
        held += [d for i, d in enumerate(same) if i in out]
        train_mine += [d for i, d in enumerate(same) if i not in out]
    if not held:
        raise SystemExit("Spell each word at least twice, so some spellings can be held out to check the gain.")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    replay, kaggle_val = [], []
    if args.data:  # the rest of the alphabet, from other signers, so the reader does not forget it
        src = Source(args.data)
        rows = prepare(src, args.cache, args.max_files)
        data = load(args.cache, rows, chars)
        pick = rng.permutation(len(data))
        replay = [data[i] for i in pick[: 6 * 8 * len(train_mine)]]
        kaggle_val = [data[i] for i in pick[-300:]]
    print(f"{len(mine)} practice spellings of {len(words)} words ({', '.join(words)}): {len(train_mine)} to train on, "
          f"{len(held)} held out; {len(replay)} Kaggle recordings mixed in; device {device}", flush=True)
    model = build_model(len(chars) + 1, args.dim, args.layers).to(device)
    model.load_state_dict(torch.load(args.init, map_location=device))
    before, samples = evaluate(model, held, chars, device)
    kaggle_before = evaluate(model, kaggle_val, chars, device)[0] if kaggle_val else None
    print(f"before: your held-out spellings CER {before:.3f}" + (f", other signers {kaggle_before:.3f}" if kaggle_val else ""))
    for want, got in samples[:4]:
        print(f"    {want!r} -> {got!r}")
    lr = args.lr if args.lr != 1.5e-3 else 3e-4  # gentler than training from scratch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    epochs = args.epochs if args.epochs != 40 else 12
    best, best_state, t0 = before, None, time.time()
    for epoch in range(1, epochs + 1):
        seen, loss_sum = 0, 0.0
        for x, mask, labels in batches(train_mine * 8 + replay, args.batch, rng):
            logits = model(torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device))
            logp = logits.float().log_softmax(-1).transpose(0, 1)
            if device == "mps":
                logp = logp.cpu()
            loss = ctc(logp, torch.from_numpy(np.concatenate(labels)), torch.from_numpy(mask.sum(1)),
                       torch.tensor([len(lab) for lab in labels]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            seen += 1
            loss_sum += loss.item()
        cer, samples = evaluate(model, held, chars, device)
        other = evaluate(model, kaggle_val, chars, device)[0] if kaggle_val else None
        print(f"epoch {epoch}: loss {loss_sum / max(1, seen):.3f}, your held-out spellings CER {cer:.3f}"
              + (f", other signers {other:.3f}" if other is not None else "") + f" ({(time.time() - t0) / 60:.0f} min)", flush=True)
        for want, got in samples[:2]:
            print(f"    {want!r} -> {got!r}")
        # better for you, without getting much worse for everything else
        if cer < best and (other is None or other <= kaggle_before + 0.03):
            best, best_state = cer, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, args.out / "personal.pt")
    if best_state is None:
        print(f"Not installing: no epoch read your held-out spellings better than {before:.3f}. Practise more words, "
              "or add --data so it keeps the rest of the alphabet.")
        return 0
    info = {**installed, "version": f"{installed.get('version', 'fingerspell')}+personal-{time.strftime('%Y%m%d-%H%M')}",
            "personal": {"words": words, "spellings": len(mine), "held_out": len(held), "cer_before": round(before, 4),
                         "cer_after": round(best, 4), "epochs": epochs, "with_other_signers": bool(replay)}}
    print(f"Your held-out spellings: CER {before:.3f} -> {best:.3f}")
    export(model, best_state, held[0][0], info, args.out, not args.no_install)
    return 0


def export(model, state, clip: np.ndarray, info: dict, out: Path, install: bool) -> None:
    """Save the weights as ONNX (checked against PyTorch) with its .json in `out`, and install them in the app."""
    import torch

    model.load_state_dict(state)
    model.eval().cpu()
    onnx_path = out / F.MODEL_FILE
    x = F.features(clip.astype(np.float32))[None]
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    torch.onnx.export(model, (torch.from_numpy(x),), str(onnx_path), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {1: "frames"}, "logits": {1: "frames"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"x": x})[0]
    if np.abs(got - ref).max() > 1e-2:
        raise SystemExit(f"ONNX export disagrees with PyTorch (max difference {np.abs(got - ref).max():.4f}); not installing")
    (out / F.INFO_FILE).write_text(json.dumps(info, indent=1))
    print(f"Saved {onnx_path}")
    if not install:
        return
    dest = BACKEND / "assets" / "fingerspell"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / F.MODEL_FILE).exists():
        (dest / "previous").mkdir(exist_ok=True)
        for f in (F.MODEL_FILE, F.INFO_FILE):
            if (dest / f).exists():
                shutil.copy2(dest / f, dest / "previous" / f)
    shutil.copy2(onnx_path, dest / F.MODEL_FILE)
    shutil.copy2(out / F.INFO_FILE, dest / F.INFO_FILE)
    print(f"Installed in {dest}. Restart the backend to use it.")

if __name__ == "__main__":
    raise SystemExit(main())
