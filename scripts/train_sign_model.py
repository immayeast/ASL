"""Step 2 of training our own sign model: train on the extracted clips, report accuracy, install it in the app.

Two kinds of model (--arch):

* ``body`` (default): a new transformer that reads both hands, the upper body and the face (eyebrows, eyes,
  mouth), measured from the shoulders, plus each hand's shape relative to its wrist (see body_window() in
  backend/app/vision/sign_model.py). It is trained from scratch on your clips; the published asl-realtime
  model only acts as a teacher (distillation) on the signs both know, which gives it a head start without
  tying it to that model's inputs. Its signs are every sign with enough training clips.
* ``published``: keeps training the published model itself (same inputs: lips, dominant hand and arm) and adds
  new signs to it, keeping all of its original 250.

  python scripts/train_sign_model.py --clips data/sign_clips                 # body model: train, test, install
  python scripts/train_sign_model.py --clips data/sign_clips --arch published
  python scripts/train_sign_model.py --clips data/sign_clips --no-install    # just the report

Signs you corrected in a conversation (saved in backend/data/personal/ while "learn from my corrections" is on)
are added to the training clips and drawn --personal-weight times as often, so the model learns your signing. A
word you typed in becomes a new sign once it has --min-clips clips. Use --personal none to leave them out.

Accuracy is measured on the test split (signers kept out of training), next to the published model's on the
same clips. The model is installed as backend/assets/sign_model/asl_finetuned.onnx (+ .json); the app uses it
after a restart. Delete those two files to go back to the published model.
Needs: pip install -r scripts/requirements-sign-training.txt, and the published model installed
(scripts/download_sign_model.py) as the teacher.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sign_training.clips import BACKEND, KEEP, expand, has_depth, norm  # noqa: E402

from app.vision import sign_model as M  # noqa: E402

LIP_COLS = np.isin(KEEP, M.LIPS)
FACE_COLS = KEEP < M.LEFT_HAND0
HAND_COLS = np.isin(KEEP, np.concatenate((M.LEFT_HAND, M.RIGHT_HAND)))


def load_split(root: Path, split: str) -> list[tuple[np.ndarray, str, str]]:
    f = root / f"{split}.csv"
    if not f.exists():
        return []
    out = []
    with f.open(newline="") as fh:
        for r in csv.DictReader(fh):
            clip = np.load(root / split / r["file"])
            if len(clip) and clip.shape[1] == len(KEEP):
                out.append((clip.astype(np.float32), r["sign"], r["signer"]))
    return out


PREFIX_P = 0.25  # set from --prefix in main()


def augment(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random speed, trimming, frame drops, rotation/scale/stretch/shift, hand jitter, and sometimes no face. Hand
    depth (z, when the clip has it) is scaled with x/y and jittered like them. A share (PREFIX_P) of clips is cut to
    its first 45-75%, so the model also learns a sign from its beginning: the app reads a sign while it is still
    being signed and shows the word early when that guess is confident."""
    if len(clip) > 8 and rng.random() < PREFIX_P:
        clip = clip[:max(6, round(len(clip) * rng.uniform(0.45, 0.75)))]
    t = len(clip)
    idx = np.arange(0, t, rng.uniform(0.75, 1.33))
    cut = max(1, int(0.15 * len(idx)) + 1)
    a, b = int(rng.integers(0, cut)), int(rng.integers(0, cut))
    idx = idx[a: len(idx) - b] if len(idx) - a - b >= 4 else idx
    idx = idx[rng.random(len(idx)) > 0.1] if len(idx) > 8 else idx
    c = clip[np.clip(np.round(idx).astype(int), 0, t - 1)].copy()
    ang = np.deg2rad(rng.uniform(-12, 12))
    scale = rng.uniform(0.85, 1.15)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32) * scale
    rot[1] *= rng.uniform(0.9, 1.1)  # cameras differ in aspect ratio
    c[..., :2] = (c[..., :2] - 0.5) @ rot.T + 0.5 + rng.uniform(-0.06, 0.06, 2).astype(np.float32)
    if c.shape[-1] > 2:
        c[..., 2] *= scale
    c[:, HAND_COLS] += rng.normal(0, 0.003, c[:, HAND_COLS].shape).astype(np.float32)
    r = rng.random()
    if r < 0.15:
        c[:, FACE_COLS] = np.nan  # face not found (the app only runs the face model while a hand is up)
    elif r < 0.3:
        c[:, LIP_COLS] = np.nan
    return c


BODY_VERSION = 3  # set from --input in main()


def location_profiles(train, val, test, cls, p_val, p_test, y_val, y_test) -> dict:
    """Each sign's average location (sign_model.location_histogram) over its training clips, and the weight that gives
    the best val top-1 when the model's probabilities are reweighted by how well a clip's location matches (0: off)."""
    n = len(cls)
    prof = np.full((n, M.LOC_SIZE), 1e-3, np.float32)
    for clip, sign, _ in train:
        prof[cls[sign]] += M.location_histogram(expand(clip))
    half = M.LOC_SIZE // 2
    prof[:, :half] /= prof[:, :half].sum(axis=1, keepdims=True)
    prof[:, half:] /= prof[:, half:].sum(axis=1, keepdims=True)

    def top1(probs, hists, ys, w):
        if w <= 0:
            return topk(probs, ys, 1)
        hits = [int(np.argmax(M.location_rescore(pr, h, prof, w))) == t for pr, h, t in zip(probs, hists, ys)]
        return float(np.mean(hits)) if hits else float("nan")

    h_val = [M.location_histogram(expand(c)) for c, _, _ in val]
    scores = {w: top1(p_val, h_val, y_val, w) for w in (0.0, 0.25, 0.5, 1.0, 2.0)}
    best = max(scores, key=lambda w: (scores[w], -w))
    h_test = [M.location_histogram(expand(c)) for c, _, _ in test]
    print("Sign locations, val top-1 by weight: " + ", ".join(f"{w:g}: {v:.1%}" for w, v in scores.items())
          + (f"; using {best:g}" if best > 0 else "; not using them (no gain)"))
    return {"weight": best, "profiles": np.round(prof, 5).tolist(), "test_top1": top1(p_test, h_test, y_test, best)}


def windows(clips, body: bool, rng=None):
    """Student inputs (body or published layout) and, when ``body``, the teacher's published-layout inputs."""
    xs, ms, txs, tms = [], [], [], []
    for clip in clips:
        hol = expand(augment(clip, rng) if rng is not None else clip)
        xy, mask, _ = M.to_window(hol)
        if body:
            x, m, _ = M.body_window(hol, BODY_VERSION)
            xs.append(x)
            ms.append(m)
            txs.append(xy)
            tms.append(mask)
        else:
            xs.append(xy)
            ms.append(mask)
    s = (np.stack(xs), np.stack(ms))
    return s + ((np.stack(txs), np.stack(tms)) if body else s)


def topk(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    if not len(y):
        return float("nan")
    return float((np.argsort(-probs, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


def main(argv=None) -> int:
    import torch
    from sign_training.net import ExportModel, SignTransformer, from_tflite
    from torch.nn import functional as F

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, nargs="+", default=[Path("data/sign_clips")],
                    help="one or more clip folders from scripts/extract_sign_clips.py (e.g. ASL Citizen and asl-signs)")
    ap.add_argument("--arch", choices=("body", "published"), default="body")
    ap.add_argument("--input", choices=sorted(M.BODY_VERSIONS), default=M.BODY3_INPUT,
                    help="body model input: body-v3 (default) adds hand depth, hands touching and camera-shape "
                         "correction to body-v2's hand-to-face distances, facial expression and movement")
    ap.add_argument("--teacher", type=Path, default=BACKEND / "assets" / "sign_model" / M.MODEL_FILE,
                    help="the published model (TFLite)")
    ap.add_argument("--out", type=Path, default=Path("runs/sign_model"))
    ap.add_argument("--personal", default=str(BACKEND / "data" / "personal"),
                    help="folder of clips saved from your corrections in the app ('none' to leave them out)")
    ap.add_argument("--personal-weight", type=float, default=3.0, help="how much more often a personal clip is drawn")
    ap.add_argument("--prefix", type=float, default=0.25,
                    help="share of training clips cut to their beginning, for early recognition (0 = off)")
    ap.add_argument("--epochs", type=int, default=0, help="default: 80 for body, 40 for published; fewer for sets over 10,000 clips")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.0, help="default: 1e-3 for body, 2e-4 for published")
    ap.add_argument("--min-clips", type=int, default=4, help="training clips a sign needs to get a class")
    ap.add_argument("--distill", type=float, default=1.0, help="weight of learning from the published model")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-install", action="store_true")
    ap.add_argument("--install-if-better", action="store_true",
                    help="install only if test top-1 beats the installed model's (the replaced model is kept in previous/)")
    args = ap.parse_args(argv)
    body = args.arch == "body"
    global BODY_VERSION, PREFIX_P
    BODY_VERSION = M.BODY_VERSIONS[args.input]
    PREFIX_P = args.prefix
    epochs = args.epochs or (80 if body else 40)
    lr = args.lr or (1e-3 if body else 2e-4)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if not args.teacher.exists():
        raise SystemExit(f"{args.teacher} not found. Install the published model first: "
                         "python scripts/download_sign_model.py --file asl_fp32.tflite --signs signs.json")

    train, val, test = ([r for root in args.clips for r in load_split(root, s)] for s in ("train", "val", "test"))
    if not train:
        raise SystemExit(f"No training clips in {' '.join(map(str, args.clips))}. Run scripts/extract_sign_clips.py first.")
    flat = [r[0] for r in train + val + test]
    no_depth = sum(not has_depth(c) for c in flat)
    if body and BODY_VERSION >= 3 and no_depth:
        print(f"{no_depth} of {len(flat)} clips have no hand depth (extracted before body-v3); the model learns them "
              "from x/y only. Rerun scripts/extract_sign_clips.py on their folder to add it.")
    if args.personal != "none":
        known = {norm(s): s for s in {r[1] for r in train} | set(M.SIGNS)}
        mine = [(c, known.get(norm(s), norm(s)), "me") for c, s, _ in load_split(Path(args.personal), "train")]
        if mine:
            print(f"Adding {len(mine)} clips from your corrections ({args.personal})")
        train += mine
    counts = Counter(s for _, s, _ in train)
    enough = {s for s, n in counts.items() if n >= args.min_clips}
    new = sorted(s for s in enough if s not in M.SIGNS)
    old = [s for s in M.SIGNS if s in enough] if body else list(M.SIGNS)
    signs = old + new
    cls = {s: i for i, s in enumerate(signs)}
    old_idx = torch.tensor([M.SIGNS.index(s) for s in old])  # teacher class of each student class it knows
    train, val, test_all = ([r for r in d if r[1] in cls] for d in (train, val, test))
    print(f"{args.arch} model on {device}: {len(train)} training clips ({len({r[2] for r in train})} signers), "
          f"{len(val)} val, {len(test_all)} test; {len(signs)} signs ({len(old)} the published model knows, {len(new)} new)")
    if new:
        print(f"New signs: {' '.join(new)}")
    few = sorted(s for s, n in counts.items() if n < args.min_clips)
    if few:
        print(f"Left out, fewer than {args.min_clips} training clips: {' '.join(few)}")
    if not train:
        raise SystemExit(f"No sign has {args.min_clips} training clips; nothing to train.")

    if not args.epochs and len(train) > 10_000:  # big sets (asl-signs): about as many training steps, not 10x more
        epochs = max(12, round(epochs * 10_000 / len(train)))
        print(f"{epochs} epochs over {len(train)} clips (--epochs to change)")
    teacher = from_tflite(args.teacher).to(device).eval()
    if body:
        student = SignTransformer(num_classes=len(signs), hidden=256, layers=4, heads=4, ff=512, dropout=0.3,
                                  n_features=M.FEATURE_SIZES[BODY_VERSION])
    else:
        student = copy.deepcopy(teacher)
        old_head = student.head[1]
        student.head[1] = torch.nn.Linear(old_head.in_features, len(signs))
        with torch.no_grad():  # keep the published classes' weights; new classes start small
            student.head[1].weight[:250] = old_head.weight
            student.head[1].bias[:250] = old_head.bias
            student.head[1].weight[250:].normal_(0, 0.02)
            student.head[1].bias[250:] = old_head.bias.min()
    student.to(device)

    def predict(model, data, as_teacher=False):
        if not data:
            return np.zeros((0, len(signs)))
        xs, ms, txs, tms = windows([c for c, _, _ in data], body)
        if as_teacher:
            xs, ms = txs, tms
        model.eval()
        with torch.no_grad():
            return torch.cat([ExportModel(model)(torch.from_numpy(xs[i:i + 256]).to(device),
                                                 torch.from_numpy(ms[i:i + 256]).to(device)).cpu()
                              for i in range(0, len(xs), 256)]).numpy()

    head = list(student.head.parameters())
    rest = [p for n, p in student.named_parameters() if not n.startswith("head.")]
    head_lr = lr if body else lr * 5
    opt = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=0.05 if body else 0.01)
    steps = epochs * max(1, (len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, head_lr], total_steps=steps, pct_start=0.1)
    y_train = np.array([cls[s] for _, s, _ in train])
    y_val = np.array([cls[s] for _, s, _ in val])
    w = np.array([(args.personal_weight if who == "me" else 1.0) / np.sqrt(counts[s])  # rarer signs drawn more often
                  for _, s, who in train])
    w /= w.sum()
    best, best_acc, t0 = None, -1.0, time.time()
    for epoch in range(1, epochs + 1):
        student.train()
        order = rng.choice(len(train), size=len(train), p=w)
        total = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xs, ms, txs, tms = (torch.from_numpy(a).to(device) for a in windows([train[j][0] for j in b], body, rng))
            ms, tms = ms > 0.5, tms > 0.5
            y = torch.from_numpy(y_train[b]).to(device)
            logits = student(xs, ms)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            if args.distill > 0 and len(old):
                with torch.no_grad():  # the teacher's view of the signs both models know, renormalized
                    target = F.softmax(teacher(txs, tms)[:, old_idx.to(device)] / 2.0, dim=-1)
                loss = loss + args.distill * 4.0 * F.kl_div(F.log_softmax(logits[:, :len(old)] / 2.0, dim=-1), target,
                                                            reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        msg = f"epoch {epoch:3d}  loss {total / len(train):.3f}"
        if val:
            p = predict(student, val)
            acc = topk(p, y_val, 1)
            msg += f"  val top-1 {acc:.1%} top-5 {topk(p, y_val, 5):.1%}"
            if acc > best_acc:
                best, best_acc = copy.deepcopy(student.state_dict()), acc
        print(msg + f"  ({time.time() - t0:.0f} s)", flush=True)
    if best is not None:
        student.load_state_dict(best)

    # ---------------------------------------------------------------- report on signers it never trained on
    test = test_all
    y = np.array([cls[s] for _, s, _ in test], int)
    p = predict(student, test)
    known = np.array([s in M.SIGNS for _, s, _ in test], bool)
    early = [(c[:max(6, round(len(c) * 0.6))], s, who) for c, s, who in test]  # the first 60% of each sign
    p60 = predict(student, early)
    pt = predict(teacher, [r for r in test if r[1] in M.SIGNS], as_teacher=True) if known.any() else np.zeros((0, 250))
    yt = np.array([M.SIGNS.index(s) for _, s, _ in test if s in M.SIGNS], int)
    report = {
        "arch": args.arch, "signs": len(signs), "new_signs": new, "train_clips": len(train),
        "train_signers": len({r[2] for r in train}), "test_clips": len(test), "test_signers": len({r[2] for r in test}),
        "test_top1": topk(p, y, 1), "test_top5": topk(p, y, 5),
        "test_known_signs_top1": topk(p[known], y[known], 1), "test_known_signs_top5": topk(p[known], y[known], 5),
        "test_new_signs_top1": topk(p[~known], y[~known], 1), "test_new_signs_top5": topk(p[~known], y[~known], 5),
        "published_known_signs_top1": topk(pt, yt, 1), "published_known_signs_top5": topk(pt, yt, 5),
        "test_first60_top1": topk(p60, y, 1),
        "test_known_clips": int(known.sum()), "test_new_clips": int((~known).sum()),
    }
    location = None
    if body and val:  # where each sign is usually made relative to the face; kept only if it helps on held-out signers
        location = location_profiles(train, val, test, cls, predict(student, val), p, y_val, y)
        if location:
            report.update(test_top1_with_location=location["test_top1"], location_weight=location["weight"])
    pct = lambda v: "  n/a" if v != v else f"{100 * v:4.0f}%"  # noqa: E731
    print(f"""
Test split: {report['test_signers']} signers the model never trained on.
                                          top-1   top-5   clips
  Ours, all its {len(signs):3d} signs                 {pct(report['test_top1'])}   {pct(report['test_top5'])}   {len(y)}
  Ours, signs the published model knows   {pct(report['test_known_signs_top1'])}   {pct(report['test_known_signs_top5'])}   {int(known.sum())}
  Published model, same clips             {pct(report['published_known_signs_top1'])}   {pct(report['published_known_signs_top5'])}   {int(known.sum())}
  Ours, new signs                         {pct(report['test_new_signs_top1'])}   {pct(report['test_new_signs_top5'])}   {int((~known).sum())}
  Ours, from the first 60% of each sign   {pct(report['test_first60_top1'])}           {len(y)}
{f"  Ours, checked against sign locations   {pct(location['test_top1'])}           {len(y)}" + chr(10) if location else ""}(Ours chooses among {len(signs)} signs and the published model among 250, so compare with that in mind.)
""")

    # ---------------------------------------------------------------- export to ONNX and install
    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / M.FINETUNED_FILE
    device = "cpu"
    student.eval().cpu()
    export = ExportModel(student).eval()
    xs, ms, _, _ = windows([c for c, _, _ in (test or val or train)[:8]], body)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    torch.onnx.export(export, (torch.from_numpy(xs[:1]), torch.from_numpy(ms[:1])), str(onnx_path),
                      input_names=["x" if body else "xy", "mask"], output_names=["probs"], opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = export(torch.from_numpy(xs), torch.from_numpy(ms)).numpy()
    got = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: xs[i:i + 1], "mask": ms[i:i + 1]})[0] for i in range(len(xs))])
    if np.abs(got - ref).max() > 1e-3:
        raise SystemExit(f"ONNX export disagrees with PyTorch (max difference {np.abs(got - ref).max():.4f}); not installing")
    version = f"asl-{args.arch}-{len(signs)}-{time.strftime('%Y%m%d-%H%M')}"
    info = {"signs": signs, "version": version, "input": args.input if body else "published-v1", "report": report}
    if location and location["weight"] > 0:
        info["location"] = {"weight": location["weight"], "profiles": location["profiles"]}
    (args.out / M.FINETUNED_INFO).write_text(json.dumps(info, indent=1))
    print(f"Saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {args.out / M.FINETUNED_INFO}")
    dest = BACKEND / "assets" / "sign_model"
    old = None
    try:
        old = json.loads((dest / M.FINETUNED_INFO).read_text()).get("report", {}).get("test_top1")
    except (OSError, ValueError):
        pass
    new = report.get("test_top1")
    if args.install_if_better and old is not None and not (new is not None and new > old):
        print(f"Not installing: test top-1 {new} is not better than the installed model's {old:.3f}. "
              f"The new model is in {args.out}.")
        return 0
    if not args.no_install:
        if (dest / M.FINETUNED_FILE).exists():  # keep the model being replaced
            (dest / "previous").mkdir(exist_ok=True)
            for f in (M.FINETUNED_FILE, M.FINETUNED_INFO):
                if (dest / f).exists():
                    (dest / "previous" / f).write_bytes((dest / f).read_bytes())
        (dest / M.FINETUNED_FILE).write_bytes(onnx_path.read_bytes())
        (dest / M.FINETUNED_INFO).write_text(json.dumps(info, indent=1))
        print(f"Installed in {dest} (the model it replaced is in {dest / 'previous'}). Restart the backend to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
