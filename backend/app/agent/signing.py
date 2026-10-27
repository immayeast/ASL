"""Turning the agent's reply into ASL the page can show.

The agent writes its reply as an ASL gloss: a list of vocabulary labels in signing order
(for example ``["HELLO", "MY", "NAME", "FS:SAM"]``). :func:`plan_signs` turns that into a
"sign plan" the page plays one item at a time:

* ``sign`` - a vocabulary sign. If a reference recording exists for it (see
  :class:`SignLibrary`) the page animates its hand landmarks; otherwise it shows the gloss
  and the vocabulary's production hint.
* ``fingerspell`` - anything outside the vocabulary (names, words without a sign here) is
  spelled letter by letter, which is what a signer does with an unknown word.

Reference recordings are landmark sequences (no video) stored as
``<data_dir>/sign_refs/<LABEL>.json``. ``scripts/export_sign_refs.py`` creates them from
Google's ASL Signs landmark dataset; without them every sign falls back to its gloss card.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

FS_PREFIX = "FS:"
_LABEL_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def normalize(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def word_index(vocab: dict) -> dict[str, str]:
    """English word or label (normalized) -> vocabulary label, including aliases."""
    idx: dict[str, str] = {}
    for s in vocab["signs"]:
        for key in (s["label"], s["english"], *s.get("aliases", [])):
            idx.setdefault(normalize(key), s["label"])
    return idx


def extend_vocabulary(vocab: dict, signs: list[tuple[str, str]]) -> dict:
    """``vocab`` plus every (label, english) the sign recognizer knows, so the agent can understand, correct to and
    sign back all of them, not only the app's small hand-written vocabulary (which keeps its hints and aliases)."""
    out = {**vocab, "signs": list(vocab["signs"])}
    known = set(word_index(vocab))
    for label, english in signs:
        if label in vocab["by_label"] or normalize(label) in known or not _LABEL_RE.match(label):
            continue
        out["signs"].append({"label": label, "english": english.replace("_", " ")})
        known.add(normalize(label))
    out["by_label"] = {s["label"]: s for s in out["signs"]}
    return out


def letters(word: str) -> list[str]:
    return [c for c in word.upper() if "A" <= c <= "Z" or "0" <= c <= "9"]


class SignLibrary:
    """Reference landmark recordings for vocabulary signs, loaded on demand and cached."""

    def __init__(self, ref_dir: Path):
        self.ref_dir = ref_dir
        self._cache: dict[str, dict | None] = {}

    def _path(self, label: str) -> Path | None:
        if not _LABEL_RE.match(label):
            return None
        return self.ref_dir / f"{label}.json"

    def has(self, label: str) -> bool:
        p = self._path(label)
        return bool(p and p.exists())

    def get(self, label: str) -> dict | None:
        if label in self._cache:
            return self._cache[label]
        p = self._path(label)
        ref = None
        if p and p.exists():
            try:
                ref = json.loads(p.read_text())
                if not isinstance(ref.get("frames"), list) or not ref["frames"]:
                    raise ValueError("no frames")
            except (OSError, ValueError) as e:
                log.warning("ignoring sign reference %s: %s", p, e)
                ref = None
        self._cache[label] = ref
        return ref

    def labels(self) -> list[str]:
        if not self.ref_dir.exists():
            return []
        return sorted(p.stem for p in self.ref_dir.glob("*.json") if _LABEL_RE.match(p.stem))


def plan_signs(gloss: list[str], vocab: dict, library: SignLibrary | None = None) -> list[dict]:
    """Gloss tokens -> playable items. Tokens may be labels, ``FS:word``, or plain English words;
    anything not in the vocabulary is fingerspelled. Empty or unspellable tokens are dropped."""
    idx = word_index(vocab)
    items: list[dict] = []
    for raw in gloss:
        tok = str(raw).strip()
        if not tok:
            continue
        if tok.upper().startswith(FS_PREFIX):
            word = tok[len(FS_PREFIX):]
        else:
            label = tok if tok in vocab["by_label"] else idx.get(normalize(tok))
            if label:
                s = vocab["by_label"][label]
                items.append({"kind": "sign", "label": label, "english": s["english"], "hint": s.get("hint"),
                              "has_reference": bool(library and library.has(label))})
                continue
            word = tok.replace("_", " ")
        spelled = letters(word)
        if spelled:
            items.append({"kind": "fingerspell", "word": word.strip().upper(), "letters": spelled})
    return items


# English words ASL does not sign (articles, the copula, most prepositions and auxiliaries)
_UNSIGNED = frozenset("""a an the is am are was were be been being to of for at on in by with as and or but so do does did
it its it's this that these those there here than then very just really can could would should will shall may might must
has have had i'm you're we're they're let's oh um""".split())


def gloss_from_text(text: str, vocab: dict) -> list[str]:
    """A crude English -> gloss fallback: every word in order, signed when it has a sign and fingerspelled when it
    is a content word without one (English-only words such as "the" or "is" are left out, as in ASL).
    Used only when the agent gave no gloss (the rule agent and LLM failures)."""
    idx = word_index(vocab)
    out: list[str] = []
    words = re.findall(r"[A-Za-z']+", text)
    i = 0
    while i < len(words):
        two = normalize(words[i] + (words[i + 1] if i + 1 < len(words) else ""))
        if i + 1 < len(words) and two in idx:  # "thank you" -> THANK_YOU
            out.append(idx[two])
            i += 2
            continue
        lab = idx.get(normalize(words[i]))
        if lab and (not out or out[-1] != lab):
            out.append(lab)
        elif not lab and words[i].lower() not in _UNSIGNED and len(words[i]) > 1:
            out.append(FS_PREFIX + words[i].upper().replace("'", ""))
        i += 1
    return out
