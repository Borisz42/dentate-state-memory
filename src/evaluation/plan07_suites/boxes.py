"""Loader for the Kim & Schuster entity-tracking boxes data (GPL-3.0; plan08 RA3, dev-only diagnostic).

Variants: base, AltForms, AmbiRef, MoveContents, NumOps. Each dev row holds ``sentence`` (the context, then the final
probe clause ``Box k contains ...`` or ``Box k is empty.``), ``sentence_masked``, ``masked_content`` (the gold clause
with a placeholder), ``sample_id`` and ``numops``. The loader turns a row into a ``BoxesItem``: context text (the
sentence minus the final probe clause), box id, gold set of contents, numops and variant.

Dev files only (G16): a file whose name is not ``dev-t5.jsonl`` is refused. The data stays in the gitignored
``external/boxes`` folder (the authors ask that it is never copied uncompressed into tracked files).

This module is deliberately not registered in ``PLAN07_SUITES``: that registry is scanned by the G14 audit, which would
then flag the variant names in Dentate modules, and the boxes data is a diagnostic, not a benchmark suite.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DEV_FILE = "dev-t5.jsonl"
PLACEHOLDER = "<extra_id_0>"

VARIANT_DIRS: dict[str, str] = {
    "base": "t5_boxes_nso_exp2_max3",
    "AltForms": "t5_boxes_nso_exp2_max3_alt_forms_train",
    "AmbiRef": "t5_boxes_nso_exp2_max3_ambiref",
    "MoveContents": "t5_boxes_nso_exp2_max3_move_contents",
    "NumOps": "t5_boxes_nso_numops_trainlen=2_exp2_max3",
}
VARIANTS: tuple[str, ...] = tuple(VARIANT_DIRS)

_PROBE_RE = re.compile(r"(?:(?<=\. )|^)Box (\d+) (?:contains|is) [^.]*\.\s*$")
_MASKED_BOX_RE = re.compile(r"Box (\d+) " + re.escape(PLACEHOLDER))


@dataclass(frozen=True, slots=True)
class BoxesItem:
    variant: str
    sample_id: int
    numops: int
    box_id: int
    context_text: str
    gold: frozenset[str]
    row_index: int

    @property
    def is_empty(self) -> bool:
        return not self.gold


def norm_object(text: str) -> str:
    """Lower-cased object phrase without leading article ('the big cash' -> 'big cash')."""
    t = re.sub(r"\s+", " ", str(text or "").strip().lower()).strip(" .")
    return re.sub(r"^(?:the|a|an)\s+", "", t)


def split_probe(sentence: str) -> tuple[str, str, int]:
    """(context text, final probe clause, probe box id). The context ends where the last clause starts."""
    m = _PROBE_RE.search(sentence)
    if m is None:
        raise ValueError("no final probe clause 'Box k contains ...' / 'Box k is empty.' in the sentence")
    return sentence[: m.start()].rstrip(), sentence[m.start():].strip(), int(m.group(1))


def parse_gold(masked_content: str) -> frozenset[str]:
    """Gold contents of a masked clause: '<extra_id_0> contains the a and the b' -> {a, b}; 'is empty' -> {}."""
    body = str(masked_content).replace(PLACEHOLDER, "").strip()
    if re.fullmatch(r"is empty\.?", body):
        return frozenset()
    m = re.fullmatch(r"contains (.+?)\.?", body)
    if m is None:
        raise ValueError("masked content is neither 'contains ...' nor 'is empty'")
    return frozenset(norm_object(p) for p in re.split(r"\s+and\s+(?=the\b)", m.group(1)) if norm_object(p))


def parse_row(variant: str, row: dict, row_index: int = -1) -> BoxesItem:
    context, _clause, box_id = split_probe(row["sentence"])
    mm = _MASKED_BOX_RE.search(row["sentence_masked"])
    if mm is None or int(mm.group(1)) != box_id:
        raise ValueError("probe box of 'sentence' and 'sentence_masked' disagree")
    return BoxesItem(
        variant=variant, sample_id=int(row["sample_id"]), numops=int(row["numops"]), box_id=box_id,
        context_text=context, gold=parse_gold(row["masked_content"]), row_index=row_index,
    )


def dev_path(root: Path | str, variant: str) -> Path:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"unknown boxes variant {variant!r}; known: {', '.join(VARIANTS)}")
    return Path(root) / VARIANT_DIRS[variant] / DEV_FILE


def iter_items(path: Path | str, variant: str) -> Iterator[BoxesItem]:
    """Items of one dev jsonl in file order. Refuses any file that is not a dev split (G16)."""
    p = Path(path)
    if p.name != DEV_FILE:
        raise ValueError(f"boxes loader is dev-only (G16): refusing {p.name!r}, expected {DEV_FILE!r}")
    with p.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                yield parse_row(variant, json.loads(line), i)


def load_variant(root: Path | str, variant: str) -> list[BoxesItem]:
    return list(iter_items(dev_path(root, variant), variant))
