"""Induced relation-pattern candidates from a single document (plan08 S4 I1-I3).

Library module (I1-I3 patterns, I4 clustering, I7 sampled label sets, I8 pruning / entity labels); the ingester
imports it only when an ``induce_*`` flag is on.
The functions take only the document text (G20: no query, answer, gold or suite name) and use only
spaCy (``en_core_web_sm``) and a general-English frequency table (G19: no LLM).

I1  Entity-anchored relation patterns: dependency paths between two mentions (named entities or
    noun-chunk heads) in one sentence: subject-verb-object ("found" for X founded Y) and
    verb + prepositional object ("move to"). Only content verbs are used; auxiliaries are skipped by
    POS tag. Passive verbs keep their surface participle ("founded by"), active verbs use the lemma.
I2  Noun-based patterns extracted on the whole document text (never on GLiNER micro-windows):
    appositive ("X, the director of Y" -> "director of"), possessive ("Y's founder X" and
    "X, Y's founder" -> "founder"), copular noun ("X is the capital of Y" -> "capital of") and
    parenthetical ("X (born in Z)" -> "born in").
I3  ``filter_generic``: data-driven generic-term filter. A pattern's head word (first word of the
    phrase) is scored by the log10 ratio of its share among this document's patterns to its
    general-English relative frequency. Words very common in English (be, have, make, ...) must be
    strongly over-represented in the document to survive; no hand-written verb or noun list exists.

I4  cluster_patterns: group by argument-type signature, embed (bge-small CPU, injectable), agglomerative cosine
    clustering; name = medoid (+ " or " + most frequent member).
I7  induce_label_set: first N pieces + deterministic random 5 % of the rest; frozen LabelSet with a hash.
I8  prune_core_relation_labels / induce_entity_labels.

Background frequency table provenance: the ``wordfreq`` Python package (version recorded at runtime by
``background_provenance()``; developed against wordfreq 3.1.1), ``wordfreq.zipf_frequency(word, "en")``.
Its English table is built by the package authors from a blend of Wikipedia, subtitles (OpenSubtitles,
SUBTLEX), news, books, web text, Twitter and Reddit, and Google Books; it is a general-English table and
contains no benchmark vocabulary. Zipf = log10(frequency per billion words); unknown words are 0.
"""

from __future__ import annotations

import threading

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence

_SPACY_MODEL = "en_core_web_sm"
_BATCH_CHARS = 4000  # characters of text per nlp.pipe item
_MAX_PIECE_CHARS = 100_000
_NLP_CACHE: dict[str, Any] = {}

# keyness = log10(relative frequency of the head word in this document / general-English relative
# frequency). DEFAULT_MIN_KEYNESS is a provisional default (1.0 = at least 10x over-represented); the value
# is chosen later on dev data in the E1 label-quality check, not tuned here.
DEFAULT_MIN_KEYNESS = 1.0
# Without document lemma statistics the share of pattern occurrences is compared instead (different units,
# so a stricter threshold is used); kept only so callers without stats do not break.
_FALLBACK_MIN_KEYNESS = 3.0
_BACKGROUND_FLOOR = 1e-9  # relative frequency assumed for words absent from the background table
_MAX_EXAMPLES = 3
_MAX_PHRASE_WORDS = 4

# spaCy entity label -> coarse argument type (a generic NER-scheme mapping, not domain vocabulary).
_COARSE_TYPE = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "LOC",
    "LOC": "LOC",
    "FAC": "LOC",
    "DATE": "DATE",
    "TIME": "DATE",
    "CARDINAL": "NUM",
    "QUANTITY": "NUM",
    "MONEY": "NUM",
    "PERCENT": "NUM",
    "ORDINAL": "NUM",
}
_OTHER = "OTHER"


@dataclass
class RelationPattern:
    phrase: str
    kind: str  # "verb" | "noun"
    head_types: Counter = field(default_factory=Counter)
    tail_types: Counter = field(default_factory=Counter)
    count: int = 0
    example_sentences: list[str] = field(default_factory=list)
    head: str = ""  # first word of the phrase (used by the I3 filter)
    score: float = 0.0  # keyness, set by filter_generic


def background_provenance() -> dict[str, str]:
    """Provenance record of the general-English frequency table."""
    try:
        import wordfreq

        version = str(getattr(wordfreq, "__version__", "") or _pkg_version("wordfreq"))
    except Exception:
        version = "unavailable"
    return {
        "package": "wordfreq",
        "version": version,
        "function": 'zipf_frequency(word, "en")',
        "sources": "Wikipedia, subtitles, news, books, web text, Twitter, Reddit (general English)",
    }


def _pkg_version(name: str) -> str:
    from importlib import metadata

    return metadata.version(name)


_NLP_LOCK = threading.Lock()


def _get_nlp() -> Any:
    nlp = _NLP_CACHE.get(_SPACY_MODEL)
    if nlp is None:
        with _NLP_LOCK:  # one load per process under concurrent callers
            nlp = _NLP_CACHE.get(_SPACY_MODEL)
            if nlp is None:
                import spacy

                nlp = spacy.load(_SPACY_MODEL)
                _NLP_CACHE[_SPACY_MODEL] = nlp
    return nlp


def _pieces(text: str) -> Iterator[str]:
    """Split text on line breaks into pieces of about ``_BATCH_CHARS`` characters."""
    buf: list[str] = []
    size = 0
    for line in text.split("\n"):
        while len(line) > _MAX_PIECE_CHARS:
            cut = line.rfind(" ", 0, _MAX_PIECE_CHARS)
            cut = cut if cut > 0 else _MAX_PIECE_CHARS
            if buf:
                yield "\n".join(buf)
                buf, size = [], 0
            yield line[:cut]
            line = line[cut:]
        if size + len(line) > _BATCH_CHARS and buf:
            yield "\n".join(buf)
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        joined = "\n".join(buf)
        if joined.strip():
            yield joined


class _Collector:
    def __init__(self) -> None:
        self.table: dict[tuple[str, str], RelationPattern] = {}

    def add(self, phrase: str, kind: str, head_type: str, tail_type: str, sentence: str, head: str) -> None:
        words = phrase.split()
        if not words or len(words) > _MAX_PHRASE_WORDS or not all(w.isalpha() for w in words):
            return
        key = (phrase, kind)
        pat = self.table.get(key)
        if pat is None:
            pat = RelationPattern(phrase=phrase, kind=kind, head=head or words[0])
            self.table[key] = pat
        pat.count += 1
        pat.head_types[head_type] += 1
        pat.tail_types[tail_type] += 1
        if len(pat.example_sentences) < _MAX_EXAMPLES:
            ex = sentence.strip()
            if ex and ex not in pat.example_sentences:
                pat.example_sentences.append(ex)


def _mentions(sent: Any, ents: list[Any], chunks: list[Any]) -> tuple[dict[int, str], dict[int, int]]:
    """Return (root token index -> coarse type, any token index -> mention root index)."""
    roots: dict[int, str] = {}
    span_of: dict[int, int] = {}
    for ent in ents:
        r = ent.root.i
        roots[r] = _COARSE_TYPE.get(ent.label_, _OTHER)
        for t in ent:
            span_of[t.i] = r
    for chunk in chunks:
        r = chunk.root
        if r.pos_ not in ("NOUN", "PROPN") or r.i in roots:
            continue
        if any(t.i in span_of for t in chunk if t.i == r.i):
            continue
        roots[r.i] = _OTHER
        for t in chunk:
            span_of.setdefault(t.i, r.i)
    return roots, span_of


def _verb_phrase(verb: Any, passive: bool) -> str:
    base = verb.lower_ if passive else verb.lemma_.lower()
    parts = [base]
    for child in verb.children:
        if child.dep_ == "prt":
            parts.append(child.lemma_.lower())
            break
    return " ".join(parts)


def _subject_of(verb: Any) -> Any | None:
    for child in verb.children:
        if child.dep_ in ("nsubj", "nsubjpass"):
            return child
    if verb.dep_ == "conj" and verb.head is not verb and verb.head.pos_ == "VERB":
        return _subject_of(verb.head)
    return None


def _pobj_of(prep: Any) -> Any | None:
    for child in prep.children:
        if child.dep_ == "pobj":
            return child
    return None


def _extract_verb_patterns(sent: Any, roots: dict[int, str], out: _Collector) -> None:
    text = sent.text
    for verb in sent:
        if verb.pos_ != "VERB":  # auxiliaries (AUX) and everything else are skipped by POS tag
            continue
        subj = _subject_of(verb)
        if subj is None or subj.i not in roots:
            continue
        passive = subj.dep_ == "nsubjpass" or any(c.dep_ == "auxpass" for c in verb.children)
        base = _verb_phrase(verb, passive)
        head_type = roots[subj.i]
        for child in verb.children:
            if child.dep_ in ("dobj", "obj") and child.i in roots:
                out.add(base, "verb", head_type, roots[child.i], text, verb.lemma_.lower())
            elif child.dep_ in ("prep", "agent"):
                obj = _pobj_of(child)
                if obj is not None and obj.i in roots:
                    out.add(f"{base} {child.lower_}", "verb", head_type, roots[obj.i], text, verb.lemma_.lower())


def _noun_with_of(noun: Any, roots: dict[int, str]) -> tuple[str, Any] | None:
    """Noun lemma plus optional preposition and the prepositional object mention."""
    for child in noun.children:
        if child.dep_ == "prep":
            obj = _pobj_of(child)
            if obj is not None and obj.i in roots:
                return f"{noun.lemma_.lower()} {child.lower_}", obj
    return None


def _extract_noun_patterns(sent: Any, roots: dict[int, str], span_of: dict[int, int], out: _Collector) -> None:
    text = sent.text
    for tok in sent:
        if tok.pos_ != "NOUN":
            continue
        head_ment = tok.head if tok.dep_ in ("appos", "compound") and tok.head.i in roots else None
        # copular noun: "X is the capital of Y"
        if tok.dep_ in ("attr", "acomp") and tok.head.pos_ == "AUX":
            subj = _subject_of_copula(tok.head)
            head_ment = subj if subj is not None and subj.i in roots else None
        lemma = tok.lemma_.lower()
        # appositive / copular with a prepositional object: "X, the director of Y"
        if head_ment is not None and tok.dep_ in ("appos", "attr"):
            res = _noun_with_of(tok, roots)
            if res is not None:
                phrase, obj = res
                out.add(phrase, "noun", roots[head_ment.i], roots[obj.i], text, lemma)
        # possessive: "Y's founder X", "X, Y's founder"
        if head_ment is not None:
            for child in tok.children:
                if child.dep_ == "poss" and child.i in roots:
                    out.add(lemma, "noun", roots[head_ment.i], roots[child.i], text, lemma)
    _extract_parentheticals(sent, roots, span_of, out)


def _subject_of_copula(aux: Any) -> Any | None:
    for child in aux.children:
        if child.dep_ == "nsubj":
            return child
    return None


def _extract_parentheticals(sent: Any, roots: dict[int, str], span_of: dict[int, int], out: _Collector) -> None:
    toks = list(sent)
    text = sent.text
    n = len(toks)
    i = 0
    while i < n:
        if toks[i].text != "(" or i == 0:
            i += 1
            continue
        j = i + 1
        while j < n and toks[j].text != ")":
            j += 1
        if j >= n:
            break
        before = toks[i - 1]
        head_root = span_of.get(before.i)
        if head_root is not None:
            words: list[str] = []
            tail_root = None
            for t in toks[i + 1 : j]:
                r = span_of.get(t.i)
                if r is not None:
                    tail_root = r
                    break
                if t.pos_ in ("DET", "PUNCT"):
                    continue
                words.append(t.lower_)
            if tail_root is not None and words:
                out.add(" ".join(words), "noun", roots[head_root], roots[tail_root], text, words[0])
        i = j + 1


@dataclass
class InducedPatterns:
    patterns: list[RelationPattern]
    lemma_counts: Counter  # lowercased lemma and surface form of every alphabetic token in the document
    token_total: int  # number of alphabetic tokens in the document


def extract_patterns(text: str, nlp: Any = None) -> list[RelationPattern]:
    """Extract I1 (verb) and I2 (noun) relation pattern candidates from the whole document text."""
    return extract_patterns_with_stats(text, nlp).patterns


def extract_patterns_with_stats(text: str, nlp: Any = None) -> InducedPatterns:
    """Like ``extract_patterns`` but also returns document lemma counts for the I3 filter."""
    lemmas: Counter = Counter()
    total = 0
    if not text or not text.strip():
        return InducedPatterns([], lemmas, 0)
    nlp = nlp if nlp is not None else _get_nlp()
    out = _Collector()
    for doc in nlp.pipe(_pieces(text), batch_size=16):
        for tok in doc:
            if tok.is_alpha:
                total += 1
                low = tok.lower_
                lem = tok.lemma_.lower()
                lemmas[lem] += 1
                if low != lem:
                    lemmas[low] += 1
        chunks = list(doc.noun_chunks)
        ents = list(doc.ents)
        ci = ei = 0
        for sent in doc.sents:
            while ci < len(chunks) and chunks[ci].start < sent.start:
                ci += 1
            cj = ci
            while cj < len(chunks) and chunks[cj].end <= sent.end:
                cj += 1
            while ei < len(ents) and ents[ei].start < sent.start:
                ei += 1
            ej = ei
            while ej < len(ents) and ents[ej].end <= sent.end:
                ej += 1
            roots, span_of = _mentions(sent, ents[ei:ej], chunks[ci:cj])
            if len(roots) < 2:
                continue
            _extract_verb_patterns(sent, roots, out)
            _extract_noun_patterns(sent, roots, span_of, out)
    pats = sorted(out.table.values(), key=lambda p: (-p.count, p.phrase, p.kind))
    return InducedPatterns(pats, lemmas, total)


def _background_zipf(word: str) -> float:
    from wordfreq import zipf_frequency

    return float(zipf_frequency(word, "en"))


def filter_generic(
    patterns: Iterable[RelationPattern],
    *,
    min_count: int = 2,
    max_labels: int = 80,
    lemma_counts: Counter | None = None,
    token_total: int = 0,
    min_keyness: float | None = None,
) -> list[RelationPattern]:
    """I3: keep patterns whose head word is over-represented here versus general English.

    With document statistics (``lemma_counts``, ``token_total`` from ``extract_patterns_with_stats``):
    score = log10(lemma_counts[head] / token_total) - log10(background relative frequency of head), both
    per-token frequencies. Without them the pattern's share of pattern occurrences is used (fallback).
    Patterns with ``count < min_count`` or ``score < min_keyness`` are dropped (``min_keyness`` defaults to
    ``DEFAULT_MIN_KEYNESS``, provisional, set later on dev data; the fallback default is stricter); the rest
    are sorted by score (then count, phrase) and capped at ``max_labels``.
    """
    pats = list(patterns)
    total = sum(p.count for p in pats)
    if total <= 0:
        return []
    have_stats = lemma_counts is not None and token_total > 0
    if min_keyness is None:
        min_keyness = DEFAULT_MIN_KEYNESS if have_stats else _FALLBACK_MIN_KEYNESS
    kept: list[RelationPattern] = []
    for p in pats:
        if p.count < min_count:
            continue
        head = p.head or p.phrase.split()[0]
        bg = max(10.0 ** (_background_zipf(head) - 9.0), _BACKGROUND_FLOOR)
        if have_stats:
            doc_freq = max(lemma_counts.get(head, 0), p.count) / token_total
        else:
            doc_freq = p.count / total
        score = math.log10(doc_freq) - math.log10(bg)
        if score < min_keyness:
            continue
        p.score = score
        kept.append(p)
    kept.sort(key=lambda p: (-p.score, -p.count, p.phrase, p.kind))
    return kept[: max(0, max_labels)]


# ----------------------------------------------------------------------------------------------------------
# I4: clustering on meaning + argument types
# ----------------------------------------------------------------------------------------------------------

DEFAULT_DISTANCE_THRESHOLD = 0.30  # provisional; chosen later on dev data in E1, not here
DEFAULT_MAX_LABELS = 30
EMBED_MODEL = "unsloth/bge-small-en-v1.5"
_EMBEDDER_CACHE: dict[str, Any] = {}

Embedder = Callable[[Sequence[str]], Any]


@dataclass(frozen=True)
class InducedLabel:
    name: str
    members: tuple[str, ...]  # member phrases, most frequent first
    signature: tuple[str, str]  # (dominant head type, dominant tail type)
    count: int  # total occurrences of the member patterns


def default_embedder() -> Embedder:
    """In-process bge-small on CPU (G5': never CUDA), independent of the LM Studio embedder."""
    emb = _EMBEDDER_CACHE.get(EMBED_MODEL)
    if emb is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL, device="cpu")

        def emb(phrases: Sequence[str]) -> Any:
            return model.encode(list(phrases), normalize_embeddings=True, show_progress_bar=False)

        _EMBEDDER_CACHE[EMBED_MODEL] = emb
    return emb


def _dominant(counter: Counter) -> str:
    if not counter:
        return _OTHER
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _signature(p: RelationPattern) -> tuple[str, str]:
    return (_dominant(p.head_types), _dominant(p.tail_types))


def _cluster_group(phrases: list[str], counts: dict[str, int], embedder: Embedder, threshold: float) -> list[list[str]]:
    """Agglomerative clustering of one signature group (cosine, average linkage, distance threshold).
    Each returned cluster lists its medoid first."""
    if len(phrases) == 1:
        return [list(phrases)]
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    mat = np.asarray(embedder(phrases), dtype=float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.where(norms == 0, 1.0, norms)
    ids = AgglomerativeClustering(
        n_clusters=None, distance_threshold=float(threshold), metric="cosine", linkage="average"
    ).fit_predict(mat)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(ids):
        groups.setdefault(int(c), []).append(i)
    out: list[list[str]] = []
    for idx in groups.values():
        if len(idx) == 1:
            out.append([phrases[idx[0]]])
            continue
        sub = mat[idx]
        dist = 1.0 - sub @ sub.T
        # medoid first: smallest summed distance, ties by count (desc) then phrase
        order = sorted(
            range(len(idx)),
            key=lambda k: (round(float(dist[k].sum()), 9), -counts[phrases[idx[k]]], phrases[idx[k]]),
        )
        out.append([phrases[idx[k]] for k in order])
    return out


def cluster_patterns(
    patterns: Iterable[RelationPattern],
    *,
    embedder: Embedder | None = None,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    max_labels: int = DEFAULT_MAX_LABELS,
) -> list[InducedLabel]:
    """I4: cluster relation patterns into induced labels on meaning plus argument-type signature.

    Patterns are grouped by (dominant head type, dominant tail type); phrases are embedded within a group
    (normalised bge-small on CPU unless ``embedder`` is given: a callable list[str] -> 2-D array) and clustered
    (agglomerative, cosine, average linkage, ``n_clusters=None``, ``distance_threshold``); a group of one phrase is its
    own cluster. Name = medoid phrase, plus " or " + the most frequent member when that differs from the medoid.
    Sorted by total count desc then name; capped at ``max_labels``.
    """
    groups: dict[tuple[str, str], dict[str, int]] = {}
    for p in patterns:
        g = groups.setdefault(_signature(p), {})
        g[p.phrase] = g.get(p.phrase, 0) + p.count
    emb = embedder
    labels: list[InducedLabel] = []
    for sig in sorted(groups):
        counts = groups[sig]
        phrases = sorted(counts)
        if len(phrases) > 1 and emb is None:
            emb = default_embedder()
        for members in _cluster_group(phrases, counts, emb, distance_threshold):  # type: ignore[arg-type]
            medoid = members[0]
            top = sorted(members, key=lambda m: (-counts[m], m))
            name = medoid if top[0] == medoid else f"{medoid} or {top[0]}"
            labels.append(InducedLabel(name, tuple(top), sig, sum(counts[m] for m in members)))
    merged: dict[str, InducedLabel] = {}
    for lb in labels:  # equal names (the same phrase in two signature groups) are one label: union, counts summed
        old = merged.get(lb.name)
        if old is None:
            merged[lb.name] = lb
            continue
        keep_sig = old.signature if old.count >= lb.count else lb.signature
        members = tuple(dict.fromkeys([*old.members, *lb.members]))
        merged[lb.name] = InducedLabel(lb.name, members, keep_sig, old.count + lb.count)
    labels = sorted(merged.values(), key=lambda lb: (-lb.count, lb.name))
    return labels[: max(0, max_labels)]


# ----------------------------------------------------------------------------------------------------------
# I7: sampled, frozen label sets
# ----------------------------------------------------------------------------------------------------------

DEFAULT_FIRST_N = 20  # pieces (about 4000 characters each) always used
DEFAULT_SAMPLE_FRAC = 0.05


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample_pieces(
    text: str = "",
    *,
    windows: Sequence[str] | None = None,
    first_n: int = DEFAULT_FIRST_N,
    sample_frac: float = DEFAULT_SAMPLE_FRAC,
    seed_text: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """I7 sample: all pieces when there are at most ``first_n``; else the first ``first_n`` plus a deterministic random
    ``sample_frac`` of the rest (RNG seeded from sha256 of ``seed_text`` or the text: same document, same sample)."""
    pieces = list(windows) if windows is not None else list(_pieces(text))
    n = len(pieces)
    first_n = max(0, int(first_n))
    desc: dict[str, Any] = {"n_pieces": n, "first_n": first_n, "sample_frac": sample_frac}
    if n <= first_n:
        desc.update(n_selected=n, n_random=0, sampled=False)
        return pieces, desc
    rest = n - first_n
    k = min(rest, max(1, math.ceil(rest * float(sample_frac)))) if sample_frac > 0 else 0
    seed_src = seed_text if seed_text is not None else (text if windows is None else "\n".join(pieces))
    seed = _text_sha256(seed_src)
    rng = random.Random(int(seed[:16], 16))
    picked = sorted(rng.sample(range(first_n, n), k))
    desc.update(n_selected=first_n + k, n_random=k, sampled=True, seed_sha256=seed[:12])
    return pieces[:first_n] + [pieces[i] for i in picked], desc


@dataclass(frozen=True)
class LabelSet:
    """Frozen induced label set (I7). ``relation_labels`` / ``entity_labels`` are the induced additions;
    ``dropped_core_relations`` the pruned core relation labels (I8). ``sha256`` hashes the sorted label lists."""

    relation_labels: tuple[str, ...]
    entity_labels: tuple[str, ...] = ()
    dropped_core_relations: tuple[str, ...] = ()
    members: tuple[tuple[str, tuple[str, ...]], ...] = ()
    sample: dict = field(default_factory=dict, compare=False)
    background: dict = field(default_factory=dict, compare=False)
    thresholds: dict = field(default_factory=dict, compare=False)
    sha256: str = ""
    core_entity_labels: tuple[str, ...] = ()  # core lists the set was built against (part of the hash input)
    core_relation_labels: tuple[str, ...] = ()

    @property
    def sha12(self) -> str:
        return self.sha256[:12]

    def to_meta(self) -> dict[str, Any]:
        return {
            "relation_labels": list(self.relation_labels),
            "entity_labels": list(self.entity_labels),
            "dropped_core_relations": list(self.dropped_core_relations),
            "members": {name: list(m) for name, m in self.members},
            "sha256": self.sha256,
            "core_entity_labels": list(self.core_entity_labels),
            "core_relation_labels": list(self.core_relation_labels),
            "sample": json.loads(json.dumps(self.sample)),
            "background": dict(self.background),
            "thresholds": json.loads(json.dumps(self.thresholds)),
        }


def label_set_from_meta(meta: dict[str, Any]) -> LabelSet:
    """Inverse of ``LabelSet.to_meta`` (sidecar files); the hash is recomputed and must match."""
    ls = LabelSet(
        relation_labels=tuple(meta["relation_labels"]),
        entity_labels=tuple(meta.get("entity_labels", ())),
        dropped_core_relations=tuple(meta.get("dropped_core_relations", ())),
        members=tuple((n, tuple(m)) for n, m in sorted(meta.get("members", {}).items())),
        sample=dict(meta.get("sample", {})), background=dict(meta.get("background", {})),
        thresholds=dict(meta.get("thresholds", {})), sha256=meta["sha256"],
        core_entity_labels=tuple(meta.get("core_entity_labels", ())),
        core_relation_labels=tuple(meta.get("core_relation_labels", ())),
    )
    want = label_set_hash(ls.relation_labels, ls.entity_labels, ls.dropped_core_relations,
                          ls.core_entity_labels, ls.core_relation_labels)
    if want != ls.sha256:
        raise ValueError("label set sidecar does not match its hash")
    return ls


LABEL_INDUCTION_VERSION = "plan08-s4-i478-1"


def config_fingerprint(
    *,
    prune_core: bool = False,
    entity_labels: bool = False,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    min_keyness: float | None = None,
    first_n: int = DEFAULT_FIRST_N,
    sample_frac: float = DEFAULT_SAMPLE_FRAC,
    max_labels: int = DEFAULT_MAX_LABELS,
    max_entity_labels: int = 8,
    min_count: int = 2,
) -> tuple[str, dict[str, Any]]:
    """``(cfg8, config)``: 8-hex fingerprint of the induction configuration and the module version."""
    cfg = {
        "version": LABEL_INDUCTION_VERSION, "prune_core": bool(prune_core), "entity_labels": bool(entity_labels),
        "distance_threshold": float(distance_threshold),
        "min_keyness": DEFAULT_MIN_KEYNESS if min_keyness is None else float(min_keyness),
        "first_n": int(first_n), "sample_frac": float(sample_frac), "max_labels": int(max_labels),
        "max_entity_labels": int(max_entity_labels), "min_count": int(min_count),
    }
    return _text_sha256(json.dumps(cfg, sort_keys=True))[:8], cfg


def label_set_hash(
    relation_labels: Iterable[str], entity_labels: Iterable[str], dropped: Iterable[str],
    core_entity_labels: Iterable[str] = (), core_relation_labels: Iterable[str] = (),
) -> str:
    blob = json.dumps(
        {"relation": sorted(relation_labels), "entity": sorted(entity_labels), "dropped": sorted(dropped),
         "core_entity": sorted(core_entity_labels), "core_relation": sorted(core_relation_labels)},
        sort_keys=True, separators=(",", ":"),
    )
    return _text_sha256(blob)


def make_label_set(
    relation_labels: Sequence[str],
    *,
    entity_labels: Sequence[str] = (),
    dropped_core_relations: Sequence[str] = (),
    members: dict[str, Sequence[str]] | None = None,
    sample: dict | None = None,
    thresholds: dict | None = None,
    core_entity_labels: Sequence[str] = (),
    core_relation_labels: Sequence[str] = (),
) -> LabelSet:
    rel = tuple(dict.fromkeys(relation_labels))
    ent = tuple(dict.fromkeys(entity_labels))
    dropped = tuple(dict.fromkeys(dropped_core_relations))
    mem = tuple((n, tuple(ms)) for n, ms in sorted((members or {}).items()))
    return LabelSet(
        relation_labels=rel, entity_labels=ent, dropped_core_relations=dropped, members=mem,
        sample=dict(sample or {}), background=background_provenance(), thresholds=dict(thresholds or {}),
        sha256=label_set_hash(rel, ent, dropped, core_entity_labels, core_relation_labels),
        core_entity_labels=tuple(core_entity_labels), core_relation_labels=tuple(core_relation_labels),
    )


def effective_labels(
    label_set: LabelSet, core_entity_labels: Sequence[str], core_relation_labels: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Core list first (minus pruned core relation labels), induced labels appended, duplicates removed."""
    dropped = set(label_set.dropped_core_relations)
    ent = list(dict.fromkeys([*core_entity_labels, *label_set.entity_labels]))
    rel = list(dict.fromkeys([*(r for r in core_relation_labels if r not in dropped), *label_set.relation_labels]))
    return ent, rel


def induce_label_set(
    text: str = "",
    *,
    windows: Sequence[str] | None = None,
    first_n: int = DEFAULT_FIRST_N,
    sample_frac: float = DEFAULT_SAMPLE_FRAC,
    seed_text: str | None = None,
    nlp: Any = None,
    embedder: Embedder | None = None,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    max_labels: int = DEFAULT_MAX_LABELS,
    min_count: int = 2,
    min_keyness: float | None = None,
    core_relation_labels: Sequence[str] = (),
    core_entity_labels: Sequence[str] = (),
    prune_extract: Callable[[str, Sequence[str], Sequence[str]], Any] | None = None,
    entity_labels: bool = False,
    max_entity_labels: int = 8,
) -> LabelSet:
    """I7: induce from a sample of the document (first ``first_n`` pieces + random ``sample_frac`` of the rest), freeze.

    Document text only (G20). ``windows`` are pre-split pieces (e.g. corpus passages); otherwise the text is cut into
    pieces of about 4000 characters. With ``prune_extract`` (a callable (text, entity_labels, relation_labels) ->
    ExtractionResult, e.g. the ingester's chunk extractor) the core relation labels that never fire on the sample are
    recorded as dropped (I8a). ``entity_labels=True`` adds induced noun-chunk-head entity labels (I8b).
    There is no stream path: one-shot ingestion has no "coverage drops" event (U4 was not adopted).
    """
    pieces, desc = sample_pieces(text, windows=windows, first_n=first_n, sample_frac=sample_frac, seed_text=seed_text)
    sample_text = "\n".join(pieces)
    stats = extract_patterns_with_stats(sample_text, nlp)
    kept = filter_generic(
        stats.patterns, min_count=min_count, lemma_counts=stats.lemma_counts, token_total=stats.token_total,
        min_keyness=min_keyness,
    )
    clusters = cluster_patterns(kept, embedder=embedder, distance_threshold=distance_threshold, max_labels=max_labels)
    core_rel = set(core_relation_labels)
    names = [c.name for c in clusters if c.name not in core_rel]
    members = {c.name: c.members for c in clusters if c.name not in core_rel}
    dropped: list[str] = []
    if prune_extract is not None and core_relation_labels:
        dropped = prune_core_relation_labels(prune_extract, pieces, core_entity_labels, core_relation_labels)
    ent: list[str] = []
    if entity_labels:
        core_ent = set(core_entity_labels)
        ent = [e for e in induce_entity_labels(sample_text, nlp=nlp, max_labels=max_entity_labels, min_keyness=min_keyness)
               if e not in core_ent]
    return make_label_set(
        names, entity_labels=ent, dropped_core_relations=dropped, members=members, sample=desc,
        core_entity_labels=core_entity_labels, core_relation_labels=core_relation_labels,
        thresholds={
            "distance_threshold": distance_threshold, "max_labels": max_labels, "min_count": min_count,
            "min_keyness": min_keyness if min_keyness is not None else DEFAULT_MIN_KEYNESS,
            "first_n": first_n, "sample_frac": sample_frac, "prune_core": prune_extract is not None,
            "entity_labels": bool(entity_labels), "max_entity_labels": max_entity_labels,
        },
    )


# ----------------------------------------------------------------------------------------------------------
# I8: prune core relation labels, induce entity labels
# ----------------------------------------------------------------------------------------------------------

MAX_PRUNE_PIECES = 24


def prune_core_relation_labels(
    extract: Callable[[str, Sequence[str], Sequence[str]], Any],
    pieces: Sequence[str],
    core_entity_labels: Sequence[str],
    core_relation_labels: Sequence[str],
    *,
    max_pieces: int = MAX_PRUNE_PIECES,
) -> list[str]:
    """I8a: run the extractor on sample pieces with the full core label set; return the core relation labels that
    never fired. Core entity labels are never pruned (downstream code reads ``date_or_time``, the location and
    attribute labels), so only relation labels are considered. The GLiNER call goes through ``extract``."""
    fired: set[str] = set()
    for piece in list(pieces)[: max(0, int(max_pieces))]:
        if not piece.strip():
            continue
        res = extract(piece, list(core_entity_labels), list(core_relation_labels))
        for rel in getattr(res, "relations", None) or []:
            fired.add(getattr(rel, "relation", ""))
    return [r for r in core_relation_labels if r not in fired]


def induce_entity_labels(
    text: str,
    *,
    nlp: Any = None,
    max_labels: int = 8,
    min_count: int = 2,
    min_keyness: float | None = None,
) -> list[str]:
    """I8b: frequent noun-chunk heads (common nouns) kept by the I3 keyness filter, at most ``max_labels``."""
    if not text or not text.strip() or max_labels <= 0:
        return []
    nlp = nlp if nlp is not None else _get_nlp()
    lemmas: Counter = Counter()
    heads: Counter = Counter()
    total = 0
    for doc in nlp.pipe(_pieces(text), batch_size=16):
        for tok in doc:
            if tok.is_alpha:
                total += 1
                lemmas[tok.lemma_.lower()] += 1
                if tok.lower_ != tok.lemma_.lower():
                    lemmas[tok.lower_] += 1
        for chunk in doc.noun_chunks:
            r = chunk.root
            if r.pos_ == "NOUN" and r.is_alpha and not r.ent_type_:
                heads[r.lemma_.lower()] += 1
    if total <= 0:
        return []
    threshold = DEFAULT_MIN_KEYNESS if min_keyness is None else min_keyness
    scored: list[tuple[float, int, str]] = []
    for head, c in heads.items():
        if c < min_count:
            continue
        bg = max(10.0 ** (_background_zipf(head) - 9.0), _BACKGROUND_FLOOR)
        score = math.log10(max(lemmas.get(head, 0), c) / total) - math.log10(bg)
        if score >= threshold:
            scored.append((score, c, head))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return [h for _s, _c, h in scored[:max_labels]]
