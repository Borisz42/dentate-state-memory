"""Shared NLI encoder wrapper and U.1b modality gate (plan09 step 2.2, E-O1b / E-O1d / V.2b).

Provides a single deterministic, lazily loaded multilingual NLI encoder
(default ``MoritzLaurer/mDeBERTa-v3-base-mnli-xnli``) with optional persistent
SQLite caching, serving:
  - U.1b edge-only polarity and modality gating (4-way prototype classification + UD cues)
  - U.1d contradiction-gated functional closure
  - V.2b ARV ``NliScorer`` compatibility via ``__call__(premise, hypothesis)``

Language-neutral by construction (G33): UD cue extraction inspects only Unicode
question-mark code points and Universal Dependencies morphological features.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3
from typing import Any, Callable, Mapping, Sequence

from src.core.types import EdgeProvenance, EpistemicPolarity, HyperEdgeRecord, NodeRecord, RoleType
from src.ingestion.event_time import edge_sentence
from src.ingestion.ontology import UpdatePolicy, normalize_predicate

DEFAULT_NLI_MODEL: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

MODALITY_LABELS: tuple[str, ...] = (
    "asserted_fact",
    "negation_or_retraction",
    "hedge_or_hypothetical",
    "question_or_future",
)

PROTOTYPE_HYPOTHESES: dict[str, str] = {
    "asserted_fact": "This states a definite current or past fact.",
    "negation_or_retraction": "This denies, negates, or retracts a fact.",
    "hedge_or_hypothetical": "This expresses uncertainty, a guess, or a hypothetical condition.",
    "question_or_future": "This asks a question or describes a future plan or intention.",
}

DEFAULT_MODALITY_MARGIN: float = 0.15
QUESTION_MARKS: frozenset[str] = frozenset("?？؟;¿՞፧⸮﹖‽⁇⁈⁉")

_MODALITY_TO_POLARITY: dict[str, EpistemicPolarity] = {
    "asserted_fact": EpistemicPolarity.TRUE,
    "negation_or_retraction": EpistemicPolarity.FALSE,
    "hedge_or_hypothetical": EpistemicPolarity.UNCERTAIN,
    "question_or_future": EpistemicPolarity.UNCERTAIN,
}

_SQL_CREATE_CACHE = (
    "CREATE TABLE IF NOT EXISTS nli_cache ("
    "cache_key TEXT PRIMARY KEY, "
    "entailment REAL NOT NULL, "
    "neutral REAL NOT NULL, "
    "contradiction REAL NOT NULL)"
)
_SQL_UPSERT_CACHE = (
    "INSERT OR REPLACE INTO nli_cache (cache_key, entailment, neutral, contradiction) "
    "VALUES (?, ?, ?, ?)"
)


def _resolve_label_indices(id2label: Mapping[Any, Any]) -> tuple[int, int, int]:
    """Resolve (entailment, neutral, contradiction) logit indices dynamically from id2label."""
    label_to_idx: dict[str, int] = {}
    for k, v in (id2label or {}).items():
        label_to_idx[str(v).strip().lower()] = int(k)
    e_idx = label_to_idx.get("entailment")
    n_idx = label_to_idx.get("neutral")
    c_idx = label_to_idx.get("contradiction")
    if e_idx is None or n_idx is None or c_idx is None:
        raise ValueError(f"id2label missing required NLI labels: {id2label!r}")
    return e_idx, n_idx, c_idx


def _cache_key(model_id: str, premise: str, hypothesis: str) -> str:
    return hashlib.sha256(f"{model_id}\x00{premise}\x00{hypothesis}".encode("utf-8")).hexdigest()


class NLIEncoder:
    """Deterministic, lazily loaded NLI scorer with optional persistent SQLite cache."""

    def __init__(
        self,
        model_id: str = DEFAULT_NLI_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        cache_path: Path | str | None = None,
        scorer: Callable[[Sequence[tuple[str, str]]], Sequence[tuple[float, float, float]]] | None = None,
    ) -> None:
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if int(max_length) < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self.model_id = str(model_id)
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self._scorer = scorer
        self._mem_cache: dict[str, tuple[float, float, float]] = {}
        self._tokenizer: Any = None
        self._model: Any = None
        self._label_indices: tuple[int, int, int] | None = None
        self._resolved_device: str | None = None
        if self._cache_path is not None:
            self._init_cache_db()

    def _init_cache_db(self) -> None:
        assert self._cache_path is not None
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._cache_path))
        try:
            conn.execute(_SQL_CREATE_CACHE)
            conn.commit()
        finally:
            conn.close()

    def _cache_lookup(self, keys: Sequence[str]) -> dict[str, tuple[float, float, float]]:
        if self._cache_path is None:
            return {}
        found: dict[str, tuple[float, float, float]] = {}
        to_query: list[str] = []
        for k in keys:
            if k in self._mem_cache:
                found[k] = self._mem_cache[k]
            else:
                to_query.append(k)
        if not to_query:
            return found
        unique_q = list(dict.fromkeys(to_query))
        conn = sqlite3.connect(str(self._cache_path))
        try:
            step = 500
            for start in range(0, len(unique_q), step):
                chunk = unique_q[start : start + step]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT cache_key, entailment, neutral, contradiction "
                    f"FROM nli_cache WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for ck, e, n, c in rows:
                    triple = (float(e), float(n), float(c))
                    self._mem_cache[ck] = triple
                    found[ck] = triple
        finally:
            conn.close()
        return found

    def _cache_store(self, items: Sequence[tuple[str, tuple[float, float, float]]]) -> None:
        if self._cache_path is None or not items:
            return
        conn = sqlite3.connect(str(self._cache_path))
        try:
            conn.executemany(
                _SQL_UPSERT_CACHE,
                [(k, float(v[0]), float(v[1]), float(v[2])) for k, v in items],
            )
            conn.commit()
        finally:
            conn.close()
        for k, v in items:
            self._mem_cache[k] = v

    def _ensure_hf_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self.device if self.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(dev)
        self._model.eval()
        self._label_indices = _resolve_label_indices(getattr(self._model.config, "id2label", {}))
        self._resolved_device = dev

    def _score_hf_chunk(self, chunk_pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float, float]]:
        import torch

        self._ensure_hf_loaded()
        assert self._tokenizer is not None and self._model is not None and self._label_indices is not None
        e_idx, n_idx, c_idx = self._label_indices
        premises = [p for p, _ in chunk_pairs]
        hypotheses = [h for _, h in chunk_pairs]
        enc = self._tokenizer(
            premises,
            hypotheses,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if self._resolved_device is not None:
            enc = {k: v.to(self._resolved_device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self._model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
        return [(float(row[e_idx]), float(row[n_idx]), float(row[c_idx])) for row in probs]

    def __call__(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        """ARV V.2b NliScorer compatibility: delegates to score_pair(premise, hypothesis)."""
        return self.score_pair(premise, hypothesis)

    def score_pair(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        return self.score_batch([(premise, hypothesis)])[0]

    def score_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int | None = None,
    ) -> list[tuple[float, float, float]]:
        if not pairs:
            return []
        eff_bs = int(batch_size) if batch_size is not None else self.batch_size
        if eff_bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {eff_bs}")

        norm_pairs = [(str(p), str(h)) for p, h in pairs]
        keys = [_cache_key(self.model_id, p, h) for p, h in norm_pairs]
        resolved = self._cache_lookup(keys)

        unique_misses: list[tuple[str, tuple[str, str]]] = []
        seen_miss: set[str] = set()
        for k, pair in zip(keys, norm_pairs):
            if k not in resolved and k not in seen_miss:
                seen_miss.add(k)
                unique_misses.append((k, pair))

        newly_scored: list[tuple[str, tuple[float, float, float]]] = []
        for start in range(0, len(unique_misses), eff_bs):
            chunk = unique_misses[start : start + eff_bs]
            chunk_pairs = [pair for _, pair in chunk]
            if self._scorer is not None:
                raw_out = self._scorer(chunk_pairs)
                triples = [(float(e), float(n), float(c)) for e, n, c in raw_out]
            else:
                triples = self._score_hf_chunk(chunk_pairs)
            if len(triples) != len(chunk):
                raise ValueError(f"NLI scorer returned {len(triples)} results for {len(chunk)} pairs")
            for (k, _), triple in zip(chunk, triples):
                resolved[k] = triple
                newly_scored.append((k, triple))

        if newly_scored:
            self._cache_store(newly_scored)

        return [resolved[k] for k in keys]

    def score_contradiction(self, old_sentence: str, new_sentence: str) -> float:
        """U.1d: P(contradiction) with old_sentence as premise and new_sentence as hypothesis."""
        return float(self.score_pair(old_sentence, new_sentence)[2])

    def score_contradiction_batch(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int | None = None,
    ) -> list[float]:
        return [float(triple[2]) for triple in self.score_batch(pairs, batch_size=batch_size)]


@dataclass(frozen=True)
class ModalityDecision:
    """Outcome of the 4-way U.1b modality classifier."""

    label: str
    scores: dict[str, float]
    margin: float
    ud_cue: str


def _token_feats_set(tok: Any) -> set[str]:
    """Extract UD morphological ``Key=Value`` features from a dict or token object."""
    if isinstance(tok, Mapping):
        raw = tok.get("feats")
        if raw is None:
            raw = tok.get("morph")
    else:
        raw = getattr(tok, "feats", None)
        if raw is None:
            raw = getattr(tok, "morph", None)
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {part.strip() for part in raw.split("|") if part.strip()}
    if isinstance(raw, Mapping):
        out: set[str] = set()
        for k, v in raw.items():
            if isinstance(v, (list, tuple, set, frozenset)):
                for item in v:
                    out.add(f"{k}={item}")
            elif v is not None:
                out.add(f"{k}={v}")
        return out
    return {part.strip() for part in str(raw).split("|") if part.strip()}


def extract_ud_cue(ud_tokens: Sequence[Any] | None, sentence: str) -> str:
    """Language-neutral structural cue from Unicode question marks and UD morph features only."""
    all_feats: set[str] = set()
    if ud_tokens:
        for tok in ud_tokens:
            all_feats.update(_token_feats_set(tok))

    if any(ch in QUESTION_MARKS for ch in (sentence or "")) or "Mood=Int" in all_feats:
        return "cue_question"
    if "Polarity=Neg" in all_feats:
        return "cue_negation"
    if "Tense=Fut" in all_feats:
        return "cue_future"
    if "Mood=Sub" in all_feats or "Mood=Cnd" in all_feats or "VerbType=Mod" in all_feats:
        return "cue_modal"
    return "cue_none"


def _decide_modality(scores: dict[str, float], cue: str, margin: float) -> ModalityDecision:
    ranked = sorted(MODALITY_LABELS, key=lambda c: (-scores[c], MODALITY_LABELS.index(c)))
    c1, c2 = ranked[0], ranked[1]
    delta = scores[c1] - scores[c2]

    if cue == "cue_question":
        chosen = "question_or_future"
    elif cue == "cue_negation" and (c1 == "negation_or_retraction" or delta < margin):
        chosen = "negation_or_retraction"
    elif c1 != "asserted_fact" and delta >= margin:
        chosen = c1
    elif cue == "cue_future" and c1 != "asserted_fact":
        chosen = "question_or_future"
    elif cue == "cue_modal" and c1 != "asserted_fact":
        chosen = "hedge_or_hypothetical"
    else:
        chosen = "asserted_fact"

    return ModalityDecision(label=chosen, scores=scores, margin=delta, ud_cue=cue)


def classify_modality(
    sentence: str,
    encoder: NLIEncoder,
    *,
    ud_tokens: Sequence[Any] | None = None,
    margin: float = DEFAULT_MODALITY_MARGIN,
) -> ModalityDecision:
    """Classify a sentence into one of the 4 U.1b modality classes."""
    cue = extract_ud_cue(ud_tokens, sentence)
    pairs = [(sentence, PROTOTYPE_HYPOTHESES[lab]) for lab in MODALITY_LABELS]
    triples = encoder.score_batch(pairs)
    scores = {lab: float(triples[i][0]) for i, lab in enumerate(MODALITY_LABELS)}
    return _decide_modality(scores, cue, float(margin))


class ModalityGate:
    """Applies U.1b 4-way modality classification to candidate Tier-1 functional hyperedges."""

    def __init__(
        self,
        encoder: NLIEncoder,
        *,
        margin: float = DEFAULT_MODALITY_MARGIN,
        ud_extractor: Callable[[str], Sequence[Any]] | None = None,
    ) -> None:
        self.encoder = encoder
        self.margin = float(margin)
        self.ud_extractor = ud_extractor

    @staticmethod
    def is_tier1_candidate(predicate: str) -> bool:
        return normalize_predicate(predicate)[1] is UpdatePolicy.INTERVAL_CLOSE

    def classify_sentence(
        self,
        sentence: str,
        *,
        ud_tokens: Sequence[Any] | None = None,
    ) -> ModalityDecision:
        toks = ud_tokens
        if toks is None and self.ud_extractor is not None:
            toks = self.ud_extractor(sentence)
        return classify_modality(sentence, self.encoder, ud_tokens=toks, margin=self.margin)

    def apply_to_edges(
        self,
        edges: Sequence[HyperEdgeRecord],
        nodes_by_cid: Mapping[bytes, NodeRecord],
        provenance_by_id: Mapping[int, EdgeProvenance],
    ) -> list[ModalityDecision | None]:
        """Classify candidate Tier-1 edges in place, updating polarity and qualifiers['modality']."""
        edge_sentences: list[str | None] = []
        unique_sentences: list[str] = []
        seen_sents: set[str] = set()

        for edge in edges:
            if not self.is_tier1_candidate(edge.predicate):
                edge_sentences.append(None)
                continue
            prov = provenance_by_id.get(edge.provenance_id)
            verbatim = (prov.verbatim_text if prov is not None else "") or ""
            if not verbatim.strip():
                edge_sentences.append("")
                continue
            s_cids = edge.get_role_cids(RoleType.SUBJECT) or edge.get_role_cids(RoleType.ANTECEDENT)
            o_cids = (
                edge.get_role_cids(RoleType.OBJECT)
                or edge.get_role_cids(RoleType.TARGET_LOCATION)
                or edge.get_role_cids(RoleType.RECIPIENT)
                or edge.get_role_cids(RoleType.CONSEQUENT)
            )
            names = [
                nodes_by_cid[c].name
                for c in (*s_cids, *o_cids)
                if c in nodes_by_cid and nodes_by_cid[c].name
            ]
            sent = edge_sentence(verbatim, names)
            edge_sentences.append(sent)
            if sent not in seen_sents:
                seen_sents.add(sent)
                unique_sentences.append(sent)

        decisions_by_sent: dict[str, ModalityDecision] = {}
        if unique_sentences:
            batch_pairs = [
                (sent, PROTOTYPE_HYPOTHESES[lab])
                for sent in unique_sentences
                for lab in MODALITY_LABELS
            ]
            triples = self.encoder.score_batch(batch_pairs)
            n_labels = len(MODALITY_LABELS)
            for idx, sent in enumerate(unique_sentences):
                offset = idx * n_labels
                scores = {
                    lab: float(triples[offset + j][0])
                    for j, lab in enumerate(MODALITY_LABELS)
                }
                ud_toks = self.ud_extractor(sent) if self.ud_extractor is not None else None
                cue = extract_ud_cue(ud_toks, sent)
                decisions_by_sent[sent] = _decide_modality(scores, cue, self.margin)

        out: list[ModalityDecision | None] = []
        for edge, sent in zip(edges, edge_sentences):
            if sent is None:
                out.append(None)
                continue
            if not sent.strip():
                edge.polarity = EpistemicPolarity.TRUE
                edge.qualifiers["modality"] = "asserted_fact"
                out.append(
                    ModalityDecision(
                        label="asserted_fact",
                        scores={lab: 0.0 for lab in MODALITY_LABELS},
                        margin=0.0,
                        ud_cue="cue_none",
                    )
                )
                continue
            dec = decisions_by_sent[sent]
            edge.polarity = _MODALITY_TO_POLARITY[dec.label]
            edge.qualifiers["modality"] = dec.label
            out.append(dec)
        return out
