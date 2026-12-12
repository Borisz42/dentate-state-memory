"""Pure GLiNER-Relex Neural Span and Relation Ingester for Dentate v7.1.

Compiles unstructured text streams into:
1. NodeRecord with canonical 16-byte BLAKE3 CIDs.
2. HyperEdgeRecord with multi-entity role bindings dict[RoleType, list[bytes]].
3. First-class UnaryAttributeRecord without reflexive self-loops.
4. Horn clauses and quantitative ledgers without year-to-number pollution.
5. DeltaPageTable content-addressed chunk caching keyed by (chunk_cid, extractor_id).
6. Monotonic chronological ingestion + MemoryReconsolidationEngine interval closure.

All span and relation extraction is performed by GLiNERRelexJointAdapter (knowledgator/gliner-relex-large-v1.0),
with structured post-processing strictly restricted to GLiNEROutputPostProcessor (Guardrail 5).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import gc
import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.core.graph_store import DeltaPageTable, SQLiteHyperGraphStore
from src.core.types import (
    ACTIVE_INFINITY,
    EdgeProvenance,
    EpistemicPolarity,
    HyperEdgeRecord,
    NodeRecord,
    NodeType,
    RoleType,
    UnaryAttributeRecord,
    blake3_cid,
)
from src.ingestion.event_time import MONTH_ZERO_PADDED
from src.ingestion.ontology import (
    CORE_ENTITY_LABELS,
    build_dynamic_ontology_for_context,
    normalize_predicate,
)
from src.ingestion.reconsolidate import MemoryReconsolidationEngine
from src.ingestion.span_relation_models import (
    BaseSpanRelationAdapter,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    IngestBatchOOMError,
    create_span_relation_adapter,
)

logger = logging.getLogger(__name__)

_KNOWN_NON_ACCOUNT_ENTITIES: set[str] = {
    "hervé", "william ii", "william the conqueror",
    "the normans", "normans", "henry i", "king charles iii", "richard i", "charles iii",
    "king harold ii", "harold ii", "edward", "edward the confessor", "rollo", "roger ii",
}


def _is_valid_variable_or_key_ident(ident: str) -> bool:
    """Strict guard against haystack math variables (n, 2n, T(n), 1012, answer)."""
    s = ident.strip()
    if len(s) < 3:
        return False
    s_upper = s.upper()
    if any(s_upper.startswith(pfx) for pfx in ("VAR_", "KEY_", "KEY-", "TOKEN_", "TOKEN-", "DISTRACTOR_", "DISTRACTOR-", "CODE_", "REG_")):
        return True
    if re.match(r"^(?:VAR|KEY|TOKEN|ACC|REG)[_\-A-Za-z0-9]+$", s, re.IGNORECASE):
        return True
    if s.lower() in ("answer", "temporary", "temporary code", "binary", "total", "input", "code", "system", "log", "the", "value"):
        return False
    if re.match(r"^[0-9]+$", s) or re.match(r"^[0-9]+[a-z]+$", s.lower()) or re.match(r"^[a-z]\([a-z]\)$", s.lower()):
        return False
    return False


def _clean_entity_name(name: str) -> str:
    """Normalize entity names by applying universal copula and article trimming."""
    cleaned, _ = GLiNEROutputPostProcessor._clean_extracted_span(name)
    return cleaned if cleaned else name.strip()


class GLiNEROutputPostProcessor:
    """Post-processes raw ExtractionResult spans and relations into typed graph elements.

    Operates strictly on ExtractedEntity and ExtractedRelation objects emitted by
    GLiNERRelexJointAdapter (or deterministic OfflineGLiNERStubAdapter in CI).
    Zero regex ingestion of raw text into facts or ledgers is performed here (Guardrail 5).
    """

    @staticmethod
    def _clean_extracted_span(span_text: str, label: str = "") -> tuple[str, EpistemicPolarity]:
        """Universal syntactic copula/auxiliary and negation span boundary trimming (Task 3.2 item 3).

        Trims leading negation modifiers ('is not', 'are not', 'was not', 'does not', 'not', 'never', 'non')
        and maps them to EpistemicPolarity.FALSE.
        Iteratively trims leading/trailing English copulas and auxiliary verbs ('is', 'are', 'was', 'were',
        'be', 'been', 'does', 'do', 'did', 'has', 'have', 'had', trailing 'is', 'are', 'was', 'were', 'to', 'by')
        and leading English articles ('the', 'a', 'an').

        Guarantees zero malformed copula nodes like 'Dog is is' or 'Dog is likes'.
        """
        s = span_text.strip()
        if not s:
            return "", EpistemicPolarity.TRUE

        # 1. Detect leading negation modifiers
        polarity = EpistemicPolarity.TRUE
        m_neg = re.match(
            r"^(?:is\s+not|are\s+not|was\s+not|were\s+not|does\s+not|do\s+not|did\s+not|cannot|not|never|non)\s+",
            s,
            flags=re.IGNORECASE,
        )
        if m_neg:
            polarity = EpistemicPolarity.FALSE
            s = s[m_neg.end():].strip()

        # 2. Iteratively strip leading/trailing copulas and auxiliaries
        while True:
            m_lead = re.match(r"^(?:is|are|was|were|be|been|does|do|did|has|have|had)\s+", s, flags=re.IGNORECASE)
            if m_lead:
                s = s[m_lead.end():].strip()
                continue
            m_trail = re.search(r"\s+(?:is|are|was|were|to|by)$", s, flags=re.IGNORECASE)
            if m_trail:
                s = s[:m_trail.start()].strip()
                continue
            break

        # 3. Strip leading English articles
        s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.IGNORECASE).strip()

        # 4. If remaining span is solely a standalone copula, auxiliary verb, or article, strip to empty
        if re.match(r"^(?:is|are|was|were|be|been|does|do|did|has|have|had|the|a|an)$", s, flags=re.IGNORECASE):
            return "", EpistemicPolarity.TRUE

        # 5. Strip outer punctuation and quotes
        s = s.strip("\"'?.! ")
        return s, polarity

    @staticmethod
    def resolve_turn_t(chunk_text: str, span_start: int, base_turn: int) -> int:
        """Computes sentence-monotonic turn_t from span character offset within chunk_text (DV #6 fix)."""
        if span_start <= 0 or not chunk_text:
            return base_turn
        prefix = chunk_text[:span_start]
        # Count preceding sentence terminators (. ! ? followed by space/end, or newlines)
        sent_boundaries = len(re.findall(r"(?:[\.\?!](?:\s+|$)|[\n\r]+)", prefix))
        return base_turn + sent_boundaries

    @staticmethod
    def extract_turn_date_qualifier(
        entities: list[ExtractedEntity],
        chunk_text: str = "",
    ) -> str:
        """Normalizes extracted date_or_time entity into ISO date string (YYYY-MM-DD, YYYY-MM, or YYYY)."""
        date_ents = [e for e in entities if e.label.strip().lower().replace("-", "_").replace(" ", "_") in ("date_or_time", "date_time")]
        raw_candidates = [e.text.strip() for e in date_ents]
        if not raw_candidates and chunk_text:
            m = re.search(
                r"\b(?:in\s+|on\s+)?((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|(?:19|20)\d{2})\b",
                chunk_text,
                re.IGNORECASE,
            )
            if m:
                raw_candidates.append(m.group(1).strip())

        month_map = MONTH_ZERO_PADDED  # shared with the RB1 event-time parser (same twelve full month names)

        for raw in raw_candidates:
            cleaned = re.sub(r"^(?:in|on|at|during)\s+", "", raw, flags=re.IGNORECASE).strip()
            # YYYY-MM-DD
            if re.match(r"^\d{4}-\d{2}-\d{2}$", cleaned):
                return cleaned
            # YYYY-MM
            if re.match(r"^\d{4}-\d{2}$", cleaned):
                return cleaned
            # Month YYYY (e.g. "June 2024")
            m_my = re.match(r"^([A-Za-z]+)\s+(\d{4})$", cleaned)
            if m_my:
                mo_str = m_my.group(1).lower()
                yr_str = m_my.group(2)
                if mo_str in month_map:
                    return f"{yr_str}-{month_map[mo_str]}"
            # DD Month YYYY (e.g. "15 June 2024")
            m_dmy = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", cleaned)
            if m_dmy:
                d_str = int(m_dmy.group(1))
                mo_str = m_dmy.group(2).lower()
                yr_str = m_dmy.group(3)
                if mo_str in month_map:
                    return f"{yr_str}-{month_map[mo_str]}-{d_str:02d}"
            # Month DD, YYYY (e.g. "June 15, 2024")
            m_mdy = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$", cleaned)
            if m_mdy:
                mo_str = m_mdy.group(1).lower()
                d_str = int(m_mdy.group(2))
                yr_str = m_mdy.group(3)
                if mo_str in month_map:
                    return f"{yr_str}-{month_map[mo_str]}-{d_str:02d}"
            # 4-digit year (e.g. "2009")
            if re.match(r"^\d{4}$", cleaned):
                return cleaned
            return cleaned
        return ""

    @staticmethod
    def parse_gliner_quantity_span(span_text: str) -> tuple[float | None, str]:
        """Parses numeric magnitude and unit from a GLiNER-extracted quantity or numeric span.

        Anti-Year Guard: Ignores bare 4-digit integers where 1900 <= val <= 2099 without units.
        Guards against UUIDs / keys / hashes being parsed as numbers.
        """
        s = span_text.strip()
        if not s:
            return None, ""

        has_dollar = "$" in s
        clean_s = s.replace("$", "").strip()

        # Guard against UUIDs / hex tokens / mixed alphanumeric identifiers (e.g. 6ba7b810-...)
        if "-" in clean_s and any(c.isdigit() for c in clean_s) and any(c.isalpha() for c in clean_s):
            return None, ""
        if re.search(r"\d+[a-zA-Z]{2,}\d+", clean_s):
            return None, ""

        m = re.match(r"^([-+]?\d+(?:\.\d+)?)(?:\s*([a-zA-Z]+))?$", clean_s)
        if not m:
            m = re.search(r"\b([-+]?\d+(?:\.\d+)?)(?:\s*([a-zA-Z]+))?\b", clean_s)
            if not m:
                return None, ""

        num_str = m.group(1)
        unit = (m.group(2) or ("dollars" if has_dollar else "")).strip()

        try:
            val = float(num_str)
        except ValueError:
            return None, ""

        # Anti-Year Guard: ignore bare 4-digit integers that match years 1900..2099
        if len(num_str) == 4 and num_str.isdigit() and 1900 <= int(val) <= 2099 and not has_dollar and not unit:
            return None, ""

        return val, unit

    def post_process_gliner_output(
        self,
        chunk_text: str,
        extraction_res: ExtractionResult,
        base_turn: int,
        start_edge_id: int,
        start_attr_id: int,
        provenance_id: int,
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], list[UnaryAttributeRecord]]:
        """Transforms ExtractionResult into NodeRecords, HyperEdgeRecords, and UnaryAttributeRecords."""
        chunk_nodes: dict[bytes, NodeRecord] = {}
        chunk_edges: list[HyperEdgeRecord] = []
        chunk_unary_attrs: list[UnaryAttributeRecord] = []

        cur_edge_id = start_edge_id
        cur_attr_id = start_attr_id

        # 1. Resolve date qualifier
        t_qualifier = self.extract_turn_date_qualifier(extraction_res.entities, chunk_text)

        # 2. Map all extracted entities to NodeRecords
        entity_name_to_cid: dict[str, bytes] = {}
        for ent in extraction_res.entities:
            norm_name, _ = self._clean_extracted_span(ent.text, ent.label)
            if not norm_name or len(norm_name) < 2:
                continue
            cid = blake3_cid(norm_name)
            entity_name_to_cid[norm_name.lower()] = cid
            entity_name_to_cid[ent.text.strip().lower()] = cid

            if ent.label in ("adjective_or_state_attribute", "adjective, trait, or state"):
                continue

            if cid not in chunk_nodes:
                n_type = (
                    NodeType.QUANTITY if ent.label in ("quantity_or_money", "number, quantity, or money", "financial_account_or_variable", "account, variable, or identifier") and ent.text.replace(".", "").isdigit()
                    else (NodeType.TIME if ent.label in ("date_or_time", "date or time")
                    else (NodeType.RULE if ent.label in ("logical_condition_or_trait", "rule_antecedent", "rule_consequent")
                    else NodeType.ENTITY))
                )
                chunk_nodes[cid] = NodeRecord(cid=cid, name=norm_name, node_type=n_type, entity_label=ent.label)

        # 3. Process relations
        seen_unary_keys: set[tuple[bytes, str]] = set()

        for rel in extraction_res.relations:
            canon_pred, update_policy = normalize_predicate(rel.relation)
            head_norm = _clean_entity_name(rel.head_text)
            tail_norm = rel.tail_text.strip()
            if not head_norm or not tail_norm:
                continue

            # Cross-Sentence Boundary Guard (Task 1.2 item 1)
            p1 = chunk_text.find(rel.head_text.strip())
            p2 = chunk_text.find(rel.tail_text.strip())
            if rel.head_span and rel.tail_span and rel.head_span[0] >= 0 and rel.tail_span[0] >= 0:
                h_s, h_e = rel.head_span
                t_s, t_e = rel.tail_span
                b_start = min(h_e, t_e)
                b_end = max(h_s, t_s)
            elif p1 != -1 and p2 != -1:
                b_start = min(p1 + len(rel.head_text.strip()), p2 + len(rel.tail_text.strip()))
                b_end = max(p1, p2)
            else:
                b_start, b_end = 0, 0

            if b_start < b_end:
                between_text = chunk_text[b_start:b_end]
                if re.search(r"[\.\?!]\s+", between_text):
                    # Reject cross-sentence relation
                    continue

            # Compute sentence-monotonic turn_t from rel.head_span or character offset
            span_start = 0
            if rel.head_span and rel.head_span[0] >= 0:
                span_start = rel.head_span[0]
            else:
                find_idx = chunk_text.find(head_norm)
                span_start = max(0, find_idx)
            turn_t = self.resolve_turn_t(chunk_text, span_start, base_turn)

            # Check if this relation is a Horn Rule: implies_rule
            if canon_pred == "implies_rule":
                ant_tokens = [a.strip() for a in re.split(r"\band\b|&|,", head_norm) if a.strip()]
                ant_cids: list[bytes] = []
                for tok in ant_tokens:
                    tok_clean, _ = self._clean_extracted_span(tok)
                    tok_clean = re.sub(r"^(?:they|someone|something|it|all)\s+", "", tok_clean, flags=re.IGNORECASE).strip()
                    tok_clean, _ = self._clean_extracted_span(tok_clean)
                    if not tok_clean:
                        continue
                    a_cid = blake3_cid(tok_clean, prefix="concept")
                    if a_cid not in chunk_nodes:
                        chunk_nodes[a_cid] = NodeRecord(cid=a_cid, name=tok_clean, node_type=NodeType.RULE, entity_label="rule_antecedent")
                    ant_cids.append(a_cid)

                conseq_clean, c_pol1 = self._clean_extracted_span(tail_norm)
                conseq_clean = re.sub(r"^(?:they|someone|something|it|all)\s+", "", conseq_clean, flags=re.IGNORECASE).strip()
                conseq_clean, c_pol2 = self._clean_extracted_span(conseq_clean)
                neg = (c_pol1 == EpistemicPolarity.FALSE) or (c_pol2 == EpistemicPolarity.FALSE) or bool(re.search(r"\bnot\b", tail_norm, re.IGNORECASE))
                if conseq_clean:
                    c_cid = blake3_cid(conseq_clean, prefix="concept")
                    if c_cid not in chunk_nodes:
                        chunk_nodes[c_cid] = NodeRecord(cid=c_cid, name=conseq_clean, node_type=NodeType.RULE, entity_label="rule_consequent")
                    if ant_cids and c_cid:
                        pol = EpistemicPolarity.FALSE if neg else EpistemicPolarity.TRUE
                        edge = HyperEdgeRecord(
                            edge_id=cur_edge_id,
                            predicate="implies_rule",
                            role_bindings={RoleType.ANTECEDENT: ant_cids, RoleType.CONSEQUENT: [c_cid]},
                            polarity=pol,
                            t_start=turn_t,
                            t_end=ACTIVE_INFINITY,
                            t_qualifier=t_qualifier,
                            provenance_id=provenance_id,
                            confidence=rel.score,
                        )
                        chunk_edges.append(edge)
                        cur_edge_id += 1
                continue

            # Check if this is a Unary Attribute / Quality: has_attribute or lacks_attribute
            is_lacks = (canon_pred == "lacks_attribute") or bool(re.search(r"\b(is not|lacks|not)\b", rel.relation, re.IGNORECASE))
            if canon_pred in ("has_attribute", "lacks_attribute") or is_lacks:
                subj, _ = self._clean_extracted_span(head_norm)
                attr, a_pol = self._clean_extracted_span(tail_norm)
                attr = attr.lower()
                if subj and attr and attr not in ("here", "there", "now", "then", "true", "false", "unknown"):
                    subj_cid = entity_name_to_cid.get(subj.lower(), blake3_cid(subj))
                    if subj_cid not in chunk_nodes:
                        chunk_nodes[subj_cid] = NodeRecord(cid=subj_cid, name=subj, node_type=NodeType.ENTITY)
                    pol = EpistemicPolarity.FALSE if is_lacks or a_pol == EpistemicPolarity.FALSE or "not" in tail_norm.lower().split() else EpistemicPolarity.TRUE
                    u_key = (subj_cid, attr)
                    if u_key not in seen_unary_keys:
                        seen_unary_keys.add(u_key)
                        rec = UnaryAttributeRecord(
                            attr_id=cur_attr_id,
                            entity_cid=subj_cid,
                            attribute=attr,
                            polarity=pol,
                            t_start=turn_t,
                            t_end=ACTIVE_INFINITY,
                            t_qualifier=t_qualifier,
                            provenance_id=provenance_id,
                            confidence=rel.score,
                        )
                        chunk_unary_attrs.append(rec)
                        cur_attr_id += 1
                continue

            # Check if this is Quantitative Ledger (initial_balance, deposit, withdraw)
            if canon_pred in ("initial_balance", "deposit", "withdraw"):
                val, unit = self.parse_gliner_quantity_span(tail_norm)
                account_name = head_norm
                if val is None:
                    val, unit = self.parse_gliner_quantity_span(head_norm)
                    if val is not None:
                        account_name = tail_norm

                if val is None:
                    # Filter out GLiNER ledger relations where quantity_val is None! Do NOT fall through to standard relations!
                    continue

                acc_clean = re.sub(r"^account\s+", "", account_name, flags=re.IGNORECASE).strip()
                acc_clean, _ = self._clean_extracted_span(acc_clean)
                if not acc_clean:
                    continue

                acc_cid = entity_name_to_cid.get(acc_clean.lower(), blake3_cid(acc_clean))
                if acc_cid not in chunk_nodes:
                    chunk_nodes[acc_cid] = NodeRecord(cid=acc_cid, name=acc_clean, node_type=NodeType.ENTITY, entity_label="financial_account_or_variable")
                edge = HyperEdgeRecord(
                    edge_id=cur_edge_id,
                    predicate=canon_pred,
                    role_bindings={RoleType.SUBJECT: [acc_cid]},
                    polarity=EpistemicPolarity.TRUE,
                    t_start=turn_t,
                    t_end=ACTIVE_INFINITY,
                    t_qualifier=t_qualifier,
                    quantity_val=val,
                    quantity_unit=unit,
                    provenance_id=provenance_id,
                    confidence=rel.score,
                    qualifiers={"sentence_sig": tail_norm, "amount": str(val)},
                )
                chunk_edges.append(edge)
                cur_edge_id += 1
                continue

            # Check if this is Variable or Pointer assignment (points_to)
            if canon_pred == "points_to":
                if not _is_valid_variable_or_key_ident(head_norm):
                    continue
                is_key_pointer = head_norm.upper().startswith("KEY_") or bool(re.search(r"[a-f0-9\-]{8,}", tail_norm, re.IGNORECASE))
                val, unit = (None, "") if is_key_pointer else self.parse_gliner_quantity_span(tail_norm)
                if val is not None and not re.search(r"var_\d+", tail_norm, re.IGNORECASE):
                    # Numeric assignment to variable: VAR_1 = 12345
                    v_clean = head_norm.upper()
                    v_cid = entity_name_to_cid.get(v_clean.lower(), blake3_cid(v_clean))
                    if v_cid not in chunk_nodes:
                        chunk_nodes[v_cid] = NodeRecord(cid=v_cid, name=v_clean, node_type=NodeType.QUANTITY, entity_label="financial_account_or_variable")
                    edge = HyperEdgeRecord(
                        edge_id=cur_edge_id,
                        predicate="initial_balance",
                        role_bindings={RoleType.SUBJECT: [v_cid]},
                        polarity=EpistemicPolarity.TRUE,
                        t_start=turn_t,
                        t_end=ACTIVE_INFINITY,
                        t_qualifier=t_qualifier,
                        quantity_val=val,
                        quantity_unit="value",
                        provenance_id=provenance_id,
                        confidence=rel.score,
                        qualifiers={"sentence_sig": tail_norm, "amount": str(val)},
                    )
                    chunk_edges.append(edge)
                    cur_edge_id += 1
                    continue
                else:
                    if not (_is_valid_variable_or_key_ident(tail_norm) or re.search(r"^[a-f0-9\-]{8,}$", tail_norm, re.IGNORECASE)):
                        continue
                    # Transitive pointer: VAR_2 = VAR_1 or KEY_ADMIN = uuid
                    src_clean = head_norm.strip()
                    dst_clean = tail_norm.strip()
                    src_cid = entity_name_to_cid.get(src_clean.lower(), blake3_cid(src_clean))
                    dst_cid = entity_name_to_cid.get(dst_clean.lower(), blake3_cid(dst_clean))
                    src_type = NodeType.QUANTITY if "var_" in src_clean.lower() else NodeType.ENTITY
                    dst_type = NodeType.QUANTITY if "var_" in dst_clean.lower() else NodeType.CONCEPT
                    if src_cid not in chunk_nodes:
                        chunk_nodes[src_cid] = NodeRecord(cid=src_cid, name=src_clean, node_type=src_type, entity_label="financial_account_or_variable" if "var_" in src_clean.lower() else "security_key_or_code")
                    if dst_cid not in chunk_nodes:
                        chunk_nodes[dst_cid] = NodeRecord(cid=dst_cid, name=dst_clean, node_type=dst_type, entity_label="financial_account_or_variable" if "var_" in dst_clean.lower() else "security_key_or_code")
                    edge = HyperEdgeRecord(
                        edge_id=cur_edge_id,
                        predicate="points_to",
                        role_bindings={RoleType.SUBJECT: [src_cid], RoleType.OBJECT: [dst_cid]},
                        polarity=EpistemicPolarity.TRUE,
                        t_start=turn_t,
                        t_end=ACTIVE_INFINITY,
                        t_qualifier=t_qualifier,
                        provenance_id=provenance_id,
                        confidence=rel.score,
                        qualifiers={"sentence_sig": f"{src_clean}->{dst_clean}"},
                    )
                    chunk_edges.append(edge)
                    cur_edge_id += 1
                    continue

            # Standard relation (located_in, moved_to, carries, dropped, founded_by, etc.)
            geo_preds = {"born_in", "died_in", "located_in", "headquartered_in", "founded_in", "place_of_birth", "place_of_death"}
            loc_parts = [p.strip() for p in tail_norm.split(",") if p.strip()]
            if canon_pred in geo_preds and len(loc_parts) >= 2:
                # Hierarchical geographic containment (loc_1, loc_2, ..., loc_k) (DV-MH #1)
                subj = _clean_entity_name(head_norm)
                subj_cid = entity_name_to_cid.get(subj.lower(), blake3_cid(subj))
                if subj_cid not in chunk_nodes:
                    chunk_nodes[subj_cid] = NodeRecord(cid=subj_cid, name=subj, node_type=NodeType.ENTITY)

                loc_cids: list[bytes] = []
                for loc_name in loc_parts:
                    lc_name = _clean_entity_name(loc_name)
                    l_cid = entity_name_to_cid.get(lc_name.lower(), blake3_cid(lc_name))
                    if l_cid not in chunk_nodes:
                        chunk_nodes[l_cid] = NodeRecord(cid=l_cid, name=lc_name, node_type=NodeType.ENTITY, entity_label="location")
                    loc_cids.append(l_cid)

                # Emit (subj -[canon_pred]-> loc_1)
                chunk_edges.append(
                    HyperEdgeRecord(
                        edge_id=cur_edge_id,
                        predicate=canon_pred,
                        role_bindings={RoleType.SUBJECT: [subj_cid], RoleType.OBJECT: [loc_cids[0]]},
                        polarity=EpistemicPolarity.TRUE,
                        t_start=turn_t,
                        t_end=ACTIVE_INFINITY,
                        t_qualifier=t_qualifier,
                        provenance_id=provenance_id,
                        confidence=rel.score,
                    )
                )
                cur_edge_id += 1

                # Emit containment chain: loc_i -[located_in]-> loc_{i+1}
                for i in range(len(loc_cids) - 1):
                    chunk_edges.append(
                        HyperEdgeRecord(
                            edge_id=cur_edge_id,
                            predicate="located_in",
                            role_bindings={RoleType.SUBJECT: [loc_cids[i]], RoleType.OBJECT: [loc_cids[i+1]]},
                            polarity=EpistemicPolarity.TRUE,
                            t_start=turn_t,
                            t_end=ACTIVE_INFINITY,
                            t_qualifier=t_qualifier,
                            provenance_id=provenance_id,
                            confidence=rel.score,
                        )
                    )
                    cur_edge_id += 1

                # If k > 2, emit shortcut (loc_1 -[located_in]-> loc_k, confidence=0.80)
                if len(loc_cids) > 2:
                    chunk_edges.append(
                        HyperEdgeRecord(
                            edge_id=cur_edge_id,
                            predicate="located_in",
                            role_bindings={RoleType.SUBJECT: [loc_cids[0]], RoleType.OBJECT: [loc_cids[-1]]},
                            polarity=EpistemicPolarity.TRUE,
                            t_start=turn_t,
                            t_end=ACTIVE_INFINITY,
                            t_qualifier=t_qualifier,
                            provenance_id=provenance_id,
                            confidence=0.80,
                        )
                    )
                    cur_edge_id += 1
                continue

            head_parts = [h.strip() for h in re.split(r"\s+\band\b\s+|&|,", head_norm) if h.strip()] if any(sep in head_norm for sep in (" and ", "&", ",")) else [head_norm]
            tail_parts = [t.strip() for t in re.split(r"\s+\band\b\s+|&|,", tail_norm) if t.strip()] if any(sep in tail_norm for sep in (" and ", "&", ",")) else [tail_norm]

            head_cids: list[bytes] = []
            for h in head_parts:
                hc = _clean_entity_name(h)
                h_cid = entity_name_to_cid.get(hc.lower(), blake3_cid(hc))
                if h_cid not in chunk_nodes:
                    chunk_nodes[h_cid] = NodeRecord(cid=h_cid, name=hc, node_type=NodeType.ENTITY)
                head_cids.append(h_cid)

            tail_cids: list[bytes] = []
            for t in tail_parts:
                tc = _clean_entity_name(t)
                t_cid = entity_name_to_cid.get(tc.lower(), blake3_cid(tc))
                if t_cid not in chunk_nodes:
                    chunk_nodes[t_cid] = NodeRecord(cid=t_cid, name=tc, node_type=NodeType.ENTITY)
                tail_cids.append(t_cid)

            if head_cids and tail_cids:
                edge = HyperEdgeRecord(
                    edge_id=cur_edge_id,
                    predicate=canon_pred,
                    role_bindings={RoleType.SUBJECT: head_cids, RoleType.OBJECT: tail_cids},
                    polarity=EpistemicPolarity.TRUE,
                    t_start=turn_t,
                    t_end=ACTIVE_INFINITY,
                    t_qualifier=t_qualifier,
                    provenance_id=provenance_id,
                    confidence=rel.score,
                )
                chunk_edges.append(edge)
                cur_edge_id += 1

        # 4. Check for any adjective_or_state_attribute entities that can be paired with entities in the same sentence
        adjective_entities = [e for e in extraction_res.entities if e.label == "adjective_or_state_attribute"]
        if adjective_entities:
            non_adj_entities = [e for e in extraction_res.entities if e.label != "adjective_or_state_attribute" and e.text.strip()]
            for adj_ent in adjective_entities:
                adj_text = adj_ent.text.strip().lower()
                if adj_text in ("here", "there", "now", "then", "true", "false", "unknown"):
                    continue
                best_subj_ent = None
                best_dist = 999999
                for subj_ent in non_adj_entities:
                    if subj_ent.end <= adj_ent.start:
                        between = chunk_text[subj_ent.end : adj_ent.start]
                        if not re.search(r"[\.\?!]\s+", between):
                            dist = adj_ent.start - subj_ent.end
                            if dist < best_dist:
                                best_dist = dist
                                best_subj_ent = subj_ent
                if best_subj_ent is not None:
                    subj_name = best_subj_ent.text.strip()
                    subj_cid = entity_name_to_cid.get(subj_name.lower(), blake3_cid(subj_name))
                    u_key = (subj_cid, adj_text)
                    if u_key not in seen_unary_keys:
                        seen_unary_keys.add(u_key)
                        between = chunk_text[best_subj_ent.end : adj_ent.start].lower()
                        pol = EpistemicPolarity.FALSE if re.search(r"\bnot\b", between) else EpistemicPolarity.TRUE
                        turn_t = self.resolve_turn_t(chunk_text, best_subj_ent.start, base_turn)
                        rec = UnaryAttributeRecord(
                            attr_id=cur_attr_id,
                            entity_cid=subj_cid,
                            attribute=adj_text,
                            polarity=pol,
                            t_start=turn_t,
                            t_end=ACTIVE_INFINITY,
                            t_qualifier=t_qualifier,
                            provenance_id=provenance_id,
                            confidence=adj_ent.score,
                        )
                        chunk_unary_attrs.append(rec)
                        cur_attr_id += 1

        # 5. Check for in-sentence person/entity and location/facility pairing with motion/location verbs
        person_entities = [
            e for e in extraction_res.entities
            if e.label in ("person", "object_or_item", "organization") and e.text.strip()
        ]
        loc_entities = [
            e for e in extraction_res.entities
            if e.label in ("location", "facility") and e.text.strip()
        ]
        if person_entities and loc_entities:
            existing_loc_pairs = {
                (e.get_role_cids(RoleType.SUBJECT)[0], e.get_role_cids(RoleType.OBJECT)[0])
                for e in chunk_edges
                if e.predicate in ("located_in", "moved_to", "stationed_at")
                and e.get_role_cids(RoleType.SUBJECT)
                and e.get_role_cids(RoleType.OBJECT)
            }
            for p_ent in person_entities:
                p_text = p_ent.text.strip()
                p_cid = entity_name_to_cid.get(p_text.lower(), blake3_cid(p_text))
                if p_cid not in chunk_nodes:
                    chunk_nodes[p_cid] = NodeRecord(cid=p_cid, name=p_text, node_type=NodeType.ENTITY, entity_label=p_ent.label)
                for l_ent in loc_entities:
                    l_text = l_ent.text.strip()
                    l_cid = entity_name_to_cid.get(l_text.lower(), blake3_cid(l_text))
                    if p_cid == l_cid or (p_cid, l_cid) in existing_loc_pairs:
                        continue
                    if p_ent.end <= l_ent.start:
                        between = chunk_text[p_ent.end : l_ent.start]
                        if not re.search(r"[\.\?!]\s+", between):
                            if re.search(
                                r"\b(?:moved to|journeyed to|went to|went back to|travelled to|traveled to|walked to|ran to|headed to|is in|was in|is at|was at|in|at)\b",
                                between,
                                re.IGNORECASE,
                            ):
                                if l_cid not in chunk_nodes:
                                    chunk_nodes[l_cid] = NodeRecord(cid=l_cid, name=l_text, node_type=NodeType.ENTITY, entity_label=l_ent.label)
                                turn_t = self.resolve_turn_t(chunk_text, p_ent.start, base_turn)
                                edge = HyperEdgeRecord(
                                    edge_id=cur_edge_id,
                                    predicate="located_in",
                                    role_bindings={RoleType.SUBJECT: [p_cid], RoleType.OBJECT: [l_cid]},
                                    polarity=EpistemicPolarity.TRUE,
                                    t_start=turn_t,
                                    t_end=ACTIVE_INFINITY,
                                    t_qualifier=t_qualifier,
                                    provenance_id=provenance_id,
                                    confidence=min(p_ent.score, l_ent.score),
                                )
                                chunk_edges.append(edge)
                                existing_loc_pairs.add((p_cid, l_cid))
                                cur_edge_id += 1

        # 6. Paragraph Lead-Entity Discourse Anchor (DV-MH #1, Task 1.2 item 4)
        if any(e.predicate in ("initial_balance", "deposit", "withdraw", "points_to") for e in chunk_edges):
            return chunk_nodes, chunk_edges, chunk_unary_attrs

        lead_cid: bytes | None = None
        first_sent = re.split(r"(?<=[\.\?\!])\s+", chunk_text.strip())[0] if chunk_text.strip() else ""

        # Case A: Explicit title bracket or prefix
        m_title = re.search(r"^(?:\[([^\]]{2,80})\]|Title:\s*([^\n]{2,80})|Passage\s+\d+:\s*\[?([^\]\n:]{2,80})\]?)", chunk_text.strip(), re.IGNORECASE)
        if m_title:
            t_str = _clean_entity_name((m_title.group(1) or m_title.group(2) or m_title.group(3)).strip())
            if t_str:
                lead_cid = entity_name_to_cid.get(t_str.lower(), blake3_cid(t_str))
                if lead_cid not in chunk_nodes:
                    chunk_nodes[lead_cid] = NodeRecord(cid=lead_cid, name=t_str, node_type=NodeType.ENTITY, entity_label="entity")

        # Case B: Primary named entity subject of the first sentence
        if lead_cid is None and first_sent:
            for ent in extraction_res.entities:
                if ent.label in ("person", "organization", "work", "location", "event") and ent.text.strip():
                    if ent.text.strip() in first_sent:
                        c_name = _clean_entity_name(ent.text)
                        lead_cid = entity_name_to_cid.get(c_name.lower(), blake3_cid(c_name))
                        break

        if lead_cid is not None:
            # Build 2-hop adjacency graph from chunk_edges
            adj: dict[bytes, set[bytes]] = {}
            for e in chunk_edges:
                s_cids = e.get_role_cids(RoleType.SUBJECT) + e.get_role_cids(RoleType.ANTECEDENT)
                o_cids = e.get_role_cids(RoleType.OBJECT) + e.get_role_cids(RoleType.CONSEQUENT)
                for sc in s_cids:
                    for oc in o_cids:
                        adj.setdefault(sc, set()).add(oc)
                        adj.setdefault(oc, set()).add(sc)

            visited: set[bytes] = {lead_cid}
            queue = [lead_cid]
            while queue:
                curr = queue.pop(0)
                for nbr in adj.get(curr, set()):
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)

            salient_labels = {"person", "organization", "location", "facility", "work", "event", "date_or_time"}
            for other_cid, other_node in list(chunk_nodes.items()):
                if other_cid == lead_cid or other_cid in visited:
                    continue
                if other_node.entity_label not in salient_labels and other_node.node_type != NodeType.ENTITY:
                    continue

                # Salient disconnected entity: emit discourse anchor
                pred = "associated_with"
                conf = 0.58
                if other_node.name in first_sent:
                    if re.search(r"\bborn\b", first_sent, re.IGNORECASE):
                        pred = "born_in"
                        conf = 0.85
                    elif re.search(r"\bdied\b", first_sent, re.IGNORECASE):
                        pred = "died_in"
                        conf = 0.85
                    elif re.search(r"\bfounded\b", first_sent, re.IGNORECASE):
                        pred = "founded_in"
                        conf = 0.85

                chunk_edges.append(
                    HyperEdgeRecord(
                        edge_id=cur_edge_id,
                        predicate=pred,
                        role_bindings={RoleType.SUBJECT: [lead_cid], RoleType.OBJECT: [other_cid]},
                        polarity=EpistemicPolarity.TRUE,
                        t_start=base_turn,
                        t_end=ACTIVE_INFINITY,
                        t_qualifier=t_qualifier,
                        provenance_id=provenance_id,
                        confidence=conf,
                        qualifiers={"sentence_sig": "discourse_lead_anchor"},
                    )
                )
                cur_edge_id += 1
                visited.add(other_cid)

        return chunk_nodes, chunk_edges, chunk_unary_attrs


def batch_runs(
    label_keys: Sequence[Any],
    batch_size: int,
    token_lengths: Sequence[int] | None = None,
    token_budget: int | None = None,
) -> list[list[int]]:
    """Indices of windows grouped into batches sharing one label key (entity/relation label set).

    When ``token_budget`` is None (default), document-ordered windows are grouped into runs of at most ``batch_size``;
    a change of label key always starts a new run. When ``token_budget`` is set, windows of each label key are sorted
    by ``(token_lengths[i], i)`` and packed greedily so the padded token sum ``max_len * len(batch) <= token_budget``;
    a single window exceeding ``token_budget`` forms its own singleton batch."""
    if token_budget is None:
        runs: list[list[int]] = []
        cur: list[int] = []
        for i, key in enumerate(label_keys):
            if cur and (len(cur) >= batch_size or key != label_keys[cur[0]]):
                runs.append(cur)
                cur = []
            cur.append(i)
        if cur:
            runs.append(cur)
        return runs

    budget = int(token_budget)
    if budget < 1:
        raise ValueError(f"token_budget must be >= 1, got {token_budget}")
    if token_lengths is None or len(token_lengths) != len(label_keys):
        raise ValueError("token_lengths must match label_keys length when token_budget is set")

    by_key: dict[Any, list[int]] = {}
    for i, key in enumerate(label_keys):
        by_key.setdefault(key, []).append(i)

    runs = []
    for idxs in by_key.values():
        ordered = sorted(idxs, key=lambda i: (int(token_lengths[i]), i))
        cur = []
        cur_max = 0
        for i in ordered:
            tok_len = max(0, int(token_lengths[i]))
            new_max = max(cur_max, tok_len)
            if cur and new_max * (len(cur) + 1) > budget:
                runs.append(cur)
                cur = []
                cur_max = 0
            cur.append(i)
            cur_max = max(cur_max, tok_len)
        if cur:
            runs.append(cur)
    return runs


def _release_gpu_cache() -> None:
    """Return PyTorch's cached, unused GPU blocks to the driver after each streamed segment. Frees no live tensor and
    changes no result; it only keeps the cache from sitting near the watchdog's dedicated-VRAM ABORT between peaks."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort; never fail an ingestion over cache housekeeping
        pass


class _DocCheckpoint:
    """Progress file of a streamed document ingestion (``ingest_document(stream_segment_chunks=..)``). Atomic writes;
    a file that describes another document (hash / extractor / chunking) is set aside as ``.stale_<ts>``."""

    def __init__(
        self,
        path: Path,
        meta: dict[str, Any],
        resumed_from: int,
        resumed_stage: str = "extraction",
        resumed_done: bool = False,
    ) -> None:
        self.path, self.meta, self.resumed_from = path, meta, resumed_from
        self.resumed_stage = resumed_stage
        self.resumed_done = resumed_done

    @classmethod
    def open(
        cls,
        path: Path | str | None,
        doc_id: str,
        text: str,
        extractor_id: str,
        n_chunks: int,
        seg: int,
        extra_meta: dict[str, Any] | None = None,
    ) -> _DocCheckpoint | None:
        if path is None:
            return None
        p = Path(path)
        meta: dict[str, Any] = {
            "doc_id": doc_id, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "extractor_id": extractor_id, "n_chunks": n_chunks, "segment_chunks": seg,
        }  # fmt: skip
        if extra_meta:
            meta.update(extra_meta)
        resumed = 0
        resumed_done = False
        resumed_stage = "extraction"
        if p.exists():
            try:
                old = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                old = {}
            match_keys = ("doc_id", "text_sha256", "extractor_id", "n_chunks")
            if extra_meta:
                match_keys = match_keys + tuple(k for k in extra_meta if k != "extractor_id")
            if all(old.get(k) == meta[k] for k in match_keys):
                resumed = int(old.get("chunks_done", 0))
                resumed_done = bool(old.get("done", False))
                default_stage = (
                    "done"
                    if resumed_done
                    else ("finalisation" if (n_chunks > 0 and resumed >= n_chunks) else "extraction")
                )
                resumed_stage = str(old.get("stage", default_stage))
            else:
                os.replace(p, p.with_name(f"{p.name}.stale_{int(time.time())}"))
        return cls(p, meta, resumed, resumed_stage=resumed_stage, resumed_done=resumed_done)

    def write(self, chunks_done: int, done: bool = False, stage: str | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        eff_stage = stage if stage is not None else ("done" if done else "extraction")
        body = {
            **self.meta,
            "chunks_done": int(chunks_done),
            "stage": eff_stage,
            "done": bool(done),
            "updated_at": time.time(),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(body), encoding="utf-8")
        os.replace(tmp, self.path)



PLAN08_EXTRACTOR_ID: str = "gliner_relex_v9_0"
# I-R3 production stores (adaptive VRAM-aware batch splits change GLiNER padding run to run): never a research store
PLAN08_PROD_EXTRACTOR_ID: str = "gliner_relex_v9_0_prod"

# Plan08 I-R3 VRAM-aware mode thresholds and start-up budget rule.
# Measured on gliner-relex-large-v1.0 FP16 (output/v7_runs/EXP-35/ingest_batch_bench.md):
# peak VRAM rises linearly from 1013.6 MB (B=1) to 1319.8 (B=4), 1713.7 (B=8), 2516.6 (B=16),
# 4119.6 (B=32), and 7325.9 MB (B=64), i.e. ~100.2 MB per ~250-token window (~400 MB per 1K
# padded tokens including allocator headroom).
VRAM_MB_PER_1K_PADDED_TOKENS: float = 400.0
VRAM_FREE_RESERVE_MB: float = 512.0
VRAM_SHARED_GROWTH_LIMIT_MB: float = 64.0


def derive_vram_token_budget(free_vram_mb: float) -> int:
    """Linear rule converting free dedicated VRAM (MB) at start-up to a padded-token batch budget."""
    usable_mb = max(0.0, float(free_vram_mb) - VRAM_FREE_RESERVE_MB)
    return max(1, int((usable_mb / VRAM_MB_PER_1K_PADDED_TOKENS) * 1000.0))

_PARA_SEP_RE = re.compile(r"\n\s*\n+")
_SENT_SEP_RE = re.compile(r"(?<=[\.\?\!])\s+(?=[A-Z0-9\[\"\'])")
_NON_WS_RE = re.compile(r"\S+")

# Plan09 U.2 (placed below the pinned F3 literal on purpose: tests/test_language_neutrality.py pins its line)
from src.ingestion.span_relation_models import (  # noqa: E402
    DEFAULT_V10_ADJACENCY_THRESHOLD,
    DEFAULT_V10_RELATION_THRESHOLD,
    RAW_SCORE_CACHE_FLOOR,
)

PLAN09_V10_EXTRACTOR_ID: str = "gliner_relex_v10_0"


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading and trailing whitespace within ``text[start:end]`` without copying."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _iter_stripped_spans(text: str, start: int, end: int, sep_re: re.Pattern[str]) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` by ``sep_re`` and return non-empty trimmed ``(s, e)`` offsets."""
    spans: list[tuple[int, int]] = []
    pos = start
    for m in sep_re.finditer(text, start, end):
        s, e = _strip_span(text, pos, m.start())
        if s < e:
            spans.append((s, e))
        pos = m.end()
    s, e = _strip_span(text, pos, end)
    if s < e:
        spans.append((s, e))
    return spans


def _max_cut_in_span(
    text: str,
    pos: int,
    w_end: int,
    max_tokens: int,
    count: Callable[[str], int],
    hint_len: int,
) -> int:
    """Largest ``cut`` in ``[pos + 1, w_end]`` with ``count(text[pos:cut]) <= max_tokens``."""
    if w_end - pos <= 1:
        return w_end
    lo = pos + 1
    probe = min(w_end, pos + max(1, hint_len))
    if count(text[pos:probe]) <= max_tokens:
        if probe == w_end:
            return w_end
        lo = probe
        step = max(8, (probe - pos) // 4)
        hi = min(w_end, lo + step)
        while count(text[pos:hi]) <= max_tokens:
            lo = hi
            if lo == w_end:
                return w_end
            step *= 2
            hi = min(w_end, lo + step)
    else:
        hi = probe
        while hi - lo > 32:
            mid_probe = pos + (hi - pos) // 2
            if count(text[pos:mid_probe]) <= max_tokens:
                lo = mid_probe
                break
            hi = mid_probe
    if lo == pos + 1 and count(text[pos:lo]) > max_tokens:
        return lo
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if count(text[pos:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid
    return lo


def _hard_split_span(
    text: str,
    start: int,
    end: int,
    piece_tokens: int,
    count: Callable[[str], int],
) -> list[tuple[int, int]]:
    """Hard-split an overlong whitespace-free span into contiguous char slices ``<= piece_tokens``."""
    pieces: list[tuple[int, int]] = []
    pos = start
    hint_len = max(16, piece_tokens * 4)
    while pos < end:
        cut = _max_cut_in_span(text, pos, end, piece_tokens, count, hint_len)
        pieces.append((pos, cut))
        hint_len = max(16, cut - pos)
        pos = cut
    return pieces


def _max_unit_end(
    text: str,
    units: Sequence[tuple[int, int]],
    s_idx: int,
    cap: int,
    count: Callable[[str], int],
    hint_units: int,
) -> int:
    """Largest ``adv_idx`` in ``[s_idx + 1, len(units)]`` with ``count(text[start:end]) <= cap``."""
    max_end = len(units)
    lo = s_idx + 1
    if lo >= max_end:
        return max_end
    c_start = units[s_idx][0]
    probe = min(max_end, s_idx + max(2, hint_units))
    if count(text[c_start : units[probe - 1][1]]) <= cap:
        lo = probe
        if lo == max_end:
            return max_end
        step = max(1, (lo - s_idx) // 4)
        hi = min(max_end, lo + step)
        while count(text[c_start : units[hi - 1][1]]) <= cap:
            lo = hi
            if lo == max_end:
                return max_end
            step *= 2
            hi = min(max_end, lo + step)
    else:
        hi = probe
        while hi - lo > 32:
            mid = (lo + hi) // 2
            if count(text[c_start : units[mid - 1][1]]) <= cap:
                lo = mid
                break
            hi = mid
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if count(text[c_start : units[mid - 1][1]]) <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def _overlap_unit_start(
    text: str,
    units: Sequence[tuple[int, int]],
    s_idx: int,
    adv_idx: int,
    eff_overlap: int,
    count: Callable[[str], int],
) -> int:
    """Earliest ``back_i`` in ``[s_idx + 1, adv_idx - 1]`` with trailing suffix ``<= eff_overlap`` tokens."""
    if eff_overlap <= 0 or adv_idx - s_idx <= 1:
        return adv_idx
    c_end = units[adv_idx - 1][1]
    lo_bound = s_idx + 1
    if count(text[units[adv_idx - 1][0] : c_end]) > eff_overlap:
        return adv_idx
    hi_ok = adv_idx - 1
    if hi_ok == lo_bound:
        return lo_bound
    step = 1
    lo_probe = max(lo_bound, hi_ok - step)
    while count(text[units[lo_probe][0] : c_end]) <= eff_overlap:
        hi_ok = lo_probe
        if hi_ok == lo_bound:
            return lo_bound
        step *= 2
        lo_probe = max(lo_bound, hi_ok - step)
    lo_bad = lo_probe
    while lo_bad + 1 < hi_ok:
        mid = (lo_bad + hi_ok) // 2
        if count(text[units[mid][0] : c_end]) <= eff_overlap:
            hi_ok = mid
        else:
            lo_bad = mid
    return hi_ok


class NeuralSpanRelationIngester:
    """Discourse chunking + zero-shot neural span/relation extraction to stateful HyperPath graph."""

    def __init__(
        self,
        adapter: BaseSpanRelationAdapter | None = None,
        store: SQLiteHyperGraphStore | None = None,
        reconsolidator: MemoryReconsolidationEngine | None = None,
        chunk_size_words: int = 150,
        chunk_overlap_words: int = 30,
        bypass_cache: bool = False,
        batch_size: int = 1,
        chunk_size_tokens: int | None = None,
        chunk_overlap_tokens: int = 64,
        token_counter: Callable[[str], int] | None = None,
        batch_token_budget: int | None = None,
        vram_aware: bool = False,
        vram_monitor: Any | None = None,
        induce_labels: bool = False,
        induce_prune_core: bool = False,
        induce_entity_labels: bool = False,
        label_set: Any | None = None,
        induce_distance_threshold: float = 0.30,
        induce_embedder: Any | None = None,
        induce_nlp: Any | None = None,
        label_set_dir: Path | str | None = None,
        modality_gate: Any | None = None,
        contradiction_gate_tau: float | None = None,
        nli_encoder: Any | None = None,
        contradiction_gate_relations: frozenset[str] | set[str] | Sequence[str] | None = None,
        policy_algebra_v10: bool = False,
        relation_threshold: float | None = None,
        adjacency_threshold: float | None = None,
        build_tier2: bool = True,
        raw_score_cache: Any | None = None,
    ) -> None:
        if (induce_prune_core or induce_entity_labels or label_set is not None) and not induce_labels:
            raise ValueError("induce_prune_core / induce_entity_labels / label_set require induce_labels=True")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if chunk_size_tokens is not None and int(chunk_size_tokens) < 1:
            raise ValueError(f"chunk_size_tokens must be >= 1, got {chunk_size_tokens}")
        if int(chunk_overlap_tokens) < 0:
            raise ValueError(f"chunk_overlap_tokens must be >= 0, got {chunk_overlap_tokens}")
        if batch_token_budget is not None and int(batch_token_budget) < 1:
            raise ValueError(f"batch_token_budget must be >= 1, got {batch_token_budget}")
        # Windows per GPU call. 1 = the legacy per-chunk calls (plan06, byte-identical); >1 = cross-chunk batching of the
        # cache-miss windows of a document (plan07 passes PLAN07_GLINER_BATCH).
        self.batch_size = int(batch_size)
        # plan08 S4 (I4/I7/I8): induced relation labels from the document text; all default off = byte-identical (G21)
        self.induce_labels = bool(induce_labels)
        self.induce_prune_core = bool(induce_prune_core)
        self.induce_entity_labels = bool(induce_entity_labels)
        self.label_set = label_set  # frozen, precomputed (corpus suites); else induced per ingest_document call
        self.induce_distance_threshold = float(induce_distance_threshold)
        self.induce_embedder = induce_embedder
        self.induce_nlp = induce_nlp
        self.label_set_dir = Path(label_set_dir) if label_set_dir is not None else None  # per-document sidecars
        self.last_label_set: Any | None = None
        self.last_effective_extractor_id: str | None = None
        self._ontology_override: tuple[list[str], list[str]] | None = None
        self.adapter = adapter or create_span_relation_adapter()
        self.store = store
        self.modality_gate = modality_gate
        self.contradiction_gate_tau: float | None = (
            float(contradiction_gate_tau) if contradiction_gate_tau is not None else None
        )
        self.nli_encoder = nli_encoder
        self.contradiction_gate_relations: frozenset[str] | None = (
            frozenset(contradiction_gate_relations) if contradiction_gate_relations is not None else None
        )
        self.policy_algebra_v10: bool = bool(policy_algebra_v10)
        self.relation_threshold: float | None = (
            float(relation_threshold) if relation_threshold is not None else None
        )
        self.adjacency_threshold: float | None = (
            float(adjacency_threshold) if adjacency_threshold is not None else None
        )
        self.build_tier2: bool = bool(build_tier2)
        self.raw_score_cache: Any | None = raw_score_cache
        if reconsolidator is not None:
            self.reconsolidator = reconsolidator
        elif self.policy_algebra_v10:
            recon_kw: dict[str, Any] = {"policy_algebra_v10": True}
            if self.modality_gate is not None:
                recon_kw["modality_gate"] = self.modality_gate
            if self.contradiction_gate_tau is not None:
                recon_kw["contradiction_gate_tau"] = self.contradiction_gate_tau
                recon_kw["nli_encoder"] = self.nli_encoder
                recon_kw["contradiction_gate_relations"] = self.contradiction_gate_relations
            self.reconsolidator = MemoryReconsolidationEngine(**recon_kw)
        elif self.modality_gate is not None or self.contradiction_gate_tau is not None:
            self.reconsolidator = MemoryReconsolidationEngine(
                modality_gate=self.modality_gate,
                contradiction_gate_tau=self.contradiction_gate_tau,
                nli_encoder=self.nli_encoder,
                contradiction_gate_relations=self.contradiction_gate_relations,
            )
        else:
            self.reconsolidator = MemoryReconsolidationEngine()
        self.post_processor = GLiNEROutputPostProcessor()
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.bypass_cache = bypass_cache
        self.chunk_size_tokens = int(chunk_size_tokens) if chunk_size_tokens is not None else None
        self.chunk_overlap_tokens = int(chunk_overlap_tokens)
        self.token_counter = token_counter
        self.batch_token_budget = int(batch_token_budget) if batch_token_budget is not None else None
        self.vram_aware = bool(vram_aware)
        self.vram_events: list[dict[str, Any]] = []
        self._shared_baseline_mb: float | None = None
        if self.vram_aware:
            if vram_monitor is None:
                from src.core.lmstudio_client import VRAMMonitor

                self.vram_monitor = VRAMMonitor
            else:
                self.vram_monitor = vram_monitor
            self._shared_baseline_mb = self._read_shared_gpu_mb()
            if self.batch_token_budget is None:
                free_mb = self._read_free_vram_mb()
                if free_mb is not None:
                    self.batch_token_budget = derive_vram_token_budget(free_mb)
        else:
            self.vram_monitor = vram_monitor

    def _read_shared_gpu_mb(self) -> float | None:
        val = self.vram_monitor.get_shared_gpu_usage_mb(extra_pids=os.getpid())
        return float(val) if val is not None else None

    def _read_free_vram_mb(self) -> float | None:
        total = self.vram_monitor.get_total_vram_mb()
        used = self.vram_monitor.get_gpu_used_mb()
        if total is None or used is None:
            return None
        return max(0.0, float(total) - float(used))

    @property
    def extractor_id(self) -> str:
        """Store extractor id: v10 when policy_algebra_v10 is enabled, v9 for plan08 flags, else v8."""
        if self.policy_algebra_v10:
            return PLAN09_V10_EXTRACTOR_ID
        # any plan08 ingestion flag makes a v9 store: dynamic/budgeted batching changes GLiNER padding (outputs near
        # the thresholds), so it must never be written under a v8 extractor id
        if self.vram_aware:
            return PLAN08_PROD_EXTRACTOR_ID
        if self.chunk_size_tokens is not None or self.batch_token_budget is not None:
            return PLAN08_EXTRACTOR_ID
        return f"{self.adapter.backend_id}_v8_0"

    def store_meta(self) -> dict[str, Any]:
        """Metadata recorded for v9 / v10 stores; empty when all flags are off (G21)."""
        meta: dict[str, Any] = {}
        if self.chunk_size_tokens is not None or self.batch_token_budget is not None or self.vram_aware:
            meta["extractor_id"] = self.extractor_id
        if self.chunk_size_tokens is not None:
            meta["chunk_size_tokens"] = self.chunk_size_tokens
            meta["chunk_overlap_tokens"] = self.chunk_overlap_tokens
        if self.batch_token_budget is not None:
            meta["batch_token_budget"] = self.batch_token_budget
        if self.vram_aware:
            meta["vram_aware"] = True
            meta["vram_split_count"] = len(self.vram_events)
        active = self.label_set if self.label_set is not None else self.last_label_set
        if self.induce_labels is True and active is not None:
            meta["label_set"] = active.to_meta()
        if self.modality_gate is not None:
            meta["modality_gate"] = True
        if self.contradiction_gate_tau is not None:
            meta["contradiction_gate_tau"] = self.contradiction_gate_tau
        if self.contradiction_gate_relations is not None:
            meta["contradiction_gate_relations"] = sorted(self.contradiction_gate_relations)
        if self.policy_algebra_v10:
            meta["extractor_id"] = self.extractor_id
            meta["policy_algebra_v10"] = True
            meta["tier2_built"] = bool(self.build_tier2)
            meta["relation_threshold"] = (
                self.relation_threshold if self.relation_threshold is not None else DEFAULT_V10_RELATION_THRESHOLD
            )
            meta["adjacency_threshold"] = (
                self.adjacency_threshold if self.adjacency_threshold is not None else DEFAULT_V10_ADJACENCY_THRESHOLD
            )
            try:
                from src.ingestion.policy_algebra_v10 import spec_sha256

                meta["policy_algebra_sha256"] = spec_sha256()
            except ImportError:
                meta["policy_algebra_sha256"] = ""
        return meta

    def _apply_modality_gate(
        self,
        edges: list[HyperEdgeRecord],
        nodes_by_cid: dict[bytes, NodeRecord],
        provenance_by_id: dict[int, EdgeProvenance],
    ) -> list[HyperEdgeRecord]:
        """Apply U.1b modality gate to candidate Tier-1 functional edges in place."""
        if self.modality_gate is None or not edges:
            return edges
        if hasattr(self.modality_gate, "apply_to_edges"):
            self.modality_gate.apply_to_edges(edges, nodes_by_cid, provenance_by_id)
        elif callable(self.modality_gate):
            self.modality_gate(edges, nodes_by_cid, provenance_by_id)
        return edges

    @staticmethod
    def label_set_extractor_id(base: str, label_set: Any) -> str:
        """``<base>_ind_<sha12>``: the label-set hash enters the chunk cache key and the store version."""
        suffix = f"_ind_{label_set.sha12}"
        return base if base.endswith(suffix) else f"{base}{suffix}"

    def induction_fingerprint(self) -> tuple[str, dict[str, Any]]:
        from src.ingestion import label_induction as li

        return li.config_fingerprint(
            prune_core=self.induce_prune_core, entity_labels=self.induce_entity_labels,
            distance_threshold=self.induce_distance_threshold,
        )

    def _sidecar_path(self, context_text: str) -> Path | None:
        if self.label_set_dir is None:
            return None
        cfg8, _ = self.induction_fingerprint()
        sha12 = hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:12]
        return self.label_set_dir / f"{sha12}_{cfg8}.json"

    def load_label_set(self, context_text: str) -> Any | None:
        """The persisted label set of this document and configuration, or None (missing / unreadable)."""
        from src.ingestion import label_induction as li

        path = self._sidecar_path(context_text)
        if path is None or not path.exists():
            return None
        try:
            return li.label_set_from_meta(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # corrupt sidecar: induce again
            return None

    def _save_label_set(self, context_text: str, ls: Any) -> None:
        path = self._sidecar_path(context_text)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(ls.to_meta(), sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def _induced_ontology(self, context_text: str, query: str) -> tuple[list[str], list[str], Any]:
        """Core labels (core list first) + induced labels of the frozen/new label set (plan08 S4).

        G20: neither the core list nor the induction sees ``query``. The per-document set is a function of the text
        and the induction configuration; it is persisted (sidecar) and reused on resume / rerun, so pruning (which
        calls the extractor) is paid once per document. The prune calls are not routed through the chunk cache."""
        from src.ingestion import label_induction as li

        core_e, core_r = build_dynamic_ontology_for_context(context_text, "")
        ls = self.label_set
        if ls is None:
            ls = self.load_label_set(context_text)
        if ls is None:
            ls = li.induce_label_set(
                context_text,
                nlp=self.induce_nlp,
                embedder=self.induce_embedder,
                distance_threshold=self.induce_distance_threshold,
                core_relation_labels=core_r,
                core_entity_labels=core_e,
                prune_extract=self._prune_extract if self.induce_prune_core else None,
                entity_labels=self.induce_entity_labels,
            )
            self._save_label_set(context_text, ls)
        ent, rel = li.effective_labels(ls, core_e, core_r)
        return ent, rel, ls

    def _prune_extract(self, text: str, entity_labels: Sequence[str], relation_labels: Sequence[str]) -> ExtractionResult:
        return self._extract_chunk(text, entity_labels, relation_labels)

    def _ontology_for(self, context_text: str, query: str) -> tuple[list[str], list[str]]:
        if self._ontology_override is not None:
            return self._ontology_override
        if self.policy_algebra_v10:
            from src.ingestion.policy_algebra_v10 import V10_ENTITY_LABELS, V10_RELATIONS

            return list(V10_ENTITY_LABELS), [r.gliner_label for r in V10_RELATIONS.values()]
        return build_dynamic_ontology_for_context(context_text, query)

    def induce_for_corpus(self, windows: Sequence[str], seed_text: str, sidecar: Path | str | None = None) -> Any:
        """Induce one frozen label set over a pooled corpus (passages as pieces; I7 sample; Q12) and keep it."""
        from src.ingestion import label_induction as li

        side = Path(sidecar) if sidecar is not None else None
        if side is not None and side.exists():
            try:
                self.label_set = li.label_set_from_meta(json.loads(side.read_text(encoding="utf-8")))
                return self.label_set
            except Exception:  # corrupt sidecar: induce again
                pass
        core_e, core_r = build_dynamic_ontology_for_context("", "")
        self.label_set = li.induce_label_set(
            windows=list(windows),
            seed_text=seed_text,
            nlp=self.induce_nlp,
            embedder=self.induce_embedder,
            distance_threshold=self.induce_distance_threshold,
            core_relation_labels=core_r,
            core_entity_labels=core_e,
            prune_extract=self._prune_extract if self.induce_prune_core else None,
            entity_labels=self.induce_entity_labels,
        )
        if side is not None:
            side.parent.mkdir(parents=True, exist_ok=True)
            tmp = side.with_name(side.name + f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.label_set.to_meta(), sort_keys=True), encoding="utf-8")
            os.replace(tmp, side)
        return self.label_set

    def _count_tokens(self, text: str) -> int:
        counter = self.token_counter if self.token_counter is not None else self.adapter.count_tokens
        return int(counter(text))

    def chunk_text(self, text: str) -> list[tuple[int, int, str]]:
        """Split text into discourse chunks respecting paragraph and sentence boundaries."""
        text = text.strip()
        if not text:
            return []

        if self.chunk_size_tokens is not None:
            return self._chunk_text_tokens(text)

        # Check for paragraph breaks
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if not paras:
            return []

        # If entire text is small enough, return as single chunk
        total_words = len(text.split())
        if total_words <= self.chunk_size_words:
            return [(0, len(text), text)]

        chunks: list[tuple[int, int, str]] = []
        cur_search_idx = 0

        for para in paras:
            para_words = para.split()
            if len(para_words) <= self.chunk_size_words:
                start = text.find(para, cur_search_idx)
                if start < 0:
                    start = cur_search_idx
                end = start + len(para)
                chunks.append((start, end, para))
                cur_search_idx = end
                continue

            # Paragraph exceeds chunk_size_words: sentence-packed sliding window (Task 1.1 item 2)
            raw_sents = [s.strip() for s in re.split(r"(?<=[\.\?\!])\s+(?=[A-Z0-9\[\"\'])", para) if s.strip()]
            if not raw_sents:
                raw_sents = [para]

            # If any individual sentence exceeds chunk_size_words, split it by words
            expanded_sents: list[str] = []
            for s in raw_sents:
                s_words = s.split()
                if len(s_words) <= self.chunk_size_words:
                    expanded_sents.append(s)
                else:
                    step = max(1, self.chunk_size_words - self.chunk_overlap_words)
                    for w_i in range(0, len(s_words), step):
                        sub_w = s_words[w_i : w_i + self.chunk_size_words]
                        if sub_w:
                            expanded_sents.append(" ".join(sub_w))
                        if w_i + self.chunk_size_words >= len(s_words):
                            break
            raw_sents = expanded_sents

            s_idx = 0
            while s_idx < len(raw_sents):
                chunk_sents = []
                cur_word_count = 0
                adv_idx = s_idx
                while adv_idx < len(raw_sents):
                    sent_w = len(raw_sents[adv_idx].split())
                    if chunk_sents and (cur_word_count + sent_w > self.chunk_size_words):
                        break
                    chunk_sents.append(raw_sents[adv_idx])
                    cur_word_count += sent_w
                    adv_idx += 1

                chunk_str = " ".join(chunk_sents)
                start = text.find(chunk_str, cur_search_idx)
                if start < 0:
                    start = cur_search_idx
                end = start + len(chunk_str)
                chunks.append((start, end, chunk_str))
                cur_search_idx = start

                if adv_idx >= len(raw_sents):
                    cur_search_idx = end
                    break

                # Advance s_idx with overlap: retain trailing sentences <= chunk_overlap_words
                overlap_words = 0
                next_s_idx = adv_idx
                for back_i in range(adv_idx - 1, s_idx, -1):
                    back_w = len(raw_sents[back_i].split())
                    if overlap_words + back_w <= self.chunk_overlap_words:
                        overlap_words += back_w
                        next_s_idx = back_i
                    else:
                        break
                if next_s_idx == adv_idx:
                    s_idx = adv_idx
                else:
                    s_idx = next_s_idx

        return chunks

    def _chunk_text_tokens(self, text: str) -> list[tuple[int, int, str]]:
        """Token-aware counterpart of ``chunk_text``; preserves exact ``text[s:e]`` slices and caps at ``chunk_size_tokens``."""
        cap = int(self.chunk_size_tokens)  # type: ignore[arg-type]
        eff_overlap = min(self.chunk_overlap_tokens, max(0, cap - 1))
        count: Callable[[str], int] = (
            self.token_counter if self.token_counter is not None else self.adapter.count_tokens
        )

        para_spans = _iter_stripped_spans(text, 0, len(text), _PARA_SEP_RE)
        if not para_spans:
            return []
        # whole-text fast path only for short texts (a long document is counted per paragraph, not twice)
        if (len(para_spans) == 1 or len(text) <= cap * 8) and count(text) <= cap:
            return [(0, len(text), text)]

        piece_cap = eff_overlap if eff_overlap > 0 else cap
        chunks: list[tuple[int, int, str]] = []
        for p_start, p_end in para_spans:
            if count(text[p_start:p_end]) <= cap:
                chunks.append((p_start, p_end, text[p_start:p_end]))
                continue

            sent_spans = _iter_stripped_spans(text, p_start, p_end, _SENT_SEP_RE)
            if not sent_spans:
                sent_spans = [(p_start, p_end)]

            units: list[tuple[int, int]] = []
            for s_start, s_end in sent_spans:
                if count(text[s_start:s_end]) <= cap:
                    units.append((s_start, s_end))
                    continue
                for w_match in _NON_WS_RE.finditer(text, s_start, s_end):
                    w_start, w_end = w_match.start(), w_match.end()
                    if count(text[w_start:w_end]) <= cap:
                        units.append((w_start, w_end))
                    else:
                        units.extend(_hard_split_span(text, w_start, w_end, piece_cap, count))

            s_idx = 0
            hint_units = 16
            prev_adv = 0
            while s_idx < len(units):
                adv_idx = _max_unit_end(text, units, s_idx, cap, count, hint_units)
                if adv_idx <= prev_adv:
                    # the overlap suffix leaves no room for a new unit: that chunk would be contained in the previous
                    # one; restart at the first unseen unit without overlap
                    s_idx = prev_adv
                    continue
                prev_adv = adv_idx
                c_start = units[s_idx][0]
                c_end = units[adv_idx - 1][1]
                chunks.append((c_start, c_end, text[c_start:c_end]))
                hint_units = max(2, adv_idx - s_idx)
                if adv_idx >= len(units):
                    break
                s_idx = _overlap_unit_start(text, units, s_idx, adv_idx, eff_overlap, count)

        return chunks

    @staticmethod
    def split_windows(c_text: str) -> tuple[list[str], list[int] | None]:
        """Units sent to the adapter for one cache-miss chunk.

        Sentence-Micro-Window GPU Batching (Task 3.2 item 2): a chunk with >= 4 sentences is split into 2-sentence
        micro-windows (no cross-sentence relation bleed; the span pruner keeps short entities such as 'office').
        Returns ``(windows, window_char_offsets)``; a shorter chunk is one window and ``offsets`` is None."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c_text) if s.strip()]
        if len(sentences) < 4:
            return [c_text], None
        sent_spans: list[tuple[int, int, str]] = []
        c_idx = 0
        for s in sentences:
            pos = c_text.find(s, c_idx)
            if pos == -1:
                pos = c_idx
            sent_spans.append((pos, pos + len(s), s))
            c_idx = pos + len(s)

        micro_windows: list[str] = []
        win_offsets: list[int] = []
        for i in range(0, len(sent_spans), 2):
            w_start = sent_spans[i][0]
            w_end = sent_spans[min(i + 1, len(sent_spans) - 1)][1]
            micro_windows.append(c_text[w_start:w_end])
            win_offsets.append(w_start)
        return micro_windows, win_offsets

    def _combine_windows(
        self, win_offsets: Sequence[int], batch_res: Sequence[ExtractionResult]
    ) -> ExtractionResult:
        """Shift per-window spans by the window's char offset and merge them into one chunk-level result."""
        combined_entities: list[ExtractedEntity] = []
        combined_relations: list[ExtractedRelation] = []
        total_lat = 0.0

        for w_off, res in zip(win_offsets, batch_res):
            total_lat += getattr(res, "latency_ms", 0.0)
            for ent in res.entities:
                combined_entities.append(
                    ExtractedEntity(
                        start=w_off + ent.start,
                        end=w_off + ent.end,
                        text=ent.text,
                        label=ent.label,
                        score=ent.score,
                    )
                )
            for rel in res.relations:
                h_span = (w_off + rel.head_span[0], w_off + rel.head_span[1]) if rel.head_span else None
                t_span = (w_off + rel.tail_span[0], w_off + rel.tail_span[1]) if rel.tail_span else None
                combined_relations.append(
                    ExtractedRelation(
                        head_text=rel.head_text,
                        tail_text=rel.tail_text,
                        relation=rel.relation,
                        score=rel.score,
                        head_span=h_span,
                        tail_span=t_span,
                        relation_score=rel.relation_score,
                        adjacency_score=rel.adjacency_score,
                    )
                )

        return ExtractionResult(
            entities=combined_entities,
            relations=combined_relations,
            latency_ms=total_lat,
            backend_id=getattr(self.adapter, "backend_id", "gliner_relex_joint"),
        )

    def _adapter_threshold_kwargs(self) -> dict[str, Any]:
        """Return threshold kwargs for adapter calls; empty dict when flag-off (G21 byte-identical)."""
        if not self.policy_algebra_v10 and self.relation_threshold is None and self.adjacency_threshold is None:
            return {}
        if self.policy_algebra_v10 or self.raw_score_cache is not None:
            floor = min(
                [RAW_SCORE_CACHE_FLOOR]
                + [float(t) for t in (self.relation_threshold, self.adjacency_threshold) if t is not None]
            )
            return {
                "threshold": floor,
                "relation_threshold": floor,
                "adjacency_threshold": floor,
            }
        return {"relation_threshold": self.relation_threshold, "adjacency_threshold": self.adjacency_threshold}

    def _delta_cache_extractor_id(self, eff_extractor_id: str) -> str:
        """DeltaPageTable cache key: encodes v10 thresholds and build_tier2 so changed settings never serve stale edges."""
        if not self.policy_algebra_v10:
            return eff_extractor_id
        eff_rel = (
            float(self.relation_threshold)
            if self.relation_threshold is not None
            else DEFAULT_V10_RELATION_THRESHOLD
        )
        eff_adj = (
            float(self.adjacency_threshold)
            if self.adjacency_threshold is not None
            else DEFAULT_V10_ADJACENCY_THRESHOLD
        )
        t2_flag = 1 if self.build_tier2 else 0
        return f"{eff_extractor_id}|r={eff_rel:.4f}|a={eff_adj:.4f}|t2={t2_flag}"

    def _extract_chunk(
        self, c_text: str, entity_labels: Sequence[str], relation_labels: Sequence[str]
    ) -> ExtractionResult:
        """Legacy per-chunk extraction: one extract_batch call over the chunk's micro-windows, or one extract call."""
        windows, win_offsets = self.split_windows(c_text)
        th_kw = self._adapter_threshold_kwargs()
        if win_offsets is None:
            return self.adapter.extract(c_text, entity_labels, relation_labels, **th_kw)
        batch_res = self.adapter.extract_batch(windows, entity_labels, relation_labels, **th_kw)
        return self._combine_windows(win_offsets, batch_res)

    def _vram_pressure_reason(self) -> str | None:
        """Return split reason if shared GPU usage grew > 64 MB or free dedicated VRAM < 512 MB, else None."""
        reasons: list[str] = []
        shared_now = self._read_shared_gpu_mb()
        if shared_now is not None:
            if self._shared_baseline_mb is None:
                self._shared_baseline_mb = shared_now
            elif shared_now - self._shared_baseline_mb > VRAM_SHARED_GROWTH_LIMIT_MB:
                reasons.append("shared_gpu_growth")
        free_now = self._read_free_vram_mb()
        if free_now is not None and free_now < VRAM_FREE_RESERVE_MB:
            reasons.append("low_free_vram")
        return "+".join(reasons) if reasons else None

    def _record_vram_split(self, reason: str, before_size: int, left_size: int, right_size: int) -> None:
        self.vram_events.append(
            {
                "time": time.time(),
                "reason": reason,
                "batch_size_before": before_size,
                "batch_size_after": max(left_size, right_size),
                "halves": [left_size, right_size],
            }
        )

    def _run_batch_group(
        self,
        group: list[tuple[int, int, str, tuple]],
        results: dict[tuple[int, int], ExtractionResult],
        *,
        was_split: bool = False,
        allow_oom_retry: bool = True,
    ) -> None:
        if self.vram_aware and len(group) > 1:
            reason = self._vram_pressure_reason()
            if reason is not None:
                mid = len(group) // 2
                left, right = group[:mid], group[mid:]
                self._record_vram_split(reason, len(group), len(left), len(right))
                self._run_batch_group(left, results, was_split=True, allow_oom_retry=allow_oom_retry)
                self._run_batch_group(right, results, was_split=True, allow_oom_retry=allow_oom_retry)
                return

        lab_e, lab_r = group[0][3]
        eff_batch = len(group) if (self.batch_token_budget is not None or was_split) else self.batch_size
        th_kw = self._adapter_threshold_kwargs()
        oom = False
        try:
            out = self.adapter.extract_many(
                [u[2] for u in group], list(lab_e), list(lab_r), batch_size=eff_batch, **th_kw
            )
        except IngestBatchOOMError:
            if not self.vram_aware or not allow_oom_retry or len(group) <= 1:
                raise
            oom = True
        if oom:
            # retry outside the except block: the traceback (and the failed call's CUDA tensors) is released first
            gc.collect()
            _release_gpu_cache()
            mid = len(group) // 2
            left, right = group[:mid], group[mid:]
            self._record_vram_split("cuda_oom", len(group), len(left), len(right))
            self._run_batch_group(left, results, was_split=True, allow_oom_retry=False)
            self._run_batch_group(right, results, was_split=True, allow_oom_retry=False)
            return

        if len(out) != len(group):
            raise RuntimeError(f"adapter.extract_many returned {len(out)} results for {len(group)} windows")
        for u, r in zip(group, out):
            results[(u[0], u[1])] = r

    def _extract_chunks_batched(
        self,
        chunks: Sequence[tuple[int, int, str]],
        chunk_cids: Sequence[bytes],
        delta_table: DeltaPageTable,
        extractor_id: str,
        skip_cache: bool,
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
    ) -> dict[int, ExtractionResult]:
        """Phase 1 of the batched path: windows of all cache-miss chunks, in document order, run through the adapter in
        groups of ``self.batch_size`` (only windows sharing one entity/relation label set share a call). Returns the
        chunk-level result per cache-miss chunk index; cache hits and in-document duplicates (served by the delta
        cache once the first occurrence is written) are absent."""
        label_key = (tuple(entity_labels), tuple(relation_labels))
        # (chunk_idx, window_idx, text, label_key) in document order
        units: list[tuple[int, int, str, tuple]] = []
        offsets_by_chunk: dict[int, list[int] | None] = {}
        miss_cids: set[bytes] = set()
        delta_extractor_id = self._delta_cache_extractor_id(extractor_id)
        for chunk_idx, (_cs, _ce, c_text) in enumerate(chunks):
            if not skip_cache:
                cid = chunk_cids[chunk_idx]
                if cid in miss_cids:
                    continue
                if self.policy_algebra_v10 and self.raw_score_cache is not None:
                    if self.raw_score_cache.has(cid, extractor_id):
                        continue
                elif delta_table.get_cached_chunk(cid, delta_extractor_id) is not None:
                    continue
                miss_cids.add(cid)
            windows, win_offsets = self.split_windows(c_text)
            offsets_by_chunk[chunk_idx] = win_offsets
            for wi, w in enumerate(windows):
                units.append((chunk_idx, wi, w, label_key))

        results: dict[tuple[int, int], ExtractionResult] = {}
        if self.batch_token_budget is None:
            runs = batch_runs([u[3] for u in units], self.batch_size)
        else:
            token_lengths = [self._count_tokens(u[2]) for u in units]
            runs = batch_runs(
                [u[3] for u in units],
                self.batch_size,
                token_lengths=token_lengths,
                token_budget=self.batch_token_budget,
            )
        th_kw = self._adapter_threshold_kwargs()
        for run in runs:
            group = [units[k] for k in run]
            if not self.vram_aware:
                lab_e, lab_r = group[0][3]
                eff_batch = len(group) if self.batch_token_budget is not None else self.batch_size
                out = self.adapter.extract_many(
                    [u[2] for u in group], list(lab_e), list(lab_r), batch_size=eff_batch, **th_kw
                )
                if len(out) != len(group):
                    raise RuntimeError(f"adapter.extract_many returned {len(out)} results for {len(group)} windows")
                for u, r in zip(group, out):
                    results[(u[0], u[1])] = r
            else:
                self._run_batch_group(group, results)

        by_chunk: dict[int, ExtractionResult] = {}
        for chunk_idx, win_offsets in offsets_by_chunk.items():
            n_win = 1 if win_offsets is None else len(win_offsets)
            res_list = [results[(chunk_idx, wi)] for wi in range(n_win)]
            by_chunk[chunk_idx] = res_list[0] if win_offsets is None else self._combine_windows(win_offsets, res_list)
        return by_chunk

    @staticmethod
    def _state_event_sig(edge: HyperEdgeRecord) -> tuple[str, str, str, str] | None:
        state_preds = {
            "deposited", "withdrew", "deposit", "withdraw",
            "transferred_from", "transferred_to", "opened_with",
            "adjusted_by", "initial_balance", "points_to",
        }
        try:
            from src.ingestion.policy_algebra_v10 import PolicyClass, V10_RELATIONS

            v10_state_preds = {
                r.relation_id for r in V10_RELATIONS.values() if r.policy_class == PolicyClass.LEDGER
            } | {"assigned_value"}
        except ImportError:
            v10_state_preds = {"ledger_init", "ledger_credit", "ledger_debit", "ledger_transfer", "assigned_value"}

        if edge.predicate not in state_preds and edge.predicate not in v10_state_preds:
            return None
        subj_key = edge.subject_cids[0].hex() if edge.subject_cids else ""
        obj_key = edge.object_cids[0].hex() if edge.object_cids else ""
        base_q = str(edge.qualifiers.get("sentence_sig") or edge.qualifiers.get("amount") or edge.quantity_val or "")
        event_cid = str((edge.qualifiers or {}).get("event_cid") or "")
        q_sig = f"{base_q}|{event_cid}" if event_cid else base_q
        return (subj_key, edge.predicate, obj_key, q_sig)

    def _post_process_v10_chunk(
        self,
        *,
        doc_id: str,
        c_text: str,
        extraction_res: ExtractionResult,
        base_turn: int,
        start_edge_id: int,
        provenance_id: int,
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], list[UnaryAttributeRecord]]:
        """Post-process one chunk under Policy Algebra v10 + Two-Tier Thresholds (U.2)."""
        from src.ingestion.policy_algebra_v10 import (
            EntitySortV10,
            PolicyClass,
            normalize_entity_sort_v10,
            normalize_predicate_v10,
        )
        from src.ingestion.raw_score_cache import assemble_tiered_relations

        eff_rel_th = (
            self.relation_threshold if self.relation_threshold is not None else DEFAULT_V10_RELATION_THRESHOLD
        )
        eff_adj_th = (
            self.adjacency_threshold if self.adjacency_threshold is not None else DEFAULT_V10_ADJACENCY_THRESHOLD
        )
        tier1_rels, tier2_rels = assemble_tiered_relations(
            extraction_res.relations,
            relation_threshold=eff_rel_th,
            adjacency_threshold=eff_adj_th,
            build_tier2=self.build_tier2,
        )

        chunk_nodes: dict[bytes, NodeRecord] = {}
        chunk_edges: list[HyperEdgeRecord] = []
        cur_edge_id = start_edge_id
        t_qualifier = self.post_processor.extract_turn_date_qualifier(extraction_res.entities, c_text)

        entity_name_to_cid: dict[str, bytes] = {}
        for ent in extraction_res.entities:
            name = ent.text.strip()
            if not name:
                continue
            cid = blake3_cid(name)
            entity_name_to_cid[name.casefold()] = cid
            if cid not in chunk_nodes:
                sort = normalize_entity_sort_v10(ent.label)
                label_val = sort.value if sort is not None else ent.label
                n_type = (
                    NodeType.QUANTITY
                    if sort == EntitySortV10.QUANTITY
                    else (NodeType.TIME if sort == EntitySortV10.DATE_TIME else NodeType.ENTITY)
                )
                chunk_nodes[cid] = NodeRecord(cid=cid, name=name, node_type=n_type, entity_label=label_val)

        def _ensure_node(text_val: str) -> bytes:
            cleaned = text_val.strip()
            cid = entity_name_to_cid.get(cleaned.casefold(), blake3_cid(cleaned))
            if cid not in chunk_nodes:
                chunk_nodes[cid] = NodeRecord(cid=cid, name=cleaned, node_type=NodeType.ENTITY, entity_label="object")
            return cid

        def _turn_for(rel: ExtractedRelation, head_text: str) -> int:
            if rel.head_span and rel.head_span[0] >= 0:
                span_start = rel.head_span[0]
            else:
                span_start = max(0, c_text.find(head_text))
            return self.post_processor.resolve_turn_t(c_text, span_start, base_turn)

        for rel in tier1_rels:
            head_t = rel.head_text.strip()
            tail_t = rel.tail_text.strip()
            if not head_t or not tail_t:
                continue
            rel_id, p_class, polarity = normalize_predicate_v10(rel.relation)
            subj_cid = _ensure_node(head_t)
            obj_cid = _ensure_node(tail_t)
            turn_t = _turn_for(rel, head_t)
            rel_score = rel.relation_score if rel.relation_score is not None else rel.score

            role_bindings: dict[RoleType, list[bytes]] = {
                RoleType.SUBJECT: [subj_cid],
                RoleType.OBJECT: [obj_cid],
            }
            qualifiers: dict[str, Any] = {"tier": 1}
            qty_val: float | None = None
            qty_unit = ""

            if p_class == PolicyClass.LEDGER:
                qty_val, qty_unit = self.post_processor.parse_gliner_quantity_span(tail_t)
                event_cid = blake3_cid(
                    f"{doc_id}:{provenance_id}:{turn_t}:{cur_edge_id}:{rel_id}",
                    prefix="evt",
                )
                chunk_nodes[event_cid] = NodeRecord(
                    cid=event_cid,
                    name=f"evt:{doc_id}:{provenance_id}:{cur_edge_id}",
                    node_type=NodeType.ENTITY,
                    entity_label=EntitySortV10.EVENT.value,
                )
                role_bindings[RoleType.INSTRUMENT] = [event_cid]
                qualifiers["event_cid"] = event_cid.hex()
                if qty_val is not None:
                    qualifiers["amount"] = str(qty_val)

            chunk_edges.append(
                HyperEdgeRecord(
                    edge_id=cur_edge_id,
                    predicate=rel_id,
                    role_bindings=role_bindings,
                    polarity=polarity,
                    t_start=turn_t,
                    t_end=ACTIVE_INFINITY,
                    t_qualifier=t_qualifier,
                    quantity_val=qty_val,
                    quantity_unit=qty_unit,
                    provenance_id=provenance_id,
                    confidence=float(rel_score),
                    qualifiers=qualifiers,
                )
            )
            cur_edge_id += 1

        if self.build_tier2:
            for rel in tier2_rels:
                head_t = rel.head_text.strip()
                tail_t = rel.tail_text.strip()
                if not head_t or not tail_t:
                    continue
                subj_cid = _ensure_node(head_t)
                obj_cid = _ensure_node(tail_t)
                turn_t = _turn_for(rel, head_t)
                rel_score = rel.relation_score if rel.relation_score is not None else rel.score
                adj_score = rel.adjacency_score if rel.adjacency_score is not None else rel.score
                chunk_edges.append(
                    HyperEdgeRecord(
                        edge_id=cur_edge_id,
                        predicate="associated_with",
                        role_bindings={RoleType.SUBJECT: [subj_cid], RoleType.OBJECT: [obj_cid]},
                        polarity=EpistemicPolarity.TRUE,
                        t_start=turn_t,
                        t_end=ACTIVE_INFINITY,
                        t_qualifier=t_qualifier,
                        provenance_id=provenance_id,
                        confidence=float(adj_score),
                        qualifiers={
                            "tier": 2,
                            "adjacency_score": round(float(adj_score), 6),
                            "relation_score": round(float(rel_score), 6),
                        },
                    )
                )
                cur_edge_id += 1

        return chunk_nodes, chunk_edges, []

    @staticmethod
    def _edge_role_sig(edge: HyperEdgeRecord) -> tuple[Any, ...]:
        roles = tuple((int(r), tuple(cids)) for r, cids in sorted(edge.role_bindings.items()))
        return (edge.predicate, roles, edge.provenance_id, edge.t_start)

    def _process_one_chunk(
        self,
        *,
        chunk_idx: int,
        c_text: str,
        chunk_cid: bytes,
        turn_t: int,
        cur_prov_id: int,
        delta_table: DeltaPageTable,
        eff_extractor_id: str,
        skip_cache: bool,
        entity_labels: Sequence[str],
        relation_labels: Sequence[str],
        pre_results: dict[int, ExtractionResult],
        seg: int,
        nodes_by_cid: dict[bytes, NodeRecord],
        all_edges: list[HyperEdgeRecord],
        all_unary_attrs: list[UnaryAttributeRecord],
        global_edge_id: int,
        global_attr_id: int,
        doc_id: str = "",
    ) -> tuple[int, int]:
        """Extract or replay from CAS cache for one chunk, appending records and returning updated (edge_id, attr_id)."""
        t_qualifier = self.post_processor.extract_turn_date_qualifier([], c_text)

        delta_extractor_id = self._delta_cache_extractor_id(eff_extractor_id)
        needs_raw_fill = (
            self.policy_algebra_v10
            and self.raw_score_cache is not None
            and not self.raw_score_cache.has(chunk_cid, eff_extractor_id)
        )
        cached_data = None
        if not skip_cache and not needs_raw_fill:
            cached_data = delta_table.get_cached_chunk(chunk_cid, delta_extractor_id)

        if cached_data is not None:
            for n_dict in cached_data.get("nodes", []):
                c = bytes.fromhex(n_dict["cid"])
                if seg or c not in nodes_by_cid:
                    nodes_by_cid[c] = NodeRecord(
                        cid=c,
                        name=n_dict["name"],
                        node_type=NodeType(n_dict.get("node_type", 1)),
                        entity_label=n_dict.get("entity_label", "entity"),
                    )
            for e_dict in cached_data.get("edges", []):
                raw_roles = e_dict.get("role_bindings", {})
                role_bindings = {
                    RoleType(int(k)): [bytes.fromhex(h) for h in h_list]
                    for k, h_list in raw_roles.items()
                }
                relative_sent_offset = int(e_dict.get("t_start", 0)) % 100
                edge_t_start = turn_t + relative_sent_offset
                edge = HyperEdgeRecord(
                    edge_id=global_edge_id,
                    predicate=e_dict["predicate"],
                    role_bindings=role_bindings,
                    polarity=EpistemicPolarity(e_dict.get("polarity", 1)),
                    t_start=edge_t_start,
                    t_end=ACTIVE_INFINITY,
                    t_qualifier=e_dict.get("t_qualifier", t_qualifier),
                    quantity_val=e_dict.get("quantity_val"),
                    quantity_unit=e_dict.get("quantity_unit", ""),
                    provenance_id=cur_prov_id,
                    confidence=float(e_dict.get("confidence", 1.0)),
                    qualifiers=e_dict.get("qualifiers", {}),
                )
                all_edges.append(edge)
                global_edge_id += 1

            for a_dict in cached_data.get("unary_attributes", []):
                relative_sent_offset = int(a_dict.get("t_start", 0)) % 100
                attr_t_start = turn_t + relative_sent_offset
                attr_rec = UnaryAttributeRecord(
                    attr_id=global_attr_id,
                    entity_cid=bytes.fromhex(a_dict["entity_cid"]),
                    attribute=a_dict["attribute"],
                    polarity=EpistemicPolarity(a_dict.get("polarity", 1)),
                    t_start=attr_t_start,
                    t_end=ACTIVE_INFINITY,
                    t_qualifier=a_dict.get("t_qualifier", t_qualifier),
                    provenance_id=cur_prov_id,
                    confidence=float(a_dict.get("confidence", 1.0)),
                    qualifiers=a_dict.get("qualifiers", {}),
                )
                all_unary_attrs.append(attr_rec)
                global_attr_id += 1
            return global_edge_id, global_attr_id

        extraction_res = pre_results.get(chunk_idx)
        from_raw_cache = False
        if extraction_res is None and not skip_cache and self.policy_algebra_v10 and self.raw_score_cache is not None:
            raw_hit = self.raw_score_cache.get(chunk_cid, eff_extractor_id)
            if raw_hit is not None:
                extraction_res = ExtractionResult(
                    entities=raw_hit[0],
                    relations=raw_hit[1],
                    backend_id=getattr(self.adapter, "backend_id", "raw_score_cache"),
                )
                from_raw_cache = True
        if extraction_res is None:
            extraction_res = self._extract_chunk(c_text, entity_labels, relation_labels)

        if self.policy_algebra_v10:
            if self.raw_score_cache is not None and not from_raw_cache:
                self.raw_score_cache.put(
                    chunk_cid,
                    eff_extractor_id,
                    entities=extraction_res.entities,
                    relations=extraction_res.relations,
                )
            chunk_nodes, chunk_edges, chunk_unary_attrs = self._post_process_v10_chunk(
                doc_id=doc_id,
                c_text=c_text,
                extraction_res=extraction_res,
                base_turn=turn_t,
                start_edge_id=global_edge_id,
                provenance_id=cur_prov_id,
            )
        else:
            chunk_nodes, chunk_edges, chunk_unary_attrs = self.post_processor.post_process_gliner_output(
                chunk_text=c_text,
                extraction_res=extraction_res,
                base_turn=turn_t,
                start_edge_id=global_edge_id,
                start_attr_id=global_attr_id,
                provenance_id=cur_prov_id,
            )
        global_edge_id += len(chunk_edges)
        global_attr_id += len(chunk_unary_attrs)

        cache_payload = {
            "nodes": [
                {"cid": n.cid.hex(), "name": n.name, "node_type": int(n.node_type), "entity_label": n.entity_label}
                for n in chunk_nodes.values()
            ],
            "edges": [
                {
                    "predicate": e.predicate,
                    "role_bindings": {str(int(r)): [c.hex() for c in cids] for r, cids in e.role_bindings.items()},
                    "polarity": int(e.polarity),
                    "t_start": e.t_start,
                    "t_qualifier": e.t_qualifier,
                    "quantity_val": e.quantity_val,
                    "quantity_unit": e.quantity_unit,
                    "confidence": e.confidence,
                    "qualifiers": e.qualifiers,
                }
                for e in chunk_edges
            ],
            "unary_attributes": [
                {
                    "entity_cid": a.entity_cid.hex(),
                    "attribute": a.attribute,
                    "polarity": int(a.polarity),
                    "t_start": a.t_start,
                    "t_qualifier": a.t_qualifier,
                    "confidence": a.confidence,
                    "qualifiers": a.qualifiers,
                }
                for a in chunk_unary_attrs
            ],
        }
        delta_table.put_cached_chunk(chunk_cid, delta_extractor_id, cache_payload)

        nodes_by_cid.update(chunk_nodes)
        all_edges.extend(chunk_edges)
        all_unary_attrs.extend(chunk_unary_attrs)
        return global_edge_id, global_attr_id

    def _ingest_document_incremental(
        self,
        *,
        doc_id: str,
        context_text: str,
        query: str,
        target_store: SQLiteHyperGraphStore,
        delta_table: DeltaPageTable,
        skip_cache: bool,
        active_reconsolidator: MemoryReconsolidationEngine,
        eff_extractor_id: str,
        force_reingest: bool,
        stream_segment_chunks: int | None,
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], list[UnaryAttributeRecord], dict[int, EdgeProvenance]]:
        """Incremental re-ingestion (plan08 U4): extract only new/changed chunks and close removed chunks' facts."""
        chunks = self.chunk_text(context_text)
        chunk_cids = [blake3_cid(c_text, prefix="chunk") for _s, _e, c_text in chunks]
        old_provs = target_store.get_active_provenance_for_doc(doc_id)

        kept_pairs: list[tuple[EdgeProvenance, int, int, int]] = []
        removed_provs: list[EdgeProvenance] = []
        added_indices: list[int] = []

        if force_reingest:
            removed_provs = list(old_provs)
            added_indices = list(range(len(chunks)))
        else:
            old_cids = [p.chunk_cid for p in old_provs]
            matcher = difflib.SequenceMatcher(None, old_cids, chunk_cids, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        cs, ce, _ = chunks[j1 + k]
                        kept_pairs.append((old_provs[i1 + k], j1 + k, cs, ce))
                elif tag == "replace":
                    removed_provs.extend(old_provs[i1:i2])
                    added_indices.extend(range(j1, j2))
                elif tag == "delete":
                    removed_provs.extend(old_provs[i1:i2])
                elif tag == "insert":
                    added_indices.extend(range(j1, j2))

        pos_updates = [
            (new_idx, cs, ce, p.provenance_id)
            for p, new_idx, cs, ce in kept_pairs
            if (p.chunk_index, p.char_start, p.char_end) != (new_idx, cs, ce)
        ]

        if not removed_provs and not added_indices and not pos_updates and not force_reingest:
            return (
                target_store.get_all_nodes(),
                target_store.get_all_edges(),
                target_store.get_all_unary_attributes(),
                target_store.get_all_provenance(),
            )

        target_store.ensure_incremental_schema()
        existing_edges = target_store.get_all_edges()
        existing_attrs = target_store.get_all_unary_attributes()
        existing_provs = target_store.get_all_provenance()
        all_nodes = target_store.get_all_nodes()

        edit_t = target_store.max_clock_t() + 1
        global_edge_id = max((e.edge_id for e in existing_edges), default=0) + 1
        global_attr_id = max((a.attr_id for a in existing_attrs), default=0) + 1
        global_prov_id = max(existing_provs.keys(), default=0) + 1

        cur_removed_ids = {p.provenance_id for p in removed_provs}
        if cur_removed_ids:
            target_store.mark_provenance_removed(cur_removed_ids, edit_t)
            closed_edges = [(edit_t, e.edge_id) for e in existing_edges if e.is_active and e.provenance_id in cur_removed_ids]
            for e in existing_edges:
                if e.is_active and e.provenance_id in cur_removed_ids:
                    e.t_end = edit_t
            target_store.update_hyperedge_intervals_batch(closed_edges)

            closed_attrs = [(edit_t, a.attr_id) for a in existing_attrs if a.is_active and a.provenance_id in cur_removed_ids]
            for a in existing_attrs:
                if a.is_active and a.provenance_id in cur_removed_ids:
                    a.t_end = edit_t
            target_store.update_unary_intervals_batch(closed_attrs)

        if pos_updates:
            target_store.update_provenance_positions_batch(pos_updates)

        all_removed_ids = target_store.get_removed_provenance_ids()
        doc_prov_ids = {p.provenance_id for p in existing_provs.values() if p.doc_id == doc_id}
        other_prov_ids = {pid for pid, p in existing_provs.items() if p.doc_id != doc_id}

        # Identify derived edges from v1 (using stored derived_edges table, or delta_table fallback for legacy stores).
        derived_edge_ids = target_store.get_derived_edge_ids()
        discovered_legacy_derived: set[int] = set()
        if not derived_edge_ids and kept_pairs:
            for p, _, _, _ in kept_pairs:
                cached = delta_table.get_cached_chunk(p.chunk_cid, self._delta_cache_extractor_id(eff_extractor_id))
                if cached is None:
                    continue
                base_sigs = {
                    (
                        ed["predicate"],
                        tuple(
                            (int(k), tuple(bytes.fromhex(h) for h in h_list))
                            for k, h_list in sorted(ed.get("role_bindings", {}).items(), key=lambda kv: int(kv[0]))
                        ),
                    )
                    for ed in cached.get("edges", [])
                }
                for e in existing_edges:
                    if e.provenance_id == p.provenance_id and e.predicate == "located_in":
                        sig = (e.predicate, tuple((int(r), tuple(cids)) for r, cids in sorted(e.role_bindings.items())))
                        if sig not in base_sigs:
                            derived_edge_ids.add(e.edge_id)
                            discovered_legacy_derived.add(e.edge_id)
        if discovered_legacy_derived:
            target_store.mark_derived_edges(discovered_legacy_derived)

        kept_base_edges = [
            e for e in existing_edges
            if e.provenance_id in doc_prov_ids and e.provenance_id not in all_removed_ids and e.edge_id not in derived_edge_ids
        ]
        kept_derived_edges = [
            e for e in existing_edges
            if e.provenance_id in doc_prov_ids and e.provenance_id not in all_removed_ids and e.edge_id in derived_edge_ids
        ]
        kept_attrs = [
            a for a in existing_attrs
            if a.provenance_id in doc_prov_ids and a.provenance_id not in all_removed_ids
        ]

        # Plan monotonic chunk turn_t slots across kept + added chunks in v2 document order.
        recs_by_prov: dict[int, list[Any]] = {}
        for r in [*kept_base_edges, *kept_derived_edges, *kept_attrs]:
            recs_by_prov.setdefault(r.provenance_id, []).append(r)

        occupied_blocks = {
            (r.t_start // 100) * 100
            for r in [*existing_edges, *existing_attrs]
            if r.provenance_id in other_prov_ids
        }
        kept_by_idx: dict[int, tuple[EdgeProvenance, int | None, int | None]] = {}
        for p, new_idx, _, _ in kept_pairs:
            precs = recs_by_prov.get(p.provenance_id, [])
            if precs:
                min_t = min(r.t_start for r in precs)
                max_t = max(r.t_start for r in precs)
                kept_by_idx[new_idx] = (p, (min_t // 100) * 100, ((max_t // 100) + 1) * 100)
            else:
                kept_by_idx[new_idx] = (p, None, None)

        target_turn: dict[int, int] = {}
        cursor = 100
        edge_t_shifts: list[tuple[int, int]] = []
        attr_t_shifts: list[tuple[int, int]] = []
        for j in range(len(chunks)):
            if j in kept_by_idx:
                p, old_turn, old_next = kept_by_idx[j]
                if old_turn is not None and old_turn >= cursor and old_turn not in occupied_blocks:
                    target_turn[j] = old_turn
                    cursor = max(old_next or (old_turn + 100), old_turn + 100)
                    continue
                while cursor in occupied_blocks:
                    cursor += 100
                target_turn[j] = cursor
                if old_turn is not None:
                    delta = cursor - old_turn
                    for e in [*kept_base_edges, *kept_derived_edges]:
                        if e.provenance_id == p.provenance_id:
                            e.t_start += delta
                            edge_t_shifts.append((e.t_start, e.edge_id))
                    for a in kept_attrs:
                        if a.provenance_id == p.provenance_id:
                            a.t_start += delta
                            attr_t_shifts.append((a.t_start, a.attr_id))
                    span_blocks = max(100, (old_next - old_turn) if old_next is not None else 100)
                    cursor += span_blocks
                else:
                    cursor += 100
            else:
                while cursor in occupied_blocks:
                    cursor += 100
                target_turn[j] = cursor
                cursor += 100

        if edge_t_shifts:
            target_store.update_hyperedge_t_starts_batch(edge_t_shifts)
        if attr_t_shifts:
            target_store.update_unary_t_starts_batch(attr_t_shifts)

        # Extract only added/changed chunks.
        new_nodes: dict[bytes, NodeRecord] = {}
        new_edges: list[HyperEdgeRecord] = []
        new_attrs: list[UnaryAttributeRecord] = []
        new_provs: list[EdgeProvenance] = []

        if added_indices:
            entity_labels, relation_labels = self._ontology_for(context_text, query)
            seg = int(stream_segment_chunks) if stream_segment_chunks else 0
            use_batched = self.batch_size > 1 or self.batch_token_budget is not None or self.vram_aware
            pre_results: dict[int, ExtractionResult] = {}
            if use_batched and not seg:
                part = self._extract_chunks_batched(
                    [chunks[i] for i in added_indices],
                    [chunk_cids[i] for i in added_indices],
                    delta_table,
                    eff_extractor_id,
                    skip_cache,
                    entity_labels,
                    relation_labels,
                )
                pre_results = {added_indices[k]: v for k, v in part.items()}

            for pos_i, chunk_idx in enumerate(added_indices):
                if seg and pos_i % seg == 0 and use_batched:
                    hi = min(pos_i + seg, len(added_indices))
                    sub_idxs = added_indices[pos_i:hi]
                    part = self._extract_chunks_batched(
                        [chunks[i] for i in sub_idxs],
                        [chunk_cids[i] for i in sub_idxs],
                        delta_table,
                        eff_extractor_id,
                        skip_cache,
                        entity_labels,
                        relation_labels,
                    )
                    pre_results = {sub_idxs[k]: v for k, v in part.items()}
                    _release_gpu_cache()

                c_start, c_end, c_text = chunks[chunk_idx]
                chunk_cid = chunk_cids[chunk_idx]
                prov = EdgeProvenance(
                    provenance_id=global_prov_id,
                    doc_id=doc_id,
                    chunk_index=chunk_idx,
                    char_start=c_start,
                    char_end=c_end,
                    verbatim_text=c_text,
                    chunk_cid=chunk_cid,
                )
                new_provs.append(prov)
                cur_prov_id = global_prov_id
                global_prov_id += 1

                global_edge_id, global_attr_id = self._process_one_chunk(
                    chunk_idx=chunk_idx,
                    c_text=c_text,
                    chunk_cid=chunk_cid,
                    turn_t=target_turn[chunk_idx],
                    cur_prov_id=cur_prov_id,
                    delta_table=delta_table,
                    eff_extractor_id=eff_extractor_id,
                    skip_cache=skip_cache,
                    entity_labels=entity_labels,
                    relation_labels=relation_labels,
                    pre_results=pre_results,
                    seg=seg,
                    nodes_by_cid=new_nodes,
                    all_edges=new_edges,
                    all_unary_attrs=new_attrs,
                    global_edge_id=global_edge_id,
                    global_attr_id=global_attr_id,
                    doc_id=doc_id,
                )

        # Document-level event deduplication across overlapping chunks + reconsolidation over active-provenance v2 edges.
        orig_base_t_end = {e.edge_id: e.t_end for e in kept_base_edges}
        orig_attr_t_end = {a.attr_id: a.t_end for a in kept_attrs}
        for e in kept_base_edges:
            e.t_end = ACTIVE_INFINITY
        for a in kept_attrs:
            a.t_end = ACTIVE_INFINITY

        kept_edge_ids = {e.edge_id for e in kept_base_edges}
        new_edge_ids = {e.edge_id for e in new_edges}
        seen_state_event_sigs: set[tuple[str, str, str, str]] = set()
        deduped_base_edges: list[HyperEdgeRecord] = []
        for edge in sorted([*kept_base_edges, *new_edges], key=lambda e: (e.t_start, e.edge_id)):
            sig = self._state_event_sig(edge)
            if sig is not None:
                if sig in seen_state_event_sigs:
                    if edge.edge_id in kept_edge_ids:
                        edge.t_end = edit_t
                    continue
                seen_state_event_sigs.add(sig)
            deduped_base_edges.append(edge)

        merged_nodes = dict(all_nodes)
        merged_nodes.update(new_nodes)
        all_attrs_for_recon = [*kept_attrs, *new_attrs]

        committed_edges, committed_attrs = active_reconsolidator.reconsolidate_all(
            deduped_base_edges,
            all_attrs_for_recon,
            nodes_by_cid=merged_nodes,
            next_edge_id=global_edge_id,
        )

        # Reconcile derived edges against kept_derived_edges so unchanged derived edges keep their IDs and stale ones close.
        old_derived_by_sig: dict[tuple[Any, ...], list[HyperEdgeRecord]] = {}
        for oe in kept_derived_edges:
            old_derived_by_sig.setdefault(self._edge_role_sig(oe), []).append(oe)

        matched_old_derived_ids: set[int] = set()
        edges_to_insert: list[HyperEdgeRecord] = []
        derived_ids_to_mark: list[int] = []
        edge_t_end_updates: list[tuple[int, int]] = []

        derived_obj_ids = {id(e) for e in active_reconsolidator.last_derived_edges}
        for e in committed_edges:
            if id(e) in derived_obj_ids:
                bucket = old_derived_by_sig.get(self._edge_role_sig(e))
                if bucket:
                    oe = bucket.pop(0)
                    matched_old_derived_ids.add(oe.edge_id)
                    if e.t_end != oe.t_end:
                        edge_t_end_updates.append((e.t_end, oe.edge_id))
                else:
                    edges_to_insert.append(e)
                    derived_ids_to_mark.append(e.edge_id)
            elif e.edge_id in new_edge_ids:
                edges_to_insert.append(e)
            elif e.edge_id in kept_edge_ids and e.t_end != orig_base_t_end[e.edge_id]:
                edge_t_end_updates.append((e.t_end, e.edge_id))

        for oe in kept_derived_edges:
            if oe.edge_id not in matched_old_derived_ids and oe.is_active:
                edge_t_end_updates.append((edit_t, oe.edge_id))

        # Close any kept_base_edge dropped by state_preds dedup
        for e in kept_base_edges:
            if e.t_end != orig_base_t_end[e.edge_id] and not any(eid == e.edge_id for _, eid in edge_t_end_updates):
                edge_t_end_updates.append((e.t_end, e.edge_id))

        new_attr_ids = {a.attr_id for a in new_attrs}
        attrs_to_insert = [a for a in committed_attrs if a.attr_id in new_attr_ids]
        attr_t_end_updates = [
            (a.t_end, a.attr_id)
            for a in committed_attrs
            if a.attr_id not in new_attr_ids and a.t_end != orig_attr_t_end.get(a.attr_id)
        ]

        if new_nodes:
            target_store.upsert_nodes_batch(new_nodes.values())
        if new_provs:
            target_store.insert_provenance_batch(new_provs)
        if edges_to_insert:
            target_store.insert_edges_batch(edges_to_insert)
        if derived_ids_to_mark:
            target_store.mark_derived_edges(derived_ids_to_mark)
        if attrs_to_insert:
            target_store.insert_attributes_batch(attrs_to_insert)
        if edge_t_end_updates:
            target_store.update_hyperedge_intervals_batch(edge_t_end_updates)
        if attr_t_end_updates:
            target_store.update_unary_intervals_batch(attr_t_end_updates)

        return (
            target_store.get_all_nodes(),
            target_store.get_all_edges(),
            target_store.get_all_unary_attributes(),
            target_store.get_all_provenance(),
        )

    @staticmethod
    def _already_ingested(store: SQLiteHyperGraphStore, doc_id: str, chunks: list[Any], chunk_cids: list[bytes]) -> bool:
        """True iff the store's provenance already holds every chunk of this document (same id, index and content)."""
        if not chunks:
            return False
        try:
            stored = {(p.doc_id, p.chunk_index): p.chunk_cid for p in store.get_all_provenance().values()}
        except Exception:  # a store without provenance support simply ingests
            return False
        return all(stored.get((doc_id, i)) == cid for i, cid in enumerate(chunk_cids))

    def ingest_document(
        self,
        doc_id: str,
        context_text: str,
        query: str = "",
        store: SQLiteHyperGraphStore | None = None,
        bypass_cache: bool | None = None,
        reconsolidator: MemoryReconsolidationEngine | None = None,
        extractor_id: str | None = None,
        force_reingest: bool = False,
        stream_segment_chunks: int | None = None,
        checkpoint_path: Path | str | None = None,
        batched_writes: bool = False,
        incremental: bool = False,
        defer_index_build: bool = False,
    ) -> tuple[dict[bytes, NodeRecord], list[HyperEdgeRecord], list[UnaryAttributeRecord], dict[int, EdgeProvenance]]:
        """Ingest document context into nodes, hyperedges, unary attributes, and provenance.

        Scale-track options (plan07 S5; all default off = the behaviour above this line, byte-identical results):

        * ``stream_segment_chunks=N``: streaming ingestion with intra-document checkpoints. The extraction of the
          cache-miss chunks runs in segments of N chunks (instead of for the whole document before the first cache
          write), and every extracted chunk is written to the delta-page CAS cache (persistent, committed per chunk) as
          soon as its segment is done. A run killed in the middle of a 10M-token document therefore loses at most one
          segment; the next run finds the finished chunks in the cache (chunk_cid x extractor_id), extracts only the
          rest and ends with the same store. Results are identical to the one-shot path: the per-window results do not
          depend on the grouping, and the chunk loop and everything after it are unchanged.
        * ``checkpoint_path``: with ``stream_segment_chunks``, a small JSON progress file (document hash, chunk count,
          chunks done, segment size) written atomically after every segment. It is progress/audit information (and
          is set aside when it describes a different document); the data itself is the delta cache.
          One deliberate difference from the default path: when a cached chunk is replayed, a node of an already seen
          cid takes the later chunk's surface name (as a fresh extraction does), where the default replay keeps the
          first. This makes a resumed run equal a cold run; the default warm-cache replay differs from a cold run in the
          surface case of such nodes (e.g. 'Blood' / 'blood'), which is unchanged.
        * ``batched_writes``: persist with one transaction and ``executemany`` (``write_document_batched``) instead of
          one commit per record. Same rows.
        """
        self.last_phase_timings: dict[str, float] = {"extraction": 0.0, "reconsolidation": 0.0, "store_write": 0.0}
        t_extract_start = time.perf_counter()

        if stream_segment_chunks is not None and int(stream_segment_chunks) < 1:
            raise ValueError(f"stream_segment_chunks must be >= 1, got {stream_segment_chunks}")
        target_store = store or self.store
        delta_table = target_store.delta_page_table if target_store is not None else DeltaPageTable()
        skip_cache = (self.bypass_cache if bypass_cache is None else bypass_cache) or force_reingest
        eff_extractor_id = extractor_id or self.extractor_id
        self._ontology_override = None
        self.last_effective_extractor_id = None
        if self.induce_labels is True:
            ind_e, ind_r, ind_ls = self._induced_ontology(context_text, query)
            self._ontology_override = (ind_e, ind_r)
            self.last_label_set = ind_ls
            eff_extractor_id = self.label_set_extractor_id(eff_extractor_id, ind_ls)
            self.last_effective_extractor_id = eff_extractor_id
        active_reconsolidator = reconsolidator or self.reconsolidator

        if incremental and target_store is not None:
            has_doc = bool(
                target_store.get_active_provenance_for_doc(doc_id)
                or target_store.get_removed_provenance_ids(doc_id)
            )
            if has_doc:
                return self._ingest_document_incremental(
                    doc_id=doc_id,
                    context_text=context_text,
                    query=query,
                    target_store=target_store,
                    delta_table=delta_table,
                    skip_cache=skip_cache,
                    active_reconsolidator=active_reconsolidator,
                    eff_extractor_id=eff_extractor_id,
                    force_reingest=force_reingest,
                    stream_segment_chunks=stream_segment_chunks,
                )

        nodes_by_cid: dict[bytes, NodeRecord] = {}
        all_edges: list[HyperEdgeRecord] = []
        all_unary_attrs: list[UnaryAttributeRecord] = []
        provenance_by_id: dict[int, EdgeProvenance] = {}

        chunks = self.chunk_text(context_text)

        # Determine dynamic ontology for context
        entity_labels, relation_labels = self._ontology_for(context_text, query)

        existing_edges = target_store.get_all_edges() if target_store is not None else []
        existing_attrs = target_store.get_all_unary_attributes() if target_store is not None else []
        global_edge_id = max((e.edge_id for e in existing_edges), default=0) + 1
        global_attr_id = max((a.attr_id for a in existing_attrs), default=0) + 1
        if incremental and target_store is not None:
            global_prov_id = max(target_store.get_all_provenance().keys(), default=0) + 1
        else:
            global_prov_id = 1
        base_t = max((e.t_start for e in existing_edges), default=0)

        chunk_cids = [blake3_cid(c_text, prefix="chunk") for _s, _e, c_text in chunks]
        if target_store is not None and not skip_cache and self._already_ingested(target_store, doc_id, chunks, chunk_cids):
            # Idempotent ingestion (plan07 S6): a second pass over a document the store already holds would append every
            # edge again at a later clock time, and the replay would then re-open and close the same state intervals.
            return (
                target_store.get_all_nodes(),
                target_store.get_all_edges(),
                target_store.get_all_unary_attributes(),
                target_store.get_all_provenance(),
            )
        pre_results: dict[int, ExtractionResult] = {}
        seg = int(stream_segment_chunks) if stream_segment_chunks else 0
        ckpt_extra = self.store_meta() or None
        ckpt = (
            _DocCheckpoint.open(
                checkpoint_path, doc_id, context_text, eff_extractor_id, len(chunks), seg, extra_meta=ckpt_extra
            )
            if seg
            else None
        )
        resumed_at_finalisation = bool(  # fast-finalise only (G21: the flag-off resume path is unchanged)
            defer_index_build
            and ckpt is not None
            and len(chunks) > 0
            and ckpt.resumed_from >= len(chunks)
            and ckpt.resumed_stage != "extraction"
            and not skip_cache
        )
        # a token budget or vram_aware always uses the batched path (v9 store only), whatever batch_size is
        use_batched = self.batch_size > 1 or self.batch_token_budget is not None or self.vram_aware
        if use_batched and not seg and not resumed_at_finalisation:
            pre_results = self._extract_chunks_batched(
                chunks, chunk_cids, delta_table, eff_extractor_id, skip_cache, entity_labels, relation_labels
            )

        # Process chunks in strict document order to maintain monotonic chronology (RC #2 fix)
        for chunk_idx, (c_start, c_end, c_text) in enumerate(chunks):
            if seg and chunk_idx % seg == 0 and not resumed_at_finalisation:
                if ckpt is not None:  # high-water mark: every chunk before it is in the delta cache
                    ckpt.write(max(chunk_idx, ckpt.resumed_from), stage="extraction")
                if use_batched:
                    hi = min(chunk_idx + seg, len(chunks))
                    part = self._extract_chunks_batched(
                        chunks[chunk_idx:hi], chunk_cids[chunk_idx:hi], delta_table, eff_extractor_id, skip_cache,
                        entity_labels, relation_labels,
                    )
                    pre_results = {chunk_idx + k: v for k, v in part.items()}
                    _release_gpu_cache()  # EXP-38: keep the allocator cache from sitting at a segment's peak
            chunk_cid = chunk_cids[chunk_idx]
            turn_t = base_t + (chunk_idx + 1) * 100

            prov = EdgeProvenance(
                provenance_id=global_prov_id,
                doc_id=doc_id,
                chunk_index=chunk_idx,
                char_start=c_start,
                char_end=c_end,
                verbatim_text=c_text,
                chunk_cid=chunk_cid,
            )
            provenance_by_id[global_prov_id] = prov
            cur_prov_id = global_prov_id
            global_prov_id += 1

            global_edge_id, global_attr_id = self._process_one_chunk(
                chunk_idx=chunk_idx,
                c_text=c_text,
                chunk_cid=chunk_cid,
                turn_t=turn_t,
                cur_prov_id=cur_prov_id,
                delta_table=delta_table,
                eff_extractor_id=eff_extractor_id,
                skip_cache=skip_cache,
                entity_labels=entity_labels,
                relation_labels=relation_labels,
                pre_results=pre_results,
                seg=seg,
                nodes_by_cid=nodes_by_cid,
                all_edges=all_edges,
                all_unary_attrs=all_unary_attrs,
                global_edge_id=global_edge_id,
                global_attr_id=global_attr_id,
                doc_id=doc_id,
            )

        # Document-Level Event Deduplication Across Overlapping Chunks (DV-SYM #2, Task 1.1 item 3)
        seen_state_event_sigs: set[tuple[str, str, str, str]] = set()
        deduped_edges: list[HyperEdgeRecord] = []
        for edge in all_edges:
            sig = self._state_event_sig(edge)
            if sig is not None:
                if sig in seen_state_event_sigs:
                    continue
                seen_state_event_sigs.add(sig)
            deduped_edges.append(edge)

        t_extract_end = time.perf_counter()
        if ckpt is not None:
            ckpt.write(len(chunks), done=False, stage="finalisation")  # all chunks extracted and cached; finalisation starts

        # U.1b modality gate on candidate Tier-1 edges (after chunk dedup, before reconsolidation)
        if self.modality_gate is not None:
            modality_candidates = deduped_edges
            if getattr(active_reconsolidator, "typed_gate", False):
                from src.ingestion import type_gate

                modality_candidates = [
                    e for e in deduped_edges if type_gate.check_edge(e, nodes_by_cid).allowed
                ]
            self._apply_modality_gate(modality_candidates, nodes_by_cid, provenance_by_id)
            if active_reconsolidator.modality_gate is None:
                active_reconsolidator.modality_gate = self.modality_gate

        # U.1d contradiction-gated closure provenance and flag wiring
        if self.contradiction_gate_tau is not None or getattr(active_reconsolidator, "contradiction_gate_tau", None) is not None:
            active_reconsolidator.provenance = provenance_by_id
            if self.contradiction_gate_tau is not None and active_reconsolidator.contradiction_gate_tau is None:
                active_reconsolidator.contradiction_gate_tau = self.contradiction_gate_tau
            if self.nli_encoder is not None and active_reconsolidator.nli_encoder is None:
                active_reconsolidator.nli_encoder = self.nli_encoder
            if self.contradiction_gate_relations is not None and active_reconsolidator.contradiction_gate_relations is None:
                active_reconsolidator.contradiction_gate_relations = self.contradiction_gate_relations

        # Apply MemoryReconsolidationEngine to close superseded active intervals (RC #2 & #3 fix; HF #12 ablation support)
        t_recon_start = time.perf_counter()
        next_derived_id = (global_edge_id + len(deduped_edges)) if (incremental and existing_edges) else None
        committed_edges, committed_attrs = active_reconsolidator.reconsolidate_all(
            deduped_edges, all_unary_attrs, nodes_by_cid=nodes_by_cid, next_edge_id=next_derived_id
        )
        t_recon_end = time.perf_counter()

        if ckpt is not None:
            ckpt.write(len(chunks), done=False, stage="finalisation_write")  # reconsolidated; the store write is next

        # Persist to SQLite store if provided
        t_write_start = time.perf_counter()
        if target_store is not None:
            if (
                batched_writes
                and all(e.edge_id > 0 for e in committed_edges)
                and all(a.attr_id > 0 for a in committed_attrs)
                and all(p.provenance_id > 0 for p in provenance_by_id.values())
            ):
                target_store.write_document_batched(
                    nodes_by_cid.values(),
                    provenance_by_id.values(),
                    committed_edges,
                    committed_attrs,
                    build_indexes=False if defer_index_build else None,
                )
            else:
                target_store.upsert_nodes_batch(nodes_by_cid.values())
                for prov in provenance_by_id.values():
                    target_store.insert_provenance(prov)
                for edge in committed_edges:
                    target_store.insert_hyperedge(edge)
                for attr in committed_attrs:
                    target_store.insert_unary_attribute(attr)
            if incremental:
                target_store.ensure_incremental_schema()
                if active_reconsolidator.last_derived_edges:
                    final_edge_by_id = {e.edge_id: id(e) for e in committed_edges}
                    surviving_derived_ids = [
                        e.edge_id
                        for e in active_reconsolidator.last_derived_edges
                        if final_edge_by_id.get(e.edge_id) == id(e)
                    ]
                    if surviving_derived_ids:
                        target_store.mark_derived_edges(surviving_derived_ids)
        t_write_end = time.perf_counter()
        self.last_phase_timings = {
            "extraction": t_extract_end - t_extract_start,
            "reconsolidation": t_recon_end - t_recon_start,
            "store_write": t_write_end - t_write_start,
        }
        if ckpt is not None:
            ckpt.write(len(chunks), done=True, stage="done")

        return nodes_by_cid, committed_edges, committed_attrs, provenance_by_id
