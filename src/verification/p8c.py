"""plan08 P8-C (lever ``P8C``, default off): deduction derivations for wh-questions.

A wh-question ("What is X <relation> ?" / "What <attribute> is X ?") is answered by binding the variable through chains
over the input, never over code-side vocabulary:

* deduction: instance -membership-> class; class -relation-> value (the class rule's subject and the instance's class
  are matched after generic singular/plural normalisation). ``Kind: deduction``.
* induction: the value shared by ALL other members of the instance's class that have a recorded value (any disagreement
  binds nothing), asked in the strict shape "<wh> <noun> <copula> <instance>" and only when the instance has no value of
  its own. ``Kind: induction`` (P8-K treats it as an ordinary value: entity gate, no consistency back-prompt).

Two sources: the store's edges (class-membership / attribute / relation edges), and, when the store holds no chain,
the provenance text: a cheap regex prefilter picks the few copula-shaped sentences that mention the question's words and
only those are parsed with the shared spaCy singleton (dependency labels and the copula lemma are the only structure
used). The relation phrase comes from the predicates / sentences of the input; only the structural membership /
attribute predicates below are known to the code. No chain binds -> ``""`` and a fallback reason in the trace.
"""

from __future__ import annotations

from functools import lru_cache
import re
import threading
import time
from typing import Any, Sequence

from src.core.types import HyperEdgeRecord, NodeRecord, RoleType, UnaryAttributeRecord
from src.verification import question_parse as _qp

P8C_HEADER = "[VERIFIED SYMBOLIC DERIVATION: WH-QUESTION DEDUCTION]"
P8C_PREFIX = "Verified Deduction Answer:"
P8C_KIND = "Kind:"

# structural predicates (graph vocabulary, not domain words): class membership and attribute / rule edges
_MEMBERSHIP = frozenset({"is_a", "is_an", "isa", "instance_of", "type_of", "kind_of", "member_of", "subclass_of"})
_ATTRIBUTE = frozenset({"has_attribute"})
_NON_RELATION = _MEMBERSHIP | _ATTRIBUTE | {"lacks_attribute", "implies_rule", "associated_with"}
_WH_RE = re.compile(r"\b(?:what|which|who|whom)\b", re.IGNORECASE)
_ATTR_SHAPE_RE = re.compile(r"^\W*(?:what|which)\s+[\w-]+\s+(?:is|are|was|were)\b", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_BE_RE = re.compile(r"\b(?:is|are|was|were)\b")
_COPULA_A_RE = re.compile(r"\b(?:is|are|was|were)\s+(?:a|an)\b")


def _pred(p: str) -> str:
    return re.sub(r"[\s\-]+", "_", p.strip().lower())


def _name(n: NodeRecord) -> str:
    return _ARTICLE_RE.sub("", n.name.strip().lower())


def _rule_singular(w: str) -> str:
    """Generic regular plural -> singular rule (no word list)."""
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


# --------------------------------------------------------------------------- spaCy (shared singleton, one lock)


def _get_nlp() -> Any:
    from src.ingestion.label_induction import _get_nlp as get

    return get()


def _nlp_doc(nlp: Any, text: str) -> Any:
    """The ONE helper every P8-C ``nlp(...)`` goes through: under QP's lock (the singleton is not thread safe)."""
    with _qp._NLP_LOCK:
        return nlp(text)


def _nlp_pipe(nlp: Any, texts: Sequence[str]) -> list[Any]:
    with _qp._NLP_LOCK:
        return list(nlp.pipe(list(texts), disable=["ner"]))


@lru_cache(maxsize=4096)
def _spacy_lemma(word: str) -> str:
    try:
        doc = _nlp_doc(_get_nlp(), word)
        return doc[0].lemma_.lower() if len(doc) == 1 else word
    except Exception:  # spaCy is optional: the rule alone then decides
        return word


def noun_keys(name: str) -> frozenset[str]:
    """Singular forms of a (class) noun phrase: the last word lemmatised by the generic rule and by spaCy if available."""
    words = _ARTICLE_RE.sub("", name.strip().lower()).split()
    if not words:
        return frozenset()
    head, last = " ".join(words[:-1]), words[-1]
    forms = {last, _rule_singular(last), _spacy_lemma(last)}
    return frozenset(f"{head} {f}".strip() for f in forms if f)


def _class_keys(name: str) -> frozenset[str]:
    """Keys of a class phrase plus its head noun (a compound class also matches its head)."""
    words = name.strip().lower().split()
    return noun_keys(name) | (noun_keys(words[-1]) if len(words) > 1 else frozenset())


def _subj(e: HyperEdgeRecord) -> bytes | None:
    s = e.get_role_cids(RoleType.SUBJECT) or e.get_role_cids(RoleType.ANTECEDENT)
    return s[0] if s else None


def _obj(e: HyperEdgeRecord) -> bytes | None:
    o = e.get_role_cids(RoleType.OBJECT) or e.get_role_cids(RoleType.ATTRIBUTE)
    return o[0] if o else None


def _relation_phrase(pred: str) -> str:
    """A regex of the predicate as it reads in a question; the leading verb / adjective may take an inflection."""
    words = [re.escape(w) for w in _pred(pred).split("_") if w]
    if not words:
        return ""
    words[0] += r"(?:e?s|ed|d)?"
    return r"\b" + r"[\s\-]+".join(words) + r"\b"


def matched_relation(query: str, edges: Sequence[HyperEdgeRecord]) -> str | None:
    """The input predicate (longest) whose phrase occurs in the question, else ``None``."""
    best: str | None = None
    for p in sorted({e.predicate for e in edges}):
        if _pred(p) in _NON_RELATION:
            continue
        rx = _relation_phrase(p)
        if rx and re.search(rx, query, re.IGNORECASE) and (best is None or len(_pred(p)) > len(_pred(best))):
            best = p
    return best


def wh_applicable(query: str, edges: Sequence[HyperEdgeRecord]) -> bool:
    """A wh-question over an input with class-membership edges whose relation phrase is one of the input's predicates,
    or that has the attribute shape ("what <word> is X")."""
    if not _WH_RE.search(query or "") or not any(_pred(e.predicate) in _MEMBERSHIP for e in edges):
        return False
    return matched_relation(query, edges) is not None or bool(_ATTR_SHAPE_RE.search(query))


def strict_attribute_question(query: str, instance: str) -> str | None:
    """The asked noun of a question that is EXACTLY "<wh> <noun> <copula> <instance>" (nothing else content-bearing: no
    other verb, preposition, particle or noun), else ``None``. "What year was X born?" / "Which country is X from?" are
    not of this shape."""
    m = re.match(
        rf"^\W*(?:what|which)\s+([\w-]+)\s+(?:is|are|was|were)\s+(?:the\s+)?{re.escape(instance.strip().lower())}\W*$",
        (query or "").strip().lower(),
    )
    return m.group(1) if m else None


def extra_content(query: str, instance: str, relation_words: Sequence[str]) -> list[str]:
    """Content words of the question that are neither the instance, the relation phrase, a wh-word nor a stop word. A
    deduction question is just "<wh> <aux> <instance> <relation phrase>": anything else makes it a natural question
    that the chain cannot answer."""
    stop = _stopwords()
    inst_w = set(re.findall(r"[a-z]+", instance.lower()))
    rel = [w for w in relation_words if w]
    out = []
    for w in re.findall(r"[a-z]+", (query or "").lower()):
        if len(w) <= 2 or w in stop or w in inst_w or _WH_RE.fullmatch(w):
            continue
        if any(w == r or (len(min(w, r, key=len)) >= 3 and (w.startswith(r) or r.startswith(w))) for r in rel):
            continue
        out.append(w)
    return out


def _render(entity: str, value: str, chain: str, kind: str) -> str:
    return "\n".join([P8C_HEADER, f"Entity: {entity}", f"{P8C_KIND} {kind}", f"{P8C_PREFIX} {value}", f"Derivation: {chain}"])


def _word_rx(forms: Sequence[str]) -> re.Pattern[str] | None:
    forms = [f for f in forms if f]
    if not forms:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(f) for f in sorted(set(forms), key=len, reverse=True)) + r")(?!\w)")


def _unanimous(per_member: dict[str, set[str]]) -> tuple[str | None, str]:
    """``(value, reason)``: the one value stated by EVERY member with a recorded value, else ``(None, reason)``."""
    if not per_member:
        return None, "no_member_values"
    common = set.intersection(*per_member.values())
    if len(common) == 1:
        return next(iter(common)), ""
    return None, "disagree" if not common else "ambiguous_value"


# --------------------------------------------------------------------------- store-edge path


def _values_of(
    cid: bytes, edges: Sequence[HyperEdgeRecord], nodes: dict[bytes, NodeRecord],
    attrs: Sequence[UnaryAttributeRecord] | None,
) -> dict[str, set[int]]:
    """Recorded values of an entity -> the provenance ids that state them."""
    out: dict[str, set[int]] = {}
    for e in edges:
        if _pred(e.predicate) in _ATTRIBUTE and _subj(e) == cid:
            o = _obj(e)
            if o in nodes:
                out.setdefault(_name(nodes[o]), set()).add(e.provenance_id)
    for ua in attrs or ():
        if ua.entity_cid == cid and getattr(ua.polarity, "name", "TRUE") == "TRUE" and ua.attribute.strip():
            out.setdefault(ua.attribute.strip().lower(), set()).add(ua.provenance_id)
    return out


def derive_wh(
    query: str,
    edges: Sequence[HyperEdgeRecord],
    nodes: dict[bytes, NodeRecord],
    attrs: Sequence[UnaryAttributeRecord] | None = None,
    trace: dict[str, Any] | None = None,
    prov: dict[int, Any] | None = None,
) -> str:
    """The verified derivation block from the store's edges, or ``""`` (the reason in ``trace["fallback"]``)."""
    info: dict[str, Any] = trace if trace is not None else {}
    info.update({"fired": False, "bound": False, "kind": None, "fallback": None, "source": "store"})
    try:
        if not wh_applicable(query, edges):
            info["fallback"] = "not_applicable"
            return ""
        info["fired"] = True
        member_edges = [e for e in edges if _pred(e.predicate) in _MEMBERSHIP and _subj(e) in nodes and _obj(e) in nodes]
        q_l = query.lower()
        subjects = {_subj(e) for e in member_edges}
        ents = sorted(subjects, key=lambda c: -len(_name(nodes[c])))
        inst = next(
            (c for c in ents if _name(nodes[c]) and re.search(rf"(?<!\w){re.escape(_name(nodes[c]))}(?!\w)", q_l)), None
        )
        if inst is None:
            info["fallback"] = "no_instance"
            return ""
        iname = nodes[inst].name.strip()
        classes = [nodes[_obj(e)] for e in member_edges if _subj(e) == inst]
        rel = matched_relation(query, edges)
        if rel is not None:
            info["kind"] = "deduction"
            if extra_content(query, iname, _pred(rel).split("_")):
                info["fallback"] = "extra_content"
                return ""
            for cls in classes:
                keys = noun_keys(cls.name)
                vals: dict[str, str] = {}
                rule_subj = ""
                for e in edges:
                    s, o = _subj(e), _obj(e)
                    if _pred(e.predicate) != _pred(rel) or s is None or s == inst or s not in nodes or o not in nodes:
                        continue
                    if noun_keys(nodes[s].name) & keys:
                        vals.setdefault(_name(nodes[o]), nodes[o].name.strip())
                        rule_subj = nodes[s].name.strip()
                if len(vals) == 1:
                    val = next(iter(vals.values()))
                    info["bound"] = True
                    rel_txt = _pred(rel).replace("_", " ")
                    chain = f"{iname} is a {cls.name.strip()}; {rule_subj} {rel_txt} {val} => {iname} {rel_txt} {val}"
                    return _render(iname, val, chain, "deduction")
                if len(vals) > 1:
                    info["fallback"] = "ambiguous_rule"
                    return ""
            info["fallback"] = "no_rule_chain" if classes else "no_class"
            return ""
        info["kind"] = "induction"
        asked = strict_attribute_question(query, iname)
        if asked is None:
            info["fallback"] = "shape"
            return ""
        if _values_of(inst, edges, nodes, attrs):
            info["fallback"] = "instance_has_value"
            return ""
        asked_rx = _word_rx(sorted(noun_keys(asked) | {asked}))
        for cls in classes:
            keys = noun_keys(cls.name)
            members = {_subj(e) for e in member_edges if _subj(e) != inst and noun_keys(nodes[_obj(e)].name) & keys}
            info["class_members"] = len(members)
            per: dict[str, dict[str, set[int]]] = {}
            for m in sorted(members, key=lambda c: nodes[c].name):
                vs = _values_of(m, edges, nodes, attrs)
                if vs:
                    per[nodes[m].name.strip()] = vs
            info["members_with_value"] = len(per)
            if asked_rx is not None and prov:  # statements that name the asked noun are the only ones that count
                def says(pids: set[int]) -> bool:
                    return any(asked_rx.search((getattr(prov.get(p), "verbatim_text", "") or "").lower()) for p in pids)

                named = {m: {v for v, pids in vs.items() if says(pids)} for m, vs in per.items()}
                if any(named.values()):
                    per_vals = {m: vs for m, vs in named.items() if vs}
                else:
                    per_vals = {m: set(vs) for m, vs in per.items()}
            else:
                per_vals = {m: set(vs) for m, vs in per.items()}
            val, why = _unanimous(per_vals)
            if val is None:
                if why != "no_member_values":
                    info["fallback"] = why
                    return ""
                continue
            info["bound"] = True
            chain = (
                f"{iname} is a {cls.name.strip()}; {', '.join(list(per_vals)[:6])} (also {cls.name.strip()}) "
                f"are {val} => {iname} is {val}"
            )
            return _render(iname, val, chain, "induction")
        info["fallback"] = "no_member_values" if classes else "no_class"
        return ""
    except Exception as exc:  # P8C must never break answering
        info["fallback"] = "error"
        info["error"] = f"{type(exc).__name__}: {exc}"
        return ""


# --------------------------------------------------------------------------- provenance-text path
# The store may hold no membership / relation edge for a sentence of the input (only co-occurrence pairs). The verbatim
# provenance text still has it: a cheap regex prefilter picks the copula-shaped sentences that mention the question's
# words (each stage with its own cap) and only those are parsed.

_MAX_SENT_CHARS = 200
_CAPS = {"instance": 60, "class": 60, "members": 80}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SENT_CACHE: dict[int, list[tuple[tuple[int, int, int], str, str]]] = {}
_SENT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    try:
        from spacy.lang.en.stop_words import STOP_WORDS

        return frozenset(STOP_WORDS)
    except Exception:  # pragma: no cover
        return frozenset()


def _sentences(prov: dict[int, Any]) -> list[tuple[tuple[int, int, int], str, str]]:
    """``((char_start, provenance_id, position), sentence, lowercase)`` of every short sentence of the provenance text, in
    order; the split is cached by the CONTENT of the provenance map (a hash over every (id, char_start, text)), never by
    object identity, under a lock."""
    ids = sorted(prov, key=lambda k: (getattr(prov[k], "char_start", 0), k))
    key = hash(tuple((k, getattr(prov[k], "char_start", 0), hash(prov[k].verbatim_text or "")) for k in ids))
    with _SENT_LOCK:
        hit = _SENT_CACHE.get(key)
    if hit is not None:
        return hit
    out: list[tuple[tuple[int, int, int], str, str]] = []
    for pid in ids:
        p = prov[pid]
        for j, s in enumerate(_SENT_SPLIT.split(re.sub(r"\s+", " ", p.verbatim_text or ""))):
            s = s.strip()
            if 2 < len(s) <= _MAX_SENT_CHARS:
                out.append(((getattr(p, "char_start", 0), pid, j), s, s.lower()))
    with _SENT_LOCK:
        if len(_SENT_CACHE) >= 4:
            _SENT_CACHE.pop(next(iter(_SENT_CACHE)), None)
        _SENT_CACHE[key] = out
    return out


def _span(tok: Any) -> str:
    """Subject / object phrase: the subtree without determiners and punctuation."""
    return " ".join(t.text for t in tok.subtree if t.pos_ not in ("DET", "PUNCT")).strip()


def _facts(doc: Any) -> list[tuple[str, ...]]:
    """Copula / prepositional / verb facts of one parsed sentence (dependency labels and the copula lemma only):
    ``("member", subj, cls)``, ``("rule", cls, relation phrase, obj surface, obj lemma)``, ``("attr", subj, value, text)``."""
    out: list[tuple[str, ...]] = []
    text = doc.text.lower()
    for root in doc:
        if root.dep_ != "ROOT":
            continue
        subj = next((c for c in root.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        if subj is None:
            continue
        sp = _span(subj).lower()
        if root.lemma_ == "be":
            attr = next((c for c in root.children if c.dep_ == "attr" and c.pos_ in ("NOUN", "PROPN")), None)
            if attr is not None and any(d.dep_ == "det" and "Ind" in d.morph.get("Definite") for d in attr.children):
                comp_words = [c.text.lower() for c in attr.children if c.dep_ == "compound"]
                out.append(("member", sp, " ".join(comp_words + [attr.text.lower()])))
                continue
            comp = next((c for c in root.children if c.dep_ in ("acomp", "attr") and c.pos_ == "ADJ"), None)
            if comp is not None:
                prep = next((c for c in comp.children if c.dep_ == "prep"), None)
                pobj = next((c for c in prep.children if c.dep_ == "pobj"), None) if prep is not None else None
                if pobj is not None:
                    rel = f"{comp.lemma_.lower()} {prep.lemma_.lower()}"
                    out.append(("rule", sp, rel, pobj.text.lower(), pobj.lemma_.lower()))
                elif prep is None:
                    out.append(("attr", sp, comp.text.lower(), text))
        elif root.pos_ == "VERB":
            prep = next((c for c in root.children if c.dep_ == "prep"), None)
            tgt = next((c for c in root.children if c.dep_ == "dobj"), None)
            if tgt is None and prep is not None:
                tgt = next((c for c in prep.children if c.dep_ == "pobj"), None)
            if tgt is not None:
                rel = root.lemma_.lower() + (f" {prep.lemma_.lower()}" if prep is not None and tgt.dep_ == "pobj" else "")
                out.append(("rule", sp, rel, tgt.text.lower(), tgt.lemma_.lower()))
    return out


def derive_wh_text(query: str, prov: dict[int, Any] | None, trace: dict[str, Any] | None = None) -> str:
    """P8-C over the provenance text (the store-edge path found nothing). ``""`` and a ``fallback`` in ``trace`` when no
    chain binds. The latest membership sentence of a subject wins; a rule's relation phrase must be in the question."""
    info: dict[str, Any] = trace if trace is not None else {}
    t0 = time.perf_counter()
    info.update({
        "fired": False, "bound": False, "kind": None, "fallback": None, "source": "text", "sentences_parsed": 0,
        "parsed_instance": 0, "parsed_class": 0, "parsed_members": 0,
    })
    try:
        if not prov or not _WH_RE.search(query or ""):
            info["fallback"] = "not_applicable"
            return ""
        q_l = query.lower()
        stop = _stopwords()
        qtoks = {w for w in re.findall(r"[a-z]+", q_l) if len(w) > 2 and w not in stop and not _WH_RE.fullmatch(w)}
        if not qtoks:
            info["fallback"] = "no_content_words"
            return ""
        sents = _sentences(prov)
        q_rx = _word_rx(sorted(qtoks | {f"{w}{s}" for w in qtoks for s in ("s", "es", "ed", "d")}))
        # cheap shape check before any spaCy call: a membership-shaped sentence ("is a") must mention a question word
        if q_rx is None or not any(_COPULA_A_RE.search(sl) and q_rx.search(sl) for _, _, sl in sents):
            info["fallback"] = "no_copula_candidate"
            return ""
        nlp = _get_nlp()
        qdoc = _nlp_doc(nlp, query)
        qlem = {t.lemma_.lower() for t in qdoc} | {t.text.lower() for t in qdoc}
        parsed: dict[str, list[tuple[str, ...]]] = {}
        order: dict[str, tuple[int, int, int]] = {}

        def parse(rx: re.Pattern[str] | None, stage: str, need_be: bool) -> None:
            if rx is None:
                return
            todo: list[tuple[tuple[int, int, int], str]] = []
            seen: set[str] = set()
            for k, s, sl in sents:
                if s in parsed or s in seen or not rx.search(sl) or (need_be and not _BE_RE.search(sl)):
                    continue
                seen.add(s)
                todo.append((k, s))
            todo.sort(key=lambda ks: -sum(1 for w in qtoks if w in ks[1].lower()))  # most question words first (stable)
            todo = todo[: _CAPS[stage]]
            for (k, s), doc in zip(todo, _nlp_pipe(nlp, [s for _, s in todo])):
                parsed[s] = _facts(doc)
                order[s] = k
            info[f"parsed_{stage}"] = len(todo)
            info["sentences_parsed"] = len(parsed)
            for k, s, _ in sents:  # the latest occurrence of an identical sentence sets its position
                if s in order and k > order[s]:
                    order[s] = k

        def ordered() -> list[tuple[str, ...]]:
            return [f for _, f in sorted(((order[s], f) for s, fs in parsed.items() for f in fs), key=lambda x: x[0])]

        parse(q_rx, "instance", True)
        member: dict[str, str] = {}  # subject -> class (the latest sentence wins)
        for f in ordered():
            if f[0] == "member":
                member[f[1]] = f[2]
        inst = next((s for s in sorted(member, key=len, reverse=True) if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", q_l)), None)
        if inst is None:
            info["fallback"] = "no_instance"
            return ""
        info["fired"] = True
        cls = member[inst]
        keys = _class_keys(cls)
        cls_rx = _word_rx(sorted(set(keys) | {cls} | {f"{k}s" for k in keys} | {f"{k}es" for k in keys}))
        parse(cls_rx, "class", False)  # sentences naming the class (its rules, its other members)
        rules = [
            f for f in ordered()
            if f[0] == "rule" and _class_keys(f[1]) & keys and f[2].split() and all(w in qlem for w in f[2].split())
        ]
        full = [f for f in rules if _class_keys(f[1]) & noun_keys(cls)]
        rules = full or rules  # a rule on the full class phrase outranks one on its head noun
        if rules:
            info["kind"] = "deduction"
            last = rules[-1]
            if extra_content(query, inst, last[2].split()):
                info["fallback"] = "extra_content"
                return ""
            if len({f[4] for f in rules if f[2] == last[2]}) > 1:
                info["fallback"] = "ambiguous_rule"
                return ""
            written = f' (written "{last[3]}")' if last[3] != last[4] else ""
            info["bound"] = True
            chain = f"{inst} is a {cls}; {last[1]} {last[2]} {last[3]} => {inst} {last[2]} {last[4]}{written}"
            return _render(inst, last[4], chain, "deduction")
        info["kind"] = "induction"
        asked = strict_attribute_question(query, inst)
        if asked is None:
            info["fallback"] = "no_rule_chain"
            return ""
        for f in ordered():  # the class-noun sentences name the other members
            if f[0] == "member":
                member[f[1]] = f[2]
        members = {s for s, c in member.items() if s != inst and _class_keys(c) & keys}
        info["class_members"] = len(members)
        parse(_word_rx(sorted(members | {inst})), "members", True)
        attrs = [f for f in ordered() if f[0] == "attr"]
        if any(f[1] == inst for f in attrs):
            info["fallback"] = "instance_has_value"
            return ""
        asked_rx = _word_rx(sorted(noun_keys(asked) | {asked}))
        mine = [f for f in attrs if f[1] in members]
        named = [f for f in mine if asked_rx is not None and asked_rx.search(f[3])]
        per: dict[str, set[str]] = {}
        for f in named or mine:
            per.setdefault(f[1], set()).add(f[2])
        info["members_with_value"] = len(per)
        val, why = _unanimous(per)
        if val is None:
            info["fallback"] = why
            return ""
        info["bound"] = True
        chain = f"{inst} is a {cls}; {', '.join(sorted(per)[:6])} (also {cls}) are {val} => {inst} is {val}"
        return _render(inst, val, chain, "induction")
    except Exception as exc:  # P8C must never break answering
        info["fallback"] = "error"
        info["error"] = f"{type(exc).__name__}: {exc}"
        return ""
    finally:
        info["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
