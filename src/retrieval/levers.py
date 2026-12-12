"""plan07 S5: retrieval lever flags (L1, L3, L4, L5, L8, C1, C2), shared by the wavefront PPR and Dentate engines.

A lever dict is ``{"L5": True, "C1": 0.5, ...}`` set as the attribute ``levers`` on an object (the S5 harness does this
for the arm, its engine and the PPR engine). Reading is always ``lever_value(getattr(self, "levers", {}), "L5")``.
Every lever is OFF unless present with a truthy value, so an object without the attribute behaves exactly as before.
"""

from __future__ import annotations

from typing import Any, Mapping

DEFAULTS: dict[str, float] = {
    "L1": 1.0,  # weight of the BM25-over-propositions ranking next to the graph (edge) ranking in the RRF fusion
    "L3": 1.0,  # weight of the BM25 / dense rankings next to the graph ranking in the RRF fusion
    "L4": 0.85,  # tau: cosine threshold of the embedding merge rule (the string rule has no threshold)
    "L5": 0.5,  # weight of the bridge-expansion pass added to the first-pass scores
    "L8": 1.0,  # exponent of the specificity factor
    "C1": 0.5,  # eta: forward transition weight of a superseded edge x (1 - eta) for a current-state query
    "C2": 1.0,  # on / off only
    "RB2": 1.0,  # plan08 RB2: on / off only (one shared time-scope parse: derivation, critics, soft interval boost)
    "QP": 1.0,  # plan08 QP: on / off only (typed question parse routes + answers the symbolic derivation; runs with RB2)
    "P8K": 1.0,  # plan08 P8-K: on / off only (Stream 1 precedence sentence + one consistency back-prompt; runs with RB2)
    "P8C": 1.0,  # plan08 P8-C: on / off only (wh-question deduction / induction derivation over the store)
    "P8M4": 1.0,  # plan08 P8-M4: on / off only (list-answer enumeration of the whole chain for "all X that ..." questions)
    "S1H": 1.0,  # plan08 S1-H: on / off only (Stream 1 hygiene: junk fact chains, duplicate timeline lines, contradictory states)
    "P8JA": 1.0,  # plan08 P8-J(a): on / off only (ordering confidence before a superseded / timeline critique; low = no back-prompt)
    "ARV": 1.0,  # plan09 ARV: on / off only (answer re-ingestion verifier: adds arv_* trace keys, never changes an answer or prompt)
    "TT": 1.0,  # plan09 S.2: on / off only (transaction-time anchoring: "elapsed / order" Stream 1 view from the session dates)
    "S3": 1.0,  # plan09 S.3: CV certified views ("a" = candidates shown, "b" / True = candidates omitted)
    "G2D": 1.0,  # plan08 §2d: on / off only (threshold-free sufficiency gate + one retry, every budgeted arm)
    "G2D_RANDOM": 0.0,  # plan08 §2d control: retry rate p of a random retry (needs an explicit rate, G2D_RANDOM=0.35)
    "rb5_cooc": 1.0,  # plan08 RB5: on / off only (sentence co-occurrence links in the wavefront transition matrices)
    "u2_sparsity_tau": 0.0,  # plan08 U2: triple-density threshold tau (triples / 100 tokens); needs an explicit value, <= 0 = off
}


def _check_u2(v: Any) -> None:
    """``u2_sparsity_tau`` needs an explicit positive tau: a bare / "on" flag or a negative value raises (it would run as
    off); only None / False / 0 / "off" mean off."""
    if v is None or v is False:
        return
    if v is True or (isinstance(v, str) and v.strip().lower() in ("on", "true", "yes")):
        raise ValueError("lever u2_sparsity_tau needs an explicit tau (u2_sparsity_tau=<triples per 100 tokens>), not a bare flag")
    try:
        f = float(v)
    except (TypeError, ValueError):
        if isinstance(v, str) and v.strip().lower() in ("", "off", "false", "no"):
            return
        raise ValueError(f"lever u2_sparsity_tau: {v!r} is not a number") from None
    if f < 0.0:
        raise ValueError(f"lever u2_sparsity_tau must be > 0 (got {v!r})")


def _check_g2d_random(v: Any) -> None:
    """``G2D_RANDOM`` needs an explicit rate in (0, 1]: a bare flag, a rate above 1 or a negative one raises (it would run
    as a different control than intended); only None / False / 0 / "off" mean off."""
    if v is None or v is False:
        return
    if v is True or (isinstance(v, str) and v.strip().lower() in ("on", "true", "yes")):
        raise ValueError("lever G2D_RANDOM needs an explicit retry rate (G2D_RANDOM=0.35), not a bare flag")
    try:
        f = float(v)
    except (TypeError, ValueError):
        if isinstance(v, str) and v.strip().lower() in ("", "off", "false", "no"):
            return
        raise ValueError(f"lever G2D_RANDOM: {v!r} is not a number") from None
    if f < 0.0 or f > 1.0:
        raise ValueError(f"lever G2D_RANDOM is a rate in (0, 1] (got {v!r})")


def lever_value(levers: Mapping[str, Any] | None, name: str) -> float | None:
    """``None`` when the lever is off (absent, False, 0, "off"); else its numeric value (``True`` -> the default)."""
    if not levers or name not in levers:
        return None
    v = levers[name]
    if name == "u2_sparsity_tau":
        _check_u2(v)
    if name == "G2D_RANDOM":
        _check_g2d_random(v)
    if v is None or v is False:
        return None
    if v is True:
        return DEFAULTS.get(name, 1.0)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("", "off", "false", "no", "0"):
            return None
        if low in ("on", "true", "yes"):
            return DEFAULTS.get(name, 1.0)
        try:
            v = float(low)
        except ValueError:
            return DEFAULTS.get(name, 1.0)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return DEFAULTS.get(name, 1.0)
    return f if f != 0.0 else None


def active_levers(levers: Mapping[str, Any] | None, names: tuple[str, ...] | None = None) -> dict[str, float]:
    """The active levers (optionally only ``names``) as ``{name: value}``, sorted by name."""
    out: dict[str, float] = {}
    for n in sorted(names if names is not None else (levers or {})):
        v = lever_value(levers, n)
        if v is not None and n in DEFAULTS:
            out[n] = v
    return out


def lever_signature(levers: Mapping[str, Any] | None, names: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    """Hashable form of the active levers among ``names``: part of every cache key of a lever-dependent structure."""
    return tuple(active_levers(levers, names).items())
