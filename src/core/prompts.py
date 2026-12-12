"""Shared reader system prompts and output contracts across all baseline and Dentate architectures (v7.3).

Ensures fair evaluation (BL #6, HF #9, HARN #3) so no arm is handicapped by ambiguous
answer-format expectations or domain-polluted exemplar guidance.
"""

from __future__ import annotations

# Domain-separated output contracts (HARN #3)
_SHARED_QA_CONTRACT = (
    "OUTPUT CONTRACT:\n"
    "- After the thinking block, you can only summarize your thinking in 2-3 sentences and then you need to conclude to the answer clearly.\n"
    "- Output your answer in the format: FINAL_ANSWER: <answer>\n"
    "- Stop immediately after outputting FINAL_ANSWER: <answer>. Do not write anything after the final answer.\n"
    "- <answer> is the shortest complete span that answers the question (an entity, date, number, yes/no, or true/false/unknown)."
)

_SHARED_PLANNING_CONTRACT = (
    "OUTPUT CONTRACT:\n"
    "- After the thinking block, you can only summarize your thinking in 2-3 sentences and then you need to conclude to the answer clearly.\n"
    "- Write the plan as a sequence of actions in exactly the same wording as the example plan given in the prompt, separated by a semicolon followed by a space, without numbering.\n"
    "- Output FINAL_ANSWER: followed by the actions, with NO conversational filler or explanation.\n"
    "- Stop immediately after outputting the plan. Do not write anything after the final action."
)

# Backward-compatible alias
SHARED_OUTPUT_CONTRACT = _SHARED_QA_CONTRACT

# Domain-separated worked exemplars (HARN #3)
_QA_ONE_SHOT_EXEMPLAR = (
    "WORKED EXEMPLAR:\n"
    "Context: [Passage 1] Alice originally resided in Seattle, but subsequently relocated to Boston. "
    "[Passage 2] The governor of Massachusetts resides in Boston.\n"
    "Question: In which city does Alice currently reside?\n"
    "Reasoning: Passage 1 records that Alice moved from Seattle to Boston, making Boston her latest active location.\n"
    "FINAL_ANSWER: Boston"
)

# Backward-compatible alias
_ONE_SHOT_EXEMPLAR = _QA_ONE_SHOT_EXEMPLAR


def _normalize_arm_kind(arm_kind: str) -> str:
    k = arm_kind.lower().strip()
    if k in ("base", "base_llm"):
        return "base"
    if k == "dentate_s3":
        return "dentate_s3"
    if k in ("dentate",):
        return "dentate"
    return "rag"


def _normalize_task_type(task_type: str) -> str:
    t = (task_type or "qa").lower().strip()
    if t in ("planning", "plan"):
        return "planning"
    if t in ("state", "tracking"):
        return "state"
    return "qa"


def build_reader_system_prompt(
    arm_kind: str,
    prompt_style: str = "one_shot_exemplar",
    task_type: str = "qa",
    thinking_budget: int = 0,
    reasoning_directive: str | None = None,
    reasoning_schema: object | None = None,
) -> str:
    """Builds the standardized reader system prompt for any evaluation arm.

    Args:
        arm_kind: "base" (full document), "rag" (retrieved passages), or "dentate" (dual-stream).
        prompt_style: "minimal_contract", "structured_guide", or "one_shot_exemplar".
        task_type: "qa" / "short_qa" (factual QA), "state" (state tracking), or "planning" (a plan: a sequence of actions).
        thinking_budget: Optional thinking headroom token ceiling. If > 0, injects a concise-thinking directive.
        reasoning_directive: Optional explicit reasoning directive (e.g. from EXP-29 thinking ladder).
        reasoning_schema: Optional ``ReasoningSchema`` (EXP-29 / G9). When it carries a JSON schema, the
            FINAL_ANSWER contract, thinking rules and exemplar are replaced by the schema's own contract.

    Returns:
        Formatted system prompt containing the domain-separated contract and worked exemplar.
    """
    kind = _normalize_arm_kind(arm_kind)
    style = (prompt_style or "one_shot_exemplar").lower().strip()
    norm_task = _normalize_task_type(task_type)
    schema_mode = reasoning_schema is not None and getattr(reasoning_schema, "json_schema", None) is not None

    contract = _SHARED_PLANNING_CONTRACT if norm_task == "planning" else _SHARED_QA_CONTRACT
    # planning: the prompt itself carries the worked example plan(s); no domain-specific exemplar here (G14)
    exemplar = "" if norm_task == "planning" else _QA_ONE_SHOT_EXEMPLAR

    post_thinking_rule = (
        "- After the thinking block, you can only summarize your thinking in 2-3 sentences and then you need to conclude to the answer clearly."
    )
    concise_rule = (
        "- Keep your thinking focused on the question, avoid rambling or re-reading unchanged text, and proceed to conclude as soon as the answer is reached."
    )

    if reasoning_directive is not None:
        clean_dir = reasoning_directive.strip()
        lines_list: list[str] = []
        if clean_dir:
            lines_list.append(clean_dir if clean_dir.startswith("- ") else f"- {clean_dir}")
        lines_list.append(concise_rule)
        lines_list.append(post_thinking_rule)
        thinking_directive = "\nREASONING EFFORT & THINKING RULES:\n" + "\n".join(lines_list)
    elif thinking_budget > 0:
        thinking_directive = (
            f"\nREASONING EFFORT & THINKING RULES:\n"
            f"{concise_rule}\n"
            f"{post_thinking_rule}"
        )
    else:
        thinking_directive = (
            f"\nREASONING EFFORT & THINKING RULES:\n"
            f"{post_thinking_rule}"
        )

    # 1. Minimal Contract Style
    if style == "minimal_contract" and not schema_mode:
        if kind == "base":
            header = "You are a precise, rigorous reading comprehension assistant."
        elif kind in ("dentate", "dentate_s3"):
            header = "You are the Dentate Neuro-Symbolic Reader assistant."
        else:
            header = "You are a precise, rigorous retrieval-augmented question-answering assistant."
        body = f"{header}\n\n{contract}"
        return f"{body}\n{thinking_directive}" if thinking_directive else body

    # 2. Structured Guide Base Instructions
    if kind == "base":
        role_desc = (
            "You are a precise, rigorous reading comprehension assistant.\n"
            "You are provided with a complete Document containing the facts needed to answer the question."
        )
        context_rules = (
            "CRITICAL CONTEXT & REASONING RULES:\n"
            "- Base your answer strictly on the provided Document context.\n"
            "- When chronological updates or state transitions occur, always prefer the latest active state.\n"
            "- Cross-verify multi-hop links across related sections of the text."
        )
    elif kind == "dentate":
        role_desc = (
            "You are the Dentate Neuro-Symbolic Reader assistant.\n"
            "You receive two complementary evidence streams:\n"
            "1. [STREAM 1: VERIFIED SYMBOLIC DERIVATIONS & KNOWLEDGE GRAPH TRAVERSAL]: Chronologically reconciled facts "
            "and deterministic symbolic derivations.\n"
            "2. [STREAM 2: SOURCE PASSAGES]: Verbatim text excerpts from the document."
        )
        # Planning prompts (plan07 C2, G15): the critic only verifies post hoc and no derivation is injected, so the
        # "trust the verified derivation" rule is dropped there and the planning rules match every other critic arm.
        trust_rule = (
            ""
            if norm_task == "planning"
            else (
                "- If a [VERIFIED SYMBOLIC DERIVATION] or verified answer block directly answers the exact entity, variable, "
                "truth value, or action sequence asked in the question, trust its final verified value.\n"
            )
        )
        context_rules = (
            "CRITICAL CONTEXT & REASONING RULES:\n"
            f"{trust_rule}"
            "- When state transitions occur, always prefer the latest active state over outdated historical facts.\n"
            "- Cross-verify multi-hop connections between the source passages and memory facts."
        )
    elif kind == "dentate_s3":
        from src.verification.p8k import S3_STREAM1_BANNER

        role_desc = (
            "You are the Dentate Neuro-Symbolic Reader assistant.\n"
            "You receive two complementary evidence streams:\n"
            f"1. {S3_STREAM1_BANNER}: Chronologically reconciled memory facts, "
            "certified against the memory store for this question, plus uncertified candidate facts.\n"
            "2. [STREAM 2: SOURCE PASSAGES]: Verbatim text excerpts from the document."
        )
        trust_rule = (
            ""
            if norm_task == "planning"
            else (
                "- If a certified value in Stream 1 directly answers the exact entity, variable, "
                "truth value, or action sequence asked in the question, trust that certified value. "
                "Treat candidate facts in Stream 1 as unverified.\n"
            )
        )
        context_rules = (
            "CRITICAL CONTEXT & REASONING RULES:\n"
            f"{trust_rule}"
            "- When state transitions occur, always prefer the latest active state over outdated historical facts.\n"
            "- Cross-verify multi-hop connections between the source passages and memory facts."
        )
    else:  # "rag"
        role_desc = (
            "You are a precise, rigorous retrieval-augmented question-answering assistant.\n"
            "You are provided with Retrieved Passages containing the facts needed to answer the question."
        )
        context_rules = (
            "CRITICAL CONTEXT & REASONING RULES:\n"
            "- Base your answer strictly on the provided Retrieved Passages.\n"
            "- When chronological updates or state transitions occur across passages, always prefer the latest active state.\n"
            "- Cross-verify multi-hop links across related sections of the passages."
        )

    if norm_task == "planning" and schema_mode:
        task_formatting_rules = (
            "- For planning prompts, final_answer is the plan: the actions in exactly the same wording as the example plan in the prompt, separated by a semicolon followed by a space, without numbering or explanation."
        )
    elif norm_task == "planning":
        task_formatting_rules = (
            "- For planning prompts, output strictly the actions in exactly the same wording as the example plan in the prompt, separated by a semicolon followed by a space, directly after FINAL_ANSWER: without explanation or conversational filler."
        )
    else:
        task_formatting_rules = (
            "- When the question's answer set is true/false/unknown, final_answer is exactly one of those words.\n"
            "- For standard binary questions ('Are both...', 'Did...', 'Was...', 'Were...'), output strictly 'yes' or 'no'.\n"
            "- For factual and extraction questions, output the concise exact entity name, date, number, or span directly."
        )

    if schema_mode:
        return f"{role_desc}\n\n{context_rules}\n{task_formatting_rules}\n\n{reasoning_schema.system_prompt}"

    structured_text = f"{role_desc}\n\n{context_rules}\n{task_formatting_rules}"
    if thinking_directive:
        structured_text = f"{structured_text}\n{thinking_directive}"
    structured_text = f"{structured_text}\n\n{contract}"

    if style == "structured_guide":
        return structured_text

    # 3. One-Shot Exemplar Style (Default)
    return f"{structured_text}\n\n{exemplar}" if exemplar else structured_text


BASE_READER_SYSTEM_PROMPT = build_reader_system_prompt("base", "one_shot_exemplar")
DENTATE_READER_SYSTEM_PROMPT = build_reader_system_prompt("dentate", "one_shot_exemplar")
