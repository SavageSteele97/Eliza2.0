"""Build neural prompts from the live original-script ELIZA analysis."""
from __future__ import annotations
import re
from typing import Any


def _words(value):
    if isinstance(value, str):
        return value.upper().split()
    result = []
    if isinstance(value, list):
        for item in value:
            result.extend(_words(item))
    return result


def eliza_trace(engine, user_text: str) -> dict[str, Any]:
    """Read script analysis without advancing reassembly or consuming MEMORY."""
    raw_words = re.findall(r"[A-Z']+|[0-9]+", user_text.upper())
    normalized = engine._normalise(user_text)
    keys = engine._keyword_candidates(raw_words)
    selected, link_path = None, []
    for key in keys:
        current, seen = key, set()
        while current and current.name not in seen:
            seen.add(current.name)
            link_path.append(current.name)
            if current.link:
                current = engine.keywords.get(current.link)
                continue
            for decomposition in current.decompositions:
                captures = engine._match(decomposition.pattern, normalized)
                if captures is not None:
                    selected = {
                        "keyword": current.name,
                        "priority": current.priority,
                        "pattern": " ".join(_words(decomposition.pattern)),
                        "captures": captures,
                    }
                    break
            if selected:
                break
            current = None
        if selected:
            break
    if not selected:
        selected = {"keyword": "NONE", "priority": 0,
                    "pattern": "(0)", "captures": [" ".join(normalized)]}
    selected["link_path"] = link_path
    selected["normalized_input"] = normalized
    selected["pending_script_memory"] = list(engine.memory_queue)
    return selected


def build_prompt(context: str, trace: dict[str, Any], script_candidate: str,
                 corrections: list[tuple[str, str]] | None = None) -> str:
    import json
    correction_text = ""
    if corrections:
        correction_text = "\n[USER_CORRECTIONS]\n" + "\n".join(
            f"WHEN USER SAID: {u}\nPREFERRED ELIZA RESPONSE: {a}"
            for u, a in corrections[-8:])
    return ("[ELIZA_CONTEXT]\n" + context +
            "\n[ELIZA_TRACE]\n" + json.dumps(trace, ensure_ascii=False, sort_keys=True) +
            "\n[ELIZA_SCRIPT_RESPONSE]\n" + script_candidate +
            correction_text + "\n[ELIZA_REPLY]\n")
