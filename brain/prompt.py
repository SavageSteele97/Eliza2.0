"""Build neural prompts from the live original-script ELIZA analysis."""
from __future__ import annotations

from typing import Any


def eliza_trace(engine, user_text: str) -> dict[str, Any]:
    """Expose the script's actual keyword/pattern analysis as structured brain input.

    This reads the existing ELIZA engine state without advancing reassembly cursors
    or consuming MEMORY. The live response turn is still executed by the engine.
    """
    raw_words = engine._normalise(user_text)
    keyword_words = __import__("re").findall(r"[A-Z']+|[0-9]+", user_text.upper())
    keys = engine._keyword_candidates(keyword_words)
    selected = None
    visited: set[str] = set()
    link_path: list[str] = []
    for key in keys:
        current = key
        local_seen = set()
        while current and current.name not in local_seen:
            local_seen.add(current.name)
            visited.add(current.name)
            link_path.append(current.name)
            if current.link:
                current = engine.keywords.get(current.link)
                continue
            match_found = False
            for decomposition in current.decompositions:
                captures = engine._match(decomposition.pattern, raw_words)
                if captures is not None:
                    selected = {
                        "keyword": current.name,
                        "priority": current.priority,
                        "pattern": " ".join(engine._pattern_words(decomposition.pattern)),
                        "captures": captures,
                    }
                    match_found = True
                    break
            if match_found:
                break
            current = None
        if selected:
            break
    if not selected:
        selected = {
            "keyword": "NONE",
            "priority": 0,
            "pattern": "(0)",
            "captures": [" ".join(raw_words)],
        }
    selected["link_path"] = link_path
    selected["normalized_input"] = raw_words
    selected["pending_script_memory"] = list(engine.memory_queue)
    return selected


def build_prompt(context: str, trace: dict[str, Any], script_candidate: str,
                 corrections: list[tuple[str, str]] | None = None) -> str:
    """The neural brain sees dialogue plus ELIZA's real parse and script result."""
    import json

    correction_text = ""
    if corrections:
        correction_text = "\n[USER_CORRECTIONS]\n" + "\n".join(
            f"WHEN USER SAID: {u}\nPREFERRED ELIZA RESPONSE: {a}"
            for u, a in corrections[-8:]
        )
    trace_text = json.dumps(trace, ensure_ascii=False, sort_keys=True)
    return (
        "[ELIZA_CONTEXT]\n" + context +
        "\n[ELIZA_TRACE]\n" + trace_text +
        "\n[ELIZA_SCRIPT_RESPONSE]\n" + script_candidate +
        correction_text +
        "\n[ELIZA_REPLY]\n"
    )
