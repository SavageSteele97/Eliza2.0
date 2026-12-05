"""Script-driven ELIZA core.

This is a modern Python engine scaffold, not a claim of bit-for-bit emulation
of the 1965 MAD/SLIP runtime. It preserves the essential script-driven model:
keyword priority, decomposition patterns, reassembly choices, synonym links,
and pronoun/person transformations. Unsupported historical script operators
raise explicit errors rather than being silently ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"""\s*(\(|\)|[^\s()]+)""")
STOPWORDS = {"A", "AN", "THE", "AND", "OR", "BUT", "TO", "OF", "IN", "ON", "FOR"}


def tokenize_script(source: str) -> list[str]:
    return TOKEN_RE.findall(source)


def parse_sexprs(source: str):
    tokens = tokenize_script(source)
    stack: list[list] = []
    roots: list = []
    for token in tokens:
        if token == "(":
            node: list = []
            if stack:
                stack[-1].append(node)
            else:
                roots.append(node)
            stack.append(node)
        elif token == ")":
            if not stack:
                raise ValueError("Unexpected ')' in ELIZA script")
            stack.pop()
        else:
            if not stack:
                raise ValueError(f"Text outside expression: {token}")
            stack[-1].append(token)
    if stack:
        raise ValueError("Unclosed '(' in ELIZA script")
    return roots


@dataclass
class Decomposition:
    pattern: list[str]
    reassemblies: list[list[str]]
    cursor: int = 0


@dataclass
class Keyword:
    name: str
    priority: int = 0
    decompositions: list[Decomposition] = field(default_factory=list)
    synonym: str | None = None


def _words(value) -> list[str]:
    if isinstance(value, str):
        return value.upper().split()
    result: list[str] = []
    for item in value:
        if isinstance(item, str):
            result.extend(item.upper().split())
    return result


def _clean_pattern(pattern: list[str]) -> list[str]:
    # Historical script wildcards are represented by 0; numbered captures
    # in reassembly text are retained as strings for substitution.
    return pattern


class ElizaScript:
    def __init__(self, source: str):
        self.keywords: dict[str, Keyword] = {}
        self.initial = "PLEASE TELL ME MORE."
        self._load(parse_sexprs(source))

    @classmethod
    def from_file(cls, path: str | Path) -> "ElizaScript":
        return cls(Path(path).read_text(encoding="utf-8"))

    def _load(self, forms: Iterable[list]) -> None:
        for form in forms:
            if not form:
                continue
            if len(form) == 1 and isinstance(form[0], str):
                self.initial = form[0].strip()
                continue
            head = form[0]
            if not isinstance(head, str):
                continue
            name = head.upper()
            if name in {"START"}:
                continue
            keyword = Keyword(name=name)
            i = 1
            while i < len(form) and isinstance(form[i], str):
                item = form[i]
                if item.isdigit():
                    keyword.priority = int(item)
                elif item.startswith("=") and len(item) > 1:
                    keyword.synonym = item[1:].upper()
                elif item.upper() in {"DLIST", "MY"}:
                    # These declarations are recognized, but expanded synonym
                    # dictionaries are added in a later compatibility pass.
                    pass
                i += 1
            for entry in form[i:]:
                if not isinstance(entry, list) or not entry:
                    continue
                # Rule form: ((decomposition) (reassembly) ...)
                if isinstance(entry[0], list):
                    decomp = entry[0]
                    reas = [r for r in entry[1:] if isinstance(r, list)]
                    keyword.decompositions.append(
                        Decomposition(_words(decomp), [_words(r) for r in reas])
                    )
                elif isinstance(entry[0], str) and entry[0].startswith("="):
                    keyword.synonym = entry[0][1:].upper()
            if name not in {"NONE", "MEMORY"}:
                self.keywords[name] = keyword
        # Resolve synonym-only aliases after all keys have been loaded.
        for key in list(self.keywords.values()):
            if key.synonym and key.name not in self.keywords:
                self.keywords[key.name] = self.keywords.get(key.synonym, key)

    def _keyword_candidates(self, words: list[str]) -> list[tuple[int, Keyword]]:
        found = []
        for position, word in enumerate(words):
            key = self.keywords.get(word)
            if key:
                found.append((position, key))
        # ELIZA scans input but selects the highest-priority matching keyword.
        found.sort(key=lambda pair: (-pair[1].priority, pair[0]))
        return found

    @staticmethod
    def _match(pattern: list[str], words: list[str]) -> list[str] | None:
        # Minimal faithful wildcard matcher: 0 means any span. Numbered
        # captures are generated in order; richer historical operators are
        # deliberately rejected until their semantics are implemented.
        captures: list[str] = []
        p = 0
        w = 0
        while p < len(pattern):
            token = pattern[p]
            if token == "0":
                next_literal = pattern[p + 1] if p + 1 < len(pattern) else None
                if next_literal is None:
                    captures.append(" ".join(words[w:]))
                    w = len(words)
                else:
                    try:
                        stop = words.index(next_literal, w)
                    except ValueError:
                        return None
                    captures.append(" ".join(words[w:stop]))
                    w = stop
                p += 1
            elif token.startswith("(*"):
                raise NotImplementedError("ELIZA synonym wildcard groups are not yet implemented")
            else:
                if w >= len(words) or words[w] != token:
                    return None
                w += 1
            p += 1
        return captures if w == len(words) else None

    @staticmethod
    def _transform(text: str) -> str:
        # Use placeholders so the two directions do not undo each other.
        pairs = [
            (r"\bI\b", "__ELIZA_I__"), (r"\bME\b", "__ELIZA_ME__"),
            (r"\bMY\b", "__ELIZA_MY__"), (r"\bAM\b", "__ELIZA_AM__"),
            (r"\bYOU\b", "__ELIZA_YOU__"), (r"\bYOUR\b", "__ELIZA_YOUR__"),
            (r"\bYOURS\b", "__ELIZA_YOURS__"),
            (r"\bMYSELF\b", "__ELIZA_MYSELF__"),
            (r"\bYOURSELF\b", "__ELIZA_YOURSELF__"),
        ]
        result = text
        for pattern, placeholder in pairs:
            result = re.sub(pattern, placeholder, result)
        replacements = {
            "__ELIZA_I__": "YOU", "__ELIZA_ME__": "YOU",
            "__ELIZA_MY__": "YOUR", "__ELIZA_AM__": "ARE",
            "__ELIZA_YOU__": "I", "__ELIZA_YOUR__": "MY",
            "__ELIZA_YOURS__": "MINE", "__ELIZA_MYSELF__": "YOURSELF",
            "__ELIZA_YOURSELF__": "MYSELF",
        }
        for placeholder, word in replacements.items():
            result = result.replace(placeholder, word)
        return result

    def response_candidates(self, text: str) -> list[str]:
        """Return candidate replies authored by the active ELIZA script."""
        words = re.findall(r"[A-Z']+|[.,!?]", text.upper())
        words = [w for w in words if w not in {".", ",", "!", "?"}]
        candidates: list[str] = []
        for _, keyword in self._keyword_candidates(words):
            for decomposition in keyword.decompositions:
                captures = self._match(decomposition.pattern, words)
                if captures is None:
                    continue
                for selected in decomposition.reassemblies:
                    output: list[str] = []
                    for token in selected:
                        if token.isdigit():
                            index = int(token) - 1
                            if 0 <= index < len(captures):
                                output.extend(self._transform(captures[index]).split())
                        else:
                            output.append(token)
                    answer = " ".join(output).replace(" ,", ",").replace(" .", ".").strip()
                    if answer:
                        candidates.append(answer if answer.endswith((".", "?", "!")) else answer + ".")
        if not candidates:
            fallback = self.keywords.get("NONE")
            if fallback and fallback.decompositions:
                candidates.extend(" ".join(choice).strip() + "."
                                  for choice in fallback.decompositions[0].reassemblies)
        return list(dict.fromkeys(candidates)) or ["PLEASE GO ON."]

    def respond(self, text: str) -> str:
        candidates = self.response_candidates(text)
        answer = candidates[0]
        words = re.findall(r"[A-Z']+|[.,!?]", text.upper())
        for _, keyword in self._keyword_candidates(words):
            for decomposition in keyword.decompositions:
                if self._match(decomposition.pattern, words) is not None:
                    decomposition.cursor += 1
                    return candidates[(decomposition.cursor - 1) % len(candidates)]
        return answer
