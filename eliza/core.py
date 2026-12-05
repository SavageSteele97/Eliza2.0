"""Script-driven ELIZA engine with keyword priority and 1966-style patterns.

The implementation is a modern Python port of the script model. It does not
emulate the MAD/SLIP runtime. Unsupported script operators are surfaced rather
than silently interpreted as ordinary text.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"\s*(\(|\)|[^\s()]+)")


def parse_sexprs(source: str) -> list[list[Any]]:
    # ELIZA scripts use semicolon-to-end-of-line comments and a bare START marker.
    source = "\n".join(line.split(";", 1)[0] for line in source.splitlines())
    source = re.sub(r"(?m)^\s*START\s*$", "", source)
    tokens = TOKEN_RE.findall(source)
    stack: list[list[Any]] = []
    roots: list[list[Any]] = []
    for token in tokens:
        if token == "(":
            node: list[Any] = []
            if stack:
                stack[-1].append(node)
            else:
                roots.append(node)
            stack.append(node)
        elif token == ")":
            if not stack:
                raise ValueError("Unexpected ')' in ELIZA script")
            stack.pop()
        elif stack:
            stack[-1].append(token)
        elif token.strip():
            raise ValueError(f"Text outside expression: {token}")
    if stack:
        raise ValueError("Unclosed '(' in ELIZA script")
    return roots


@dataclass
class Decomposition:
    pattern: list[Any]
    reassemblies: list[list[Any]]
    cursor: int = 0


@dataclass
class Keyword:
    name: str
    priority: int = 0
    substitute: str | None = None
    link: str | None = None
    decompositions: list[Decomposition] = field(default_factory=list)


def _flatten_words(value: Any) -> list[str]:
    if isinstance(value, str):
        return value.upper().split()
    out: list[str] = []
    if isinstance(value, list):
        for item in value:
            out.extend(_flatten_words(item))
    return out


class ElizaScript:
    def __init__(self, source: str):
        self.keywords: dict[str, Keyword] = {}
        self.synonym_classes: dict[str, set[str]] = {}
        self.initial = "PLEASE TELL ME YOUR PROBLEM."
        self.memory_rule: list[Any] | None = None
        self.memory_queue: deque[str] = deque(maxlen=4)
        self.memory_cursor = 0
        self._load(parse_sexprs(source))

    @classmethod
    def from_file(cls, path: str | Path) -> "ElizaScript":
        return cls(Path(path).read_text(encoding="utf-8"))

    def _load(self, forms: list[list[Any]]) -> None:
        for index, form in enumerate(forms):
            if not form:
                continue
            # The opening greeting is the one top-level list containing only text.
            if index == 0 and all(isinstance(x, str) for x in form):
                self.initial = " ".join(form).strip()
                continue
            if not isinstance(form[0], str):
                continue
            name = form[0].upper()
            if name == "MEMORY":
                self.memory_rule = form
                continue
            key = Keyword(name=name)
            i = 1
            while i < len(form) and isinstance(form[i], str):
                item = form[i]
                if item.upper() == "DLIST":
                    i += 1
                    if i < len(form) and isinstance(form[i], list):
                        class_words = _flatten_words(form[i])
                        for class_name in class_words:
                            class_name = class_name[1:] if class_name.startswith("/") else class_name
                            if class_name:
                                self.synonym_classes.setdefault(class_name, set()).add(name)
                        i += 1
                    continue
                if item.isdigit():
                    key.priority = int(item)
                elif item == "=" and i + 1 < len(form):
                    i += 1
                    key.substitute = str(form[i]).upper()
                elif item.startswith("="):
                    key.substitute = item[1:].upper()
                i += 1
            for entry in form[i:]:
                if not isinstance(entry, list) or not entry:
                    continue
                # Word classes: (WORD DLIST(/TAG WORD ...))
                if entry[0] == "DLIST":
                    # DLIST(/TAG OTHER_TAG) declares that this keyword belongs
                    # to each named synonym class.
                    class_words = _flatten_words(entry[1:])
                    for tag in class_words:
                        class_name = tag[1:] if tag.startswith("/") else tag
                        if class_name:
                            self.synonym_classes.setdefault(class_name, set()).add(name)
                    continue
                # Link-only keyword: (HOW (=WHAT))
                if isinstance(entry[0], str) and entry[0].startswith("="):
                    key.link = entry[0][1:].upper()
                    continue
                # Standard transformation: ((decomposition) (reassembly)...)
                if isinstance(entry[0], list):
                    pattern = entry[0]
                    reassemblies = [r for r in entry[1:] if isinstance(r, list)]
                    if reassemblies:
                        key.decompositions.append(Decomposition(pattern, reassemblies))
            self.keywords[name] = key

        # Build alias lookup after all rules exist. Preserve the alias's priority.
        for key in list(self.keywords.values()):
            if key.substitute and key.substitute not in self.keywords:
                self.keywords[key.substitute] = Keyword(key.substitute)

    def _normalise(self, text: str) -> list[str]:
        words = re.findall(r"[A-Z']+|[0-9]+", text.upper())
        return [self.keywords[word].substitute
                if word in self.keywords and self.keywords[word].substitute
                else word for word in words]

    def _keyword_candidates(self, words: list[str]) -> list[Keyword]:
        found: list[tuple[int, int, Keyword]] = []
        seen: set[str] = set()
        for pos, word in enumerate(words):
            key = self.keywords.get(word)
            if not key:
                continue
            if key.substitute and not key.decompositions:
                key = self.keywords.get(key.substitute, key)
            if key.name not in seen:
                found.append((key.priority, pos, key))
                seen.add(key.name)
        found.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in found]

    def _match(self, pattern: list[Any], words: list[str]) -> list[str] | None:
        def walk(pi: int, wi: int, captures: list[str]) -> list[str] | None:
            if pi == len(pattern):
                return captures if wi == len(words) else None
            atom = pattern[pi]
            if atom == "0":
                # Greedy wildcard with backtracking, as in ELIZA decomposition.
                for end in range(len(words), wi - 1, -1):
                    found = walk(pi + 1, end, captures + [" ".join(words[wi:end])])
                    if found is not None:
                        return found
                return None
            if isinstance(atom, list):
                group = _flatten_words(atom)
                if not group:
                    return None
                if group[0] == "*":
                    group = group[1:]
                elif group[0].startswith("*"):
                    group[0] = group[0][1:]
                if group and group[0].startswith("/"):
                    allowed = set()
                    for class_name in group:
                        class_name = class_name[1:] if class_name.startswith("/") else class_name
                        allowed.update(self.synonym_classes.get(class_name, set()))
                else:
                    allowed = set(group)
                if wi >= len(words) or words[wi] not in allowed:
                    return None
                return walk(pi + 1, wi + 1, captures + [words[wi]])
            if isinstance(atom, str) and atom.startswith("(/") and atom.endswith(")"):
                tag = atom[2:-1]
                if wi >= len(words) or words[wi] not in self.synonym_classes.get(tag, set()):
                    return None
                return walk(pi + 1, wi + 1, captures + [words[wi]])
            if wi >= len(words) or words[wi] != str(atom).upper():
                return None
            return walk(pi + 1, wi + 1, captures + [words[wi]])
        return walk(0, 0, [])

    @staticmethod
    def _transform(text: str) -> str:
        pairs = [
            (r"\bI\b", "__I__"), (r"\bME\b", "__ME__"),
            (r"\bMY\b", "__MY__"), (r"\bAM\b", "__AM__"),
            (r"\bYOU\b", "__YOU__"), (r"\bYOUR\b", "__YOUR__"),
            (r"\bYOURS\b", "__YOURS__"), (r"\bMYSELF\b", "__MYSELF__"),
            (r"\bYOURSELF\b", "__YOURSELF__"),
        ]
        result = text
        for pattern, placeholder in pairs:
            result = re.sub(pattern, placeholder, result)
        mapping = {
            "__I__": "YOU", "__ME__": "YOU", "__MY__": "YOUR",
            "__AM__": "ARE", "__YOU__": "I", "__YOUR__": "MY",
            "__YOURS__": "MINE", "__MYSELF__": "YOURSELF",
            "__YOURSELF__": "MYSELF",
        }
        for old, new in mapping.items():
            result = result.replace(old, new)
        return result

    def _expand_reassembly(self, rule: list[Any], captures: list[str]) -> str | None:
        if rule and rule[0] in {"NEWKEY", "PRE"}:
            return None
        output: list[str] = []
        for atom in _flatten_words(rule):
            if atom.isdigit():
                index = int(atom) - 1
                if 0 <= index < len(captures):
                    output.append(self._transform(captures[index]))
            else:
                output.append(atom)
        answer = " ".join(part for part in output if part).strip()
        answer = re.sub(r"\s+([,.!?])", r"\1", answer)
        return answer if answer.endswith((".", "?", "!")) else answer + "."

    def _run_keyword_candidates(self, key: Keyword, words: list[str],
                                visited: set[str]) -> list[str]:
        if key.name in visited:
            return []
        visited = visited | {key.name}
        if key.link:
            linked = self.keywords.get(key.link)
            if linked:
                return self._run_keyword_candidates(linked, words, visited)
        for decomposition in key.decompositions:
            captures = self._match(decomposition.pattern, words)
            if captures is None:
                continue
            rules = decomposition.reassemblies
            if not rules:
                continue
            start = decomposition.cursor % len(rules)
            decomposition.cursor += 1
            candidates: list[str] = []
            for offset in range(len(rules)):
                rule = rules[(start + offset) % len(rules)]
                if len(rule) == 1 and isinstance(rule[0], str) and rule[0].startswith("="):
                    linked = self.keywords.get(rule[0][1:].upper())
                    if linked:
                        candidates.extend(self._run_keyword_candidates(linked, words, visited))
                    continue
                if rule and rule[0] == "NEWKEY":
                    continue
                if rule and rule[0] == "PRE":
                    if len(rule) < 3 or not isinstance(rule[1], list) or not isinstance(rule[2], list):
                        raise ValueError("Malformed PRE reassembly rule")
                    prepared = self._expand_reassembly(rule[1], captures)
                    link_form = rule[2]
                    if prepared and link_form and str(link_form[0]).startswith("="):
                        linked = self.keywords.get(str(link_form[0])[1:].upper())
                        if linked:
                            candidates.extend(self._run_keyword_candidates(
                                linked, re.findall(r"[A-Z']+|[0-9]+", prepared.upper()), visited))
                    continue
                answer = self._expand_reassembly(rule, captures)
                if answer:
                    candidates.append(answer)
            if candidates:
                return list(dict.fromkeys(candidates))
        return []

    def _record_memory(self, words: list[str]) -> None:
        if not self.memory_rule:
            return
        forms = [form for form in self.memory_rule[2:]
                 if isinstance(form, list) and "=" in form]
        if not forms:
            return
        start = self.memory_cursor % len(forms)
        for offset in range(len(forms)):
            form = forms[(start + offset) % len(forms)]
            split_at = form.index("=")
            captures = self._match(form[:split_at], words)
            if captures is None:
                continue
            answer = self._expand_reassembly(form[split_at + 1:], captures)
            if answer:
                self.memory_queue.append(answer)
                self.memory_cursor += 1
                return

    def response_candidates(self, text: str) -> list[str]:
        raw_words = re.findall(r"[A-Z']+|[0-9]+", text.upper())
        words = self._normalise(text)
        self._record_memory(words)
        for key in self._keyword_candidates(raw_words):
            candidates = self._run_keyword_candidates(key, words, set())
            if candidates:
                return candidates
        if self.memory_queue:
            return [self.memory_queue.popleft()]
        fallback = self.keywords.get("NONE")
        if fallback and fallback.decompositions:
            decomposition = fallback.decompositions[0]
            rules = decomposition.reassemblies
            if rules:
                start = decomposition.cursor % len(rules)
                decomposition.cursor += 1
                answers = [self._expand_reassembly(rules[(start+i) % len(rules)], [""])
                           for i in range(len(rules))]
                return list(dict.fromkeys(a for a in answers if a))
        return ["PLEASE GO ON."]

    def respond(self, text: str) -> str:
        return self.response_candidates(text)[0]
