"""One ELIZA turn pipeline: script candidates, memory context, neural ranking."""
from pathlib import Path
from eliza.core import ElizaScript
from memory.store import MemoryStore

class ElizaSession:
    def __init__(self, script_path, memory_path="data/eliza_memory.sqlite3", checkpoint=None):
        self.engine = ElizaScript.from_file(script_path)
        self.memory = MemoryStore(memory_path)
        self.history = []
        self.ranker = None
        if checkpoint:
            from brain.ranker import NeuralReranker
            self.ranker = NeuralReranker(checkpoint)

    def _context(self, current):
        lines = [f"USER: {u}\nELIZA: {a}" for u, a in self.history[-8:]]
        facts = self.memory.recall(current, limit=8)
        if facts:
            lines.append("REMEMBERED FACTS: " + "; ".join(
                f"{s} {p} {v}" for s, p, v in facts))
        lines.append("USER: " + current)
        return "\n".join(lines)

    def reply(self, user_text):
        text = user_text.strip()
        if not text:
            return "PLEASE SAY SOMETHING."
        if text.lower().startswith("/remember "):
            parts = [p.strip() for p in text[len("/remember "):].split("|", 2)]
            if len(parts) != 3 or not all(parts):
                return "Use: /remember subject | fact | value"
            self.memory.remember(*parts)
            return "I WILL KEEP THAT IN MIND."
        if text.lower().startswith("/recall"):
            facts = self.memory.recall(text[len("/recall"):].strip(), limit=20)
            if not facts:
                return "I DON'T HAVE A STORED FACT MATCHING THAT."
            return "I REMEMBER: " + "; ".join(
                f"{s} {p} {v}" for s, p, v in facts) + "."
        if text.lower().startswith("/correct "):
            parts = text[len("/correct "):].split("|", 1)
            if len(parts) != 2 or not all(p.strip() for p in parts):
                return "Use: /correct original message | preferred response"
            self.memory.correct(parts[0], parts[1])
            return "CORRECTION STORED FOR FUTURE TRAINING."

        candidates = self.engine.response_candidates(text)
        if self.ranker is not None:
            answer = self.ranker.choose(self._context(text), candidates)
        else:
            # Candidate generation already advanced the script's reassembly
            # cycle; use that same candidate list instead of generating twice.
            answer = candidates[0]
        self.history.append((text, answer))
        return answer
