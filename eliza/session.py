"""ELIZA remains the conversation engine; its trained brain generates language."""
from eliza.core import ElizaScript
from memory.store import MemoryStore
from brain.prompt import eliza_trace


class ElizaSession:
    def __init__(self, script_path, memory_path="data/eliza_memory.sqlite3", checkpoint=None):
        self.engine = ElizaScript.from_file(script_path)
        self.memory = MemoryStore(memory_path)
        self.history = []
        self.brain = None
        if checkpoint:
            from brain.generator import NeuralBrain
            self.brain = NeuralBrain(checkpoint)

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
            return "CORRECTION STORED FOR FUTURE TRAINING"

        context = self._context(text)
        trace = eliza_trace(self.engine, text)
        script_response = self.engine.respond(text)
        answer = script_response
        if self.brain is not None:
            generated = self.brain.generate(context, trace, script_response,
                                            self.memory.corrections(limit=8))
            if generated:
                answer = generated
        self.history.append((text, answer))
        return answer
