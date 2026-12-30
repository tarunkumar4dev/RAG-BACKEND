"""In-memory stand-in for the test generator's POST /save and GET /test/{id} (the questions of a saved test)."""
import copy
import uuid

from agent.tools import real_paper as RP


class Saved:
    def __init__(self):
        self.rows: dict[str, list] = {}
        self.writes = 0
        self.down = False          # /save fails
        self.unreadable = False    # GET /test fails

    def save(self, jwt, test_id, questions, env=None):
        assert jwt, "saving runs as the teacher"
        if self.down:
            return {"status": "error"}
        self.writes += 1
        self.rows[str(test_id)] = [{**copy.deepcopy(q), "id": str(q.get("id") or uuid.uuid4())} for q in questions]
        return {"status": "ok"}

    def read(self, jwt, test_id, env=None):
        return None if self.unreadable else copy.deepcopy(self.rows.get(str(test_id), []))

    def install(self, monkeypatch) -> "Saved":
        monkeypatch.setattr(RP, "save_questions", self.save)
        monkeypatch.setattr(RP, "saved_questions", self.read)
        return self
