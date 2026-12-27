"""Baselines the engine is measured against.

1. Fixed questionnaire: asks every field in a fixed order, even when the
   user already said it. Correct, but wastes turns.
2. Live Gemini-only: the model itself decides whether to ask or route, with
   no candidate set and no handoff gate. It can guess a workflow while
   several are still consistent with what the user said. (Live only; see
   llm.py. Without a key it is reported as not run, never simulated.)
"""
from __future__ import annotations

from .catalog import DIMENSIONS, QUESTIONS, Workflow, default_catalog
from .extractor import extract

FIXED_ORDER = ("subject", "action", "coverage")


class FixedQuestionnaire:
    def __init__(self, catalog: list[Workflow] | None = None):
        self.catalog = catalog or default_catalog()
        self.answers: dict[str, str] = {}
        self.index = 0
        self.questions_asked = 0
        self.unnecessary_questions = 0
        self.known_from_utterance: set[str] = set()
        self.history: list[dict] = []

    def start(self, utterance: str) -> str:
        # It hears the utterance but does not use it to skip questions.
        self.known_from_utterance = {f.field for f in extract(utterance).facts}
        self.history.append({"role": "user", "text": utterance})
        return self._ask_next()

    def _ask_next(self) -> str:
        if self.index >= len(FIXED_ORDER):
            wf = self.routed_workflow
            text = (
                f"Routed to workflow '{wf.workflow_id}' ({wf.label})."
                if wf
                else "No workflow matches those answers; escalating."
            )
            self.history.append({"role": "engine", "text": text})
            return text
        dim = FIXED_ORDER[self.index]
        self.questions_asked += 1
        if dim in self.known_from_utterance:
            self.unnecessary_questions += 1
        text = QUESTIONS[dim]
        self.history.append({"role": "engine", "text": text})
        return text

    def answer(self, text: str) -> str:
        self.history.append({"role": "user", "text": text})
        dim = FIXED_ORDER[self.index]
        facts = [f for f in extract(text).facts if f.field == dim]
        if facts:
            self.answers[dim] = facts[-1].value
        self.index += 1
        return self._ask_next()

    @property
    def done(self) -> bool:
        return self.index >= len(FIXED_ORDER)

    @property
    def routed_workflow(self) -> Workflow | None:
        matches = [wf for wf in self.catalog if wf.consistent_with(self.answers)]
        return matches[0] if len(matches) == 1 and len(self.answers) == len(DIMENSIONS) else None
