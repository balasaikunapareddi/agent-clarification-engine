"""Workflow catalog: the explicit space of possible interpretations.

A workflow is one combination of dimension values. The default catalog is an
insurance-update desk with three binary dimensions, i.e. 2 x 2 x 2 = 8
workflows. Nothing here is learned or guessed: the catalog is the contract.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

DIMENSIONS: dict[str, tuple[str, ...]] = {
    "subject": ("self", "dependent"),
    "action": ("add", "replace"),
    "coverage": ("primary", "secondary"),
}

QUESTIONS: dict[str, str] = {
    "subject": "Is this insurance update for yourself or for a dependent?",
    "action": "Are you adding new coverage, or replacing existing coverage?",
    "coverage": "Is this primary or secondary coverage?",
}

# Fields that must never be collected while the workflow is still ambiguous.
# They belong to the downstream workflow, after routing, not to clarification.
SENSITIVE_FIELDS = ("member_id", "ssn", "date_of_birth", "policy_number")


@dataclass(frozen=True)
class Workflow:
    workflow_id: str
    values: dict[str, str] = field(hash=False)

    def consistent_with(self, facts: dict[str, str]) -> bool:
        return all(self.values.get(k) == v for k, v in facts.items())

    @property
    def label(self) -> str:
        v = self.values
        return f"{v['action'].title()} {v['coverage']} coverage for {v['subject']}"


def default_catalog() -> list[Workflow]:
    workflows = []
    for subject, action, coverage in itertools.product(
        DIMENSIONS["subject"], DIMENSIONS["action"], DIMENSIONS["coverage"]
    ):
        wid = f"{subject}-{action}-{coverage}"
        workflows.append(
            Workflow(wid, {"subject": subject, "action": action, "coverage": coverage})
        )
    return workflows


def indistinguishable_catalog() -> list[Workflow]:
    """Default catalog plus a legacy duplicate that no question can separate.

    ``dependent-replace-primary`` exists twice (current + legacy intake code)
    with identical dimension values. Clarification can never distinguish them,
    so the only honest outcome is escalation, never a guessed handoff.
    """
    catalog = default_catalog()
    catalog.append(
        Workflow(
            "dependent-replace-primary-legacy",
            {"subject": "dependent", "action": "replace", "coverage": "primary"},
        )
    )
    return catalog
