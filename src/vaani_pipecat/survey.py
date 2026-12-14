"""A structured interview: fixed questions, asked in order, answered in any order.

Callers rarely follow the script. Asked where they live, someone says "Kisangani,
it's me, my wife and three kids, two of them babies", which answers the next two
questions as well. The questionnaire is therefore state, not a script: every
caller turn can fill in any open question, and the next question is always the
first one still open whose condition holds.

What to ask next is decided here, in plain code, so it can be tested and stays
the same from call to call. The LLM only words the turn around it.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

YES_NO = ("yes", "no", "unsure")


class Status(StrEnum):
    OPEN = "open"
    ANSWERED = "answered"
    DECLINED = "declined"


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    kind: str  # "yes_no", "number" or "text"
    ask_if: Callable[[dict], bool] | None = None

    def parse(self, value) -> str | int | None:
        """Normalise an extracted value; None if it is not a valid answer."""
        if self.kind == "yes_no":
            v = str(value).strip().lower()
            return v if v in YES_NO else None
        if self.kind == "number":
            try:
                n = int(float(str(value).strip()))
            except ValueError:
                return None
            return n if n >= 0 else None
        text = str(value).strip()
        return text or None


@dataclass
class Questionnaire:
    questions: list[Question]
    status: dict[str, Status] = field(default_factory=dict)
    answers: dict[str, str | int] = field(default_factory=dict)
    # Questions answered before they were due, in the order it happened.
    answered_ahead: list[str] = field(default_factory=list)
    asked: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for q in self.questions:
            self.status.setdefault(q.id, Status.OPEN)

    def by_id(self, qid: str) -> Question | None:
        return next((q for q in self.questions if q.id == qid), None)

    def applies(self, q: Question) -> bool:
        return q.ask_if is None or q.ask_if(self.answers)

    @property
    def consent_refused(self) -> bool:
        return self.answers.get("consent") == "no" or self.status.get("consent") == Status.DECLINED

    def next_question(self) -> Question | None:
        if self.consent_refused:
            return None
        return next((q for q in self.questions if self.status[q.id] == Status.OPEN and self.applies(q)), None)

    @property
    def complete(self) -> bool:
        return self.next_question() is None

    def mark_asked(self, qid: str) -> None:
        self.asked[qid] = self.asked.get(qid, 0) + 1

    def apply(self, answers: dict, declined: list) -> list[str]:
        """Record what the caller said; returns the ids that changed.

        Corrections are allowed: a later answer to the same question replaces the
        earlier one. Values that do not fit the question's type are ignored rather
        than stored half-right.
        """
        due = self.next_question()
        changed = []
        for qid, raw in (answers or {}).items():
            q = self.by_id(qid)
            value = q.parse(raw) if q else None
            if value is None:
                continue
            if self.answers.get(qid) != value or self.status[qid] != Status.ANSWERED:
                if due is not None and qid != due.id and self.status[qid] == Status.OPEN:
                    self.answered_ahead.append(qid)
                self.answers[qid] = value
                self.status[qid] = Status.ANSWERED
                changed.append(qid)
        for qid in declined or []:
            if self.by_id(qid) and self.status[qid] == Status.OPEN:
                self.status[qid] = Status.DECLINED
                changed.append(qid)
        return changed

    def to_dict(self) -> dict:
        return {
            "answers": self.answers,
            "status": {k: str(v) for k, v in self.status.items()},
            "answered_ahead": self.answered_ahead,
            "asked": self.asked,
            "complete": self.complete,
            "consent_refused": self.consent_refused,
        }


def clinic_access_survey() -> Questionnaire:
    """A short, fictional health-access survey."""
    return Questionnaire([
        Question("consent", "Is it okay if I ask you a few questions?", "yes_no"),
        Question("town", "Which town or village do you live in?", "text"),
        Question("household_size", "How many people live in your household, including you?", "number"),
        Question("children_under_5", "Are there any children under five in your household?", "yes_no"),
        Question("child_vaccination", "Have the children under five had all their routine vaccinations?", "yes_no",
                 ask_if=lambda a: a.get("children_under_5") == "yes"),
        Question("clinic_travel_time", "How long does it take you to get to the nearest health clinic?", "text"),
        Question("clinic_barrier", "What, if anything, makes it hard for you to go to the clinic?", "text"),
    ])
