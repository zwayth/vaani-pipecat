"""Runs a structured interview inside the pipeline.

The director sits between the user turn aggregator and the LLM. When a caller
turn ends:

  1. a small, separate LLM call extracts answers to *any* open question from
     what the caller just said (survey.Questionnaire.apply keeps them honest),
  2. plain code picks the next question,
  3. the LLM is told to reply with only a short neutral acknowledgement (or a
     brief answer if the caller asked something), and
  4. QuestionAppender, after the LLM, adds the next question to the reply word
     for word.

The LLM never writes question text. An early version let it, with the question
in its instructions "to be asked exactly as written", and it sometimes asked a
question that had already been answered. For a survey that is also a neutrality
problem: a reworded question can lead the answer. Code-owned question text makes
"asked as written" true by construction, and the verbatim check in the call log
confirms it.

Extraction runs before the reply, so it adds its time to every turn (about
200 ms with a fast model). Running it in parallel with the reply would hide
that, but then the reply would be one turn behind what the caller just said.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import LLMSettings

from .survey import Question, Questionnaire

CALL_EVENT_PREFIX = "[Call event"

Extractor = Callable[[Questionnaire, str, str], Awaitable[tuple[dict, list]]]

EXTRACT_PROMPT = """You extract survey answers from one turn of a phone interview. Reply with JSON only:
{"answers": {"<question_id>": <value>}, "declined": ["<question_id>"]}
Include a question only if the caller's words clearly answer it, whichever question was just asked.
Value types: yes_no -> "yes" | "no" | "unsure"; number -> integer; text -> short phrase in the caller's words.
"declined" lists questions the caller refused to answer.
Callers often answer later questions early, in passing: include those too. Do not guess."""


def _text(message) -> str:
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", "")
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _role(message) -> str | None:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def last_exchange(messages: list) -> tuple[str, str]:
    """(what the agent last said, what the caller said since)."""
    caller: list[str] = []
    for m in reversed(messages):
        role = _role(m)
        if role == "assistant":
            return _text(m), " ".join(reversed(caller)).strip()
        if role == "user":
            caller.append(_text(m))
    return "", " ".join(reversed(caller)).strip()


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("\u2019", "").replace("'", "")).split())


def asked_verbatim(spoken: str, question: Question) -> bool:
    """Whether the agent's turn contains the question as written (ignoring case and punctuation)."""
    return _words(question.text) in _words(spoken)


def interview_instruction(base: str, survey: Questionnaire) -> str:
    answered = [f"- {q.text} -> {survey.answers[q.id]}" for q in survey.questions if q.id in survey.answers]
    state = "Answers so far:\n" + ("\n".join(answered) if answered else "- none yet")
    nxt = survey.next_question()
    if nxt is None:
        task = ("The interview is over. A thank-you and goodbye is added to your reply automatically. Reply with only "
                "a short neutral acknowledgement of what the caller just said (at most six words). Ask nothing.")
    else:
        task = (f'The next question is: "{nxt.text}" It is added to your reply automatically, word for word, '
                "so do not ask it or any other question yourself. Reply with only a short neutral acknowledgement "
                "of what the caller just said (at most six words), or, if they asked something, a one-sentence answer.")
    return f"{base}\n\n{state}\n\n{task}"


class InterviewDirector(FrameProcessor):
    def __init__(self, survey: Questionnaire, extract: Extractor, base_prompt: str,
                 on_update: Callable[[list[str], float | None], Awaitable[None]] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.survey = survey
        self._extract = extract
        self._base = base_prompt
        self._on_update = on_update
        # The question the current reply is meant to ask, if any.
        self.due: Question | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._update(frame)
        await self.push_frame(frame, direction)

    async def _update(self, frame: LLMContextFrame):
        agent_said, caller_said = last_exchange(frame.context.get_messages())
        changed, took_ms = [], None
        if caller_said and not caller_said.startswith(CALL_EVENT_PREFIX):
            start = time.monotonic()
            try:
                answers, declined = await asyncio.wait_for(self._extract(self.survey, agent_said, caller_said), timeout=3)
                changed = self.survey.apply(answers, declined)
            except Exception as e:  # a failed extraction must not stall the call
                logger.warning(f"answer extraction failed: {e!r}")
            took_ms = round((time.monotonic() - start) * 1000)
        if self._on_update:
            await self._on_update(changed, took_ms)

        self.due = self.survey.next_question()
        if self.due:
            self.survey.mark_asked(self.due.id)
        instruction = interview_instruction(self._base, self.survey)
        await self.push_frame(LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=instruction)))


class QuestionAppender(FrameProcessor):
    """After the LLM: ends each reply with the next question, or the closing line, word for word.

    If the model asked the question itself anyway (it occasionally does), the
    question is not added a second time.
    """

    def __init__(self, director: InterviewDirector, closing: str, declined: str, **kwargs):
        super().__init__(**kwargs)
        self._director = director
        self._closing, self._declined = closing, declined
        self._tail: str | None = None
        self._said: list[str] = []

    def _next_tail(self) -> str | None:
        if self._director.due is not None:
            return self._director.due.text
        survey = self._director.survey
        if survey.consent_refused:
            return self._declined
        return self._closing if survey.complete else None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._tail, self._said = self._next_tail(), []
        elif isinstance(frame, LLMTextFrame):
            self._said.append(frame.text)
        elif isinstance(frame, InterruptionFrame):
            self._tail = None
        elif isinstance(frame, LLMFullResponseEndFrame) and self._tail is not None:
            if _words(self._tail) not in _words("".join(self._said)):
                await self.push_frame(LLMTextFrame(f" {self._tail}"))
            self._tail = None
        await self.push_frame(frame, direction)


def groq_extractor(api_key: str, model: str) -> Extractor:
    from groq import AsyncGroq

    client = AsyncGroq(api_key=api_key)

    async def extract(survey: Questionnaire, agent_said: str, caller_said: str) -> tuple[dict, list]:
        payload = {
            "questions": [{"id": q.id, "type": q.kind, "text": q.text} for q in survey.questions],
            "already_answered": survey.answers,
            "agent_just_said": agent_said,
            "caller_said": caller_said,
        }
        reply = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": json.dumps(payload)}],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=300,
            **({"reasoning_effort": "none"} if model.startswith("qwen") else {}),
        )
        data = json.loads(reply.choices[0].message.content or "{}")
        answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        declined = data.get("declined") if isinstance(data.get("declined"), list) else []
        return answers, declined

    return extract
