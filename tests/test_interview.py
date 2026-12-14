from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

from vaani_pipecat.interview import (
    InterviewDirector,
    QuestionAppender,
    asked_verbatim,
    interview_instruction,
    last_exchange,
)
from vaani_pipecat.survey import clinic_access_survey


def context(*messages):
    return LLMContextFrame(context=LLMContext([{"role": r, "content": t} for r, t in messages]))


async def test_answers_ahead_skip_questions_and_set_the_next_one():
    survey = clinic_access_survey()
    survey.apply({"consent": "yes"}, [])
    calls = []

    async def extract(_survey, agent_said, caller_said):
        calls.append((agent_said, caller_said))
        return {"town": "Kisangani", "household_size": 5, "children_under_5": "yes"}, []

    director = InterviewDirector(survey, extract, "You are Aria.")
    down, _ = await run_test(
        director,
        frames_to_send=[context(("assistant", "Which town or village do you live in?"),
                                ("user", "Kisangani, me, my wife and three kids, two are babies."))],
        expected_down_frames=[LLMUpdateSettingsFrame, LLMContextFrame],
    )
    assert calls == [("Which town or village do you live in?", "Kisangani, me, my wife and three kids, two are babies.")]
    assert director.due.id == "child_vaccination"
    instruction = down[0].delta.system_instruction
    assert '"Have the children under five had all their routine vaccinations?"' in instruction
    assert "do not ask it" in instruction


async def test_call_events_are_not_treated_as_answers():
    survey = clinic_access_survey()
    calls = []

    async def extract(*args):
        calls.append(args)
        return {}, []

    await run_test(InterviewDirector(survey, extract, "base"),
                   frames_to_send=[context(("user", "[Call event, not spoken by the caller: the line dropped.]"))])
    assert calls == []


async def test_failed_extraction_still_lets_the_turn_through():
    async def extract(*_):
        raise RuntimeError("provider down")

    await run_test(InterviewDirector(clinic_access_survey(), extract, "base"),
                   frames_to_send=[context(("user", "yes"))],
                   expected_down_frames=[LLMUpdateSettingsFrame, LLMContextFrame])


def test_instruction_asks_for_no_question_when_the_interview_is_over():
    s = clinic_access_survey()
    s.apply({"consent": "no"}, [])
    assert "The interview is over" in interview_instruction("base", s)


def test_last_exchange_joins_caller_turns_since_the_agent_spoke():
    msgs = [{"role": "assistant", "content": "Which town?"}, {"role": "user", "content": "Goma."},
            {"role": "user", "content": "Five of us."}]
    assert last_exchange(msgs) == ("Which town?", "Goma. Five of us.")


def test_verbatim_check():
    q = clinic_access_survey().by_id("household_size")
    assert asked_verbatim("Thanks. How many people live in your household, including you?", q)
    assert not asked_verbatim("And how many are in your house?", q)


CLOSING, DECLINED = "Thank you, goodbye.", "No problem, goodbye."


async def _noop_extract(*_):
    return {}, []


async def test_appender_ends_the_reply_with_the_question_word_for_word():
    survey = clinic_access_survey()
    survey.apply({"consent": "yes"}, [])
    director = InterviewDirector(survey, _noop_extract, "base")
    director.due = survey.next_question()
    down, _ = await run_test(
        QuestionAppender(director, CLOSING, DECLINED),
        frames_to_send=[LLMFullResponseStartFrame(), LLMTextFrame("Thank you."), LLMFullResponseEndFrame()],
    )
    texts = [f.text for f in down if isinstance(f, LLMTextFrame)]
    assert texts == ["Thank you.", " Which town or village do you live in?"]
    assert isinstance(down[-1], LLMFullResponseEndFrame)


async def test_appender_adds_nothing_to_an_interrupted_reply():
    survey = clinic_access_survey()
    director = InterviewDirector(survey, _noop_extract, "base")
    director.due = survey.next_question()
    down, _ = await run_test(
        QuestionAppender(director, CLOSING, DECLINED),
        frames_to_send=[LLMFullResponseStartFrame(), LLMTextFrame("Thank"), SleepFrame(0.05), InterruptionFrame(),
                        SleepFrame(0.05), LLMFullResponseEndFrame()],
    )
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Thank"]


async def test_appender_does_not_repeat_a_question_the_model_asked():
    survey = clinic_access_survey()
    survey.apply({"consent": "yes"}, [])
    director = InterviewDirector(survey, _noop_extract, "base")
    director.due = survey.next_question()
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Thanks. Which town or "), LLMTextFrame("village do you live in?"),
              LLMFullResponseEndFrame()]
    down, _ = await run_test(QuestionAppender(director, CLOSING, DECLINED), frames_to_send=frames)
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Thanks. Which town or ", "village do you live in?"]


async def test_appender_closes_a_declined_interview():
    survey = clinic_access_survey()
    survey.apply({"consent": "no"}, [])
    director = InterviewDirector(survey, _noop_extract, "base")
    director.due = None
    frames = [LLMFullResponseStartFrame(), LLMTextFrame("Understood."), LLMFullResponseEndFrame()]
    down, _ = await run_test(QuestionAppender(director, CLOSING, DECLINED), frames_to_send=frames)
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["Understood.", " " + DECLINED]
