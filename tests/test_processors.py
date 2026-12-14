from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.text.base_text_aggregator import TextType

from vaani_pipecat.processors import DropInjector, PlaybackCapture, ReplyCapture, ReplyState


def words(*ws: str) -> list[TTSTextFrame]:
    return [TTSTextFrame(w, text_type=TextType.WORD) for w in ws]


def llm_reply(*chunks: str) -> list:
    return [LLMFullResponseStartFrame(), *[LLMTextFrame(c) for c in chunks], LLMFullResponseEndFrame()]


async def test_reply_cut_before_any_text_was_released():
    """No word timestamps: the drop lands in the first sentence, before its text is released."""
    state = ReplyState()
    await run_test(ReplyCapture(state), frames_to_send=llm_reply("Your order is delayed. ", "Arriving tomorrow."))
    assert state.cut_off() == ("Your order is delayed. Arriving tomorrow.", "")


async def test_reply_cut_partway_records_what_was_heard():
    state = ReplyState()
    await run_test(ReplyCapture(state), frames_to_send=llm_reply("Your order is delayed. ", "Arriving tomorrow."))
    played = [BotStartedSpeakingFrame(), SleepFrame(0.05), *words("Your", "order", "is", "delayed.")]
    await run_test(PlaybackCapture(state), frames_to_send=played)
    assert state.cut_off() == ("Your order is delayed. Arriving tomorrow.", "Your order is delayed.")


async def test_finished_reply_is_not_cut_off():
    state = ReplyState()
    await run_test(ReplyCapture(state), frames_to_send=llm_reply("Done."))
    played = [BotStartedSpeakingFrame(), SleepFrame(0.05), *words("Done."), SleepFrame(0.05), BotStoppedSpeakingFrame()]
    await run_test(PlaybackCapture(state), frames_to_send=played)
    assert state.cut_off() is None


async def test_interrupted_reply_is_not_resumed():
    """The caller cut the agent off on purpose; there is nothing to finish."""
    state = ReplyState()
    await run_test(ReplyCapture(state), frames_to_send=[*llm_reply("Your order"), SleepFrame(0.05), InterruptionFrame()])
    assert state.cut_off() is None


async def test_drop_fires_once_in_the_chosen_reply_after_enough_speech():
    drops = []

    async def drop():
        drops.append(True)

    injector = DropInjector(turn=2, after_ms=200, drop=drop)
    frames = [
        BotStartedSpeakingFrame(), SleepFrame(0.3), BotStoppedSpeakingFrame(),   # reply 1: untouched
        BotStartedSpeakingFrame(), SleepFrame(0.3),                              # reply 2: fires at 200 ms
        BotStoppedSpeakingFrame(), BotStartedSpeakingFrame(), SleepFrame(0.3),   # reply 3: untouched
    ]
    await run_test(injector, frames_to_send=frames)
    assert drops == [True]


async def test_drop_does_not_fire_if_the_reply_ends_first():
    drops = []

    async def drop():
        drops.append(True)

    injector = DropInjector(turn=1, after_ms=300, drop=drop)
    frames = [BotStartedSpeakingFrame(), SleepFrame(0.1), BotStoppedSpeakingFrame(), SleepFrame(0.4)]
    await run_test(injector, frames_to_send=frames)
    assert drops == []
