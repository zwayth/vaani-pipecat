"""What the agent does when the caller goes quiet.

Pipecat's user idle controller decides *when* the caller has been silent (it
only counts silence after the agent has finished speaking, and never during a
caller's turn). This policy decides *what to do about it*: nudge a limited
number of times, then end the call politely. Any speech from the caller resets it.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SilenceAction:
    kind: str  # "nudge" or "hang_up"
    text: str
    count: int


class SilencePolicy:
    def __init__(self, nudges: list[str], goodbye: str, max_nudges: int):
        if max_nudges > len(nudges):
            raise ValueError("need a nudge line for every allowed nudge")
        self._nudges = nudges
        self._goodbye = goodbye
        self._max = max_nudges
        self._count = 0

    @property
    def nudges_sent(self) -> int:
        return self._count

    def on_silence(self) -> SilenceAction:
        if self._count < self._max:
            text = self._nudges[self._count]
            self._count += 1
            return SilenceAction("nudge", text, self._count)
        self._count += 1
        return SilenceAction("hang_up", self._goodbye, self._count)

    def on_caller_spoke(self) -> None:
        self._count = 0
