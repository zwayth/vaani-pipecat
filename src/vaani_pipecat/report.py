"""Latency and reliability report across all logged calls.

    uv run python -m vaani_pipecat.report [log_dir]
"""

import json
import statistics
import sys
from pathlib import Path

from .config import settings
from .metrics import percentile

EVENTS = ["interruption", "false_endpoint", "silence", "drop", "resume", "error"]


def build(log_dir: Path) -> str:
    rows = []
    for path in sorted((log_dir / "calls").glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    turns = [r for r in rows if r["event"] == "turn"]
    if not turns:
        return f"no turns logged under {log_dir / 'calls'}"

    calls = len({r["session"] for r in rows})
    total = [r["voice_to_voice_ms"] for r in turns]
    lines = [
        f"{calls} calls, {len(turns)} caller turns",
        "",
        f"voice-to-voice (server)  p50 {percentile(total, 50):.0f} ms   p95 {percentile(total, 95):.0f} ms   max {max(total)} ms",
        "",
        f"{'stage':<22}{'median':>8}{'p95':>8}{'max':>8}   ms",
    ]
    stages: dict[str, list[int]] = {}
    for r in turns:
        for name, ms in r["stages_ms"].items():
            stages.setdefault(name, []).append(ms)
    for name, values in stages.items():
        lines.append(f"{name:<22}{statistics.median(values):>8.0f}{percentile(values, 95):>8.0f}{max(values):>8}")

    stops = [r["stop_ms"] for r in rows if r["event"] == "interruption" and r.get("stop_ms") is not None]
    lines += ["", "events: " + ", ".join(f"{e} {sum(r['event'] == e for r in rows)}" for e in EVENTS)]
    if stops:
        lines.append(f"agent audio stopped after interruption: median {statistics.median(stops):.0f} ms")
    return "\n".join(lines)


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else settings.log_dir))
