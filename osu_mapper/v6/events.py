"""Exact absolute-time events, separate from the model's grid and padding.

Intervals are half-open [start_ms,end_ms). Release/onset at the same ms is legal.
Invalid source charts are rejected for training, never silently rounded or fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from osu_mapper.hybrid.beatmap import ManiaMap, Note
from .identity import digest


@dataclass(frozen=True, order=True)
class Event:
    start_ms: int
    lane: int
    end_ms: int
    kind: str
    event_id: str
    locked: bool = False

    def __post_init__(self):
        if any(type(x) is not int for x in (self.start_ms, self.end_ms, self.lane)):
            raise ValueError('event coordinates must be exact integer milliseconds/lane')
        if not 0 <= self.lane < 4 or self.start_ms < 0:
            raise ValueError('invalid lane or negative start')
        if self.kind not in ('tap', 'ln') or (self.kind == 'tap' and self.end_ms != self.start_ms) or (self.kind == 'ln' and self.end_ms <= self.start_ms):
            raise ValueError('invalid event interval/type')
        if not isinstance(self.event_id, str) or not self.event_id or type(self.locked) is not bool:
            raise ValueError('invalid event identity/lock')


@dataclass(frozen=True)
class Onset:
    start_ms: int
    lane_mask: int
    ln_mask: int
    events: tuple[Event, ...]


def validate(events: Iterable[Event]) -> tuple[Event, ...]:
    items = tuple(sorted(events))
    used: set[str] = set()
    last: dict[int, Event] = {}
    for event in items:
        if event.event_id in used:
            raise ValueError('duplicate event ID')
        used.add(event.event_id)
        prev = last.get(event.lane)
        if prev is not None and (event.start_ms == prev.start_ms or event.start_ms < prev.end_ms):
            raise ValueError('same-lane simultaneous/overlapping events')
        last[event.lane] = event
    return items


def from_notes(notes: Sequence[Note], *, identity: str, locked: bool = False) -> tuple[Event, ...]:
    # The IDs do not depend on order in the original file.
    return validate(Event(n.start, n.col, n.end, 'ln' if n.ln else 'tap',
                          digest(['v6-event-v1', identity, n.as_tuple()]), locked) for n in notes)


def to_notes(events: Iterable[Event]) -> list[Note]:
    return [Note(e.start_ms, e.lane, e.end_ms, e.kind == 'ln') for e in validate(events)]


def onset_groups(events: Iterable[Event]) -> tuple[Onset, ...]:
    from itertools import groupby
    result = []
    for time, group in groupby(validate(events), key=lambda e: e.start_ms):
        ev = tuple(group)
        result.append(Onset(time, sum(1 << e.lane for e in ev), sum(1 << e.lane for e in ev if e.kind == 'ln'), ev))
    return tuple(result)


@dataclass(frozen=True)
class Window:
    start_ms: int
    stop_ms: int
    onsets: tuple[Onset, ...]
    carry_in: tuple[Event, ...]
    carry_out: tuple[Event, ...]
    releases: tuple[Event, ...]
    eos: bool


def window(events: Iterable[Event], start_ms: int, stop_ms: int, *, song_end_ms: int) -> Window:
    """A half-open range; no duplicate onsets when stitched; carry keeps IDs/end/lock.

    EOS means end of the actual audio, not the last note or padded window.
    A release exactly at a boundary belongs to the boundary, not the preceding crop.
    """
    if any(type(v) is not int for v in (start_ms, stop_ms, song_end_ms)) or not 0 <= start_ms < stop_ms <= song_end_ms:
        raise ValueError('invalid window or physical song duration')
    ev = validate(events)
    if any(e.start_ms >= song_end_ms or e.end_ms > song_end_ms for e in ev):
        raise ValueError('event outside physical audio duration')
    return Window(start_ms, stop_ms, onset_groups(e for e in ev if start_ms <= e.start_ms < stop_ms),
                  tuple(e for e in ev if e.kind == 'ln' and e.start_ms < start_ms < e.end_ms),
                  tuple(e for e in ev if e.kind == 'ln' and e.start_ms < stop_ms < e.end_ms),
                  tuple(e for e in ev if e.kind == 'ln' and (start_ms <= e.end_ms < stop_ms or e.end_ms == stop_ms == song_end_ms)),
                  stop_ms == song_end_ms)


def occupancy_boundaries(events: Iterable[Event], *, reverse: bool = False) -> tuple[tuple[int, str, Event], ...]:
    """Directional traversal of the same absolute events.

    Forward at a shared boundary: release old LN, start new object. Reversing
    the traversal inverts those operations, without creating an invalid chart
    by swapping tap/LN times at a common boundary.
    """
    ev = validate(events)
    boundaries = [(e.start_ms, 'onset', e) for e in ev]
    boundaries += [(e.end_ms, 'release', e) for e in ev if e.kind == 'ln']
    return tuple(sorted(boundaries, key=lambda x: (x[0], x[1] != 'release', x[2].lane), reverse=reverse))


def replace_events(original: Iterable[Event], candidate: Iterable[Event]) -> tuple[Event, ...]:
    old, new = validate(original), validate(candidate)
    by_id = {e.event_id: e for e in new}
    for event in old:
        if event.locked and by_id.get(event.event_id) != event:
            raise ValueError('locked event was changed or removed')
    return new


def chart_roundtrip(chart: ManiaMap, *, identity: str) -> bool:
    return to_notes(from_notes(chart.notes, identity=identity)) == sorted(chart.notes)
