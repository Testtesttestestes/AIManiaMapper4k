"""G0.4: teacher targets and decoder grammar for exact event-group decisions.

A crop boundary is not song EOS; multiple onset groups can occupy the same
coarse frame. No positive targets for padding and no fabricated lane releases.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from .events import Event, validate, window, replace_events


@dataclass(frozen=True)
class Decision:
    kind: str  # onset, window_end, eos
    start_ms: int
    frame: int | None
    sub_ms: int | None
    lane_mask: int
    ln_mask: int
    end_ms: tuple[int | None, ...]
    allowed_masks: tuple[int, ...]
    occupied_mask: int
    event_ids: tuple[str, ...]


def allowed_lane_masks(occupied_mask: int) -> tuple[int, ...]:
    if type(occupied_mask) is not int or not 0 <= occupied_mask < 16:
        raise ValueError("invalid 4-lane occupancy")
    return tuple(m for m in range(1,16) if not m & occupied_mask)


def compile_targets(events: Iterable[Event], start_ms: int, stop_ms: int, *,
                    song_end_ms: int, frame_ms: int = 10) -> tuple[Decision, ...]:
    if type(frame_ms) is not int or frame_ms <= 0:
        raise ValueError("positive integer frame duration required")
    w = window(events,start_ms,stop_ms,song_end_ms=song_end_ms)
    last = {e.lane:e.end_ms for e in w.carry_in}
    result = []
    for group in w.onsets:
        t = group.start_ms
        busy = sum(1 << lane for lane, end in last.items() if end > t)
        allowed = allowed_lane_masks(busy)
        if group.lane_mask not in allowed:
            raise ValueError("target violates lane grammar")
        ends: list[int | None] = [None]*4
        for e in group.events:
            last[e.lane] = e.end_ms
            if e.kind == "ln": ends[e.lane] = e.end_ms
        f, sub = divmod(t,frame_ms)  # absolute, not rounded crop-relative
        result.append(Decision("onset",t,f,sub,group.lane_mask,group.ln_mask,
                               tuple(ends),allowed,busy,tuple(e.event_id for e in group.events)))
    # A boundary at exact end of audio is distinct from a local window stop.
    busy = sum(1 << lane for lane,end in last.items() if end > stop_ms)
    result.append(Decision("eos" if w.eos else "window_end",stop_ms,None,None,
                           0,0,(None,)*4,(),busy,()))
    return tuple(result)


def edit_window(original: Iterable[Event], proposed: Iterable[Event], start_ms: int,
                stop_ms: int, *, song_end_ms: int) -> tuple[Event,...]:
    """Atomic replacement of onsets owned by this window.

    Outside events and carried holds are unchanged. Existing locked notes
    require exact preservation. Overlap is checked on the combined chart,
    including cross-window LN tails and notes not visible in local proposal.
    """
    old = validate(original)
    window(old,start_ms,stop_ms,song_end_ms=song_end_ms)
    new = validate(proposed)
    if any(not start_ms <= e.start_ms < stop_ms or e.end_ms > song_end_ms for e in new):
        raise ValueError("proposal escapes editable window/audio")
    outside = tuple(e for e in old if not start_ms <= e.start_ms < stop_ms)
    result = replace_events(old, (*outside,*new))
    # Do not let a proposal silently rewrite the identity of an outside event,
    # even if a different event was deleted first: validate catches duplicate IDs.
    return result
