"""Physical decoder masks: independent of network confidence and difficulty."""
from __future__ import annotations

from bisect import bisect_left,bisect_right
import numpy as np
from .events import Event, validate


class GrammarState:
    """Validated lane intervals and incrementally maintained occupancy.

    State is bound to one PhysicalGrammar. A group is added atomically; fixed
    future events are present from initialization, including locked notes.
    """
    def __init__(self,grammar,events):
        self.grammar=grammar
        self._busy=np.zeros((grammar.grid.size,4),dtype=bool)
        self._starts=[[] for _ in range(4)]
        self._ids=set()
        self.append(events)

    def append(self,events):
        ev=self.grammar._checked(events)
        for e in ev:
            end=e.end_ms if e.kind=='ln' else e.start_ms+1
            if e.event_id in self._ids or self._busy[e.start_ms:end,e.lane].any():
                raise ValueError("incremental event collides or reuses ID")
        # No write until every new event has been validated.
        for e in ev:
            end=e.end_ms if e.kind=='ln' else e.start_ms+1
            self._busy[e.start_ms:end,e.lane]=True
            self._starts[e.lane].insert(bisect_left(self._starts[e.lane],e.start_ms),e.start_ms)
            self._ids.add(e.event_id)


class PhysicalGrammar:
    def __init__(self, song_end_ms: int, frame_ms: int=10):
        if type(song_end_ms) is not int or type(frame_ms) is not int or min(song_end_ms,frame_ms)<1:
            raise ValueError("positive integer physical duration/frame size required")
        self.end=song_end_ms;self.frame_ms=frame_ms
        self.frames=(song_end_ms+frame_ms-1)//frame_ms
        self.grid=np.arange(self.frames*frame_ms,dtype=np.int64).reshape(self.frames,frame_ms)

    def _checked(self, events):
        ev=validate(events)
        if any(e.start_ms>=self.end or e.end_ms>self.end for e in ev):
            raise ValueError("event beyond physical duration")
        return ev

    def prepare(self,events=()):
        return GrammarState(self,events)

    def _state(self,events):
        if isinstance(events,GrammarState):
            if events.grammar is not self:raise ValueError("grammar state belongs to another clock")
            return events
        return self.prepare(events)

    def _grid(self,visible_frames):
        if visible_frames is None:return self.grid
        f=np.asarray(visible_frames)
        if f.ndim!=1 or f.dtype.kind not in 'iu' or (f<0).any() or (f>=self.frames).any() or (np.diff(f.astype(np.int64))<=0).any():
            raise ValueError("invalid visible absolute coarse frames")
        return self.grid[f]

    def occupancy(self, events):
        return self._state(events)._busy.reshape(*self.grid.shape,4).copy()

    def onset(self, events, *, after_ms:int=-1,start_ms:int=0,stop_ms:int|None=None,visible_frames=None):
        """Legal available frame/sub-ms map after previous complete onset group."""
        stop_ms=self.end if stop_ms is None else stop_ms
        if any(type(n) is not int for n in (after_ms,start_ms,stop_ms)) or not 0<=start_ms<stop_ms<=self.end or after_ms< -1:
            raise ValueError("invalid generation window/history")
        state=self._state(events);grid=self._grid(visible_frames)
        busy=state._busy[grid] if visible_frames is not None else state._busy.reshape(*grid.shape,4)
        allowed=(grid>after_ms)&(grid>=start_ms)&(grid<stop_ms)&(~busy.all(axis=-1))
        return allowed.any(-1),allowed

    def masks(self, events, time_ms: int) -> np.ndarray:
        if type(time_ms) is not int or not 0<=time_ms<self.end:raise ValueError("invalid onset")
        busy=self._state(events)._busy[time_ms]
        occupied=sum(1<<l for l in range(4) if busy[l])
        return np.array([not bool(m&occupied) for m in range(1,16)],dtype=bool)

    def release(self, events, onset_ms: int, lane: int, *, visible_frames=None):
        """Legal LN ends, including release exactly at a fixed future onset."""
        if type(onset_ms) is not int or type(lane) is not int or not 0<=onset_ms<self.end or not 0<=lane<4:
            raise ValueError("invalid onset/lane")
        state=self._state(events)
        if state._busy[onset_ms,lane]:raise ValueError("LN onset collides with existing event")
        starts=state._starts[lane];i=bisect_right(starts,onset_ms)
        bound=starts[i] if i<len(starts) else self.end
        grid=self._grid(visible_frames)
        allowed=(grid>onset_ms)&(grid<=bound)&(grid<self.end)
        return allowed.any(-1),allowed,bound==self.end
