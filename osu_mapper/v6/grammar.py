"""Physical decoder masks: independent of network confidence and difficulty."""
from __future__ import annotations

import numpy as np
from .events import Event, validate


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

    def occupancy(self, events):
        """For each ms, lanes blocked by existing onsets and active holds."""
        delta=np.zeros((self.grid.size+1,4),dtype=np.int32)
        for e in self._checked(events):
            end=e.end_ms if e.kind=="ln" else e.start_ms+1
            delta[e.start_ms,e.lane]+=1;delta[end,e.lane]-=1
        return np.cumsum(delta[:-1],axis=0).reshape(*self.grid.shape,4)>0

    def onset(self, events, *, after_ms: int=-1,start_ms: int=0,stop_ms: int|None=None):
        """Legal available frame/sub-ms map after previous complete onset group."""
        stop_ms=self.end if stop_ms is None else stop_ms
        if any(type(n) is not int for n in (after_ms,start_ms,stop_ms)) or not 0<=start_ms<stop_ms<=self.end or after_ms< -1:
            raise ValueError("invalid generation window/history")
        busy=self.occupancy(events)
        allowed=(self.grid>after_ms)&(self.grid>=start_ms)&(self.grid<stop_ms)&(~busy.all(axis=-1))
        return allowed.any(-1),allowed

    def masks(self, events, time_ms: int) -> np.ndarray:
        if type(time_ms) is not int or not 0<=time_ms<self.end:raise ValueError("invalid onset")
        busy=self.occupancy(events).reshape(-1,4)[time_ms]
        occupied=sum(1<<l for l in range(4) if busy[l])
        return np.array([not bool(m&occupied) for m in range(1,16)],dtype=bool)

    def release(self, events, onset_ms: int, lane: int):
        """Legal end times for a new LN; can end exactly at next existing onset."""
        if type(onset_ms) is not int or type(lane) is not int or not 0<=onset_ms<self.end or not 0<=lane<4:
            raise ValueError("invalid onset/lane")
        ev=self._checked(events)
        if self.occupancy(ev).reshape(-1,4)[onset_ms,lane]:
            raise ValueError("LN onset collides with existing event")
        bound=min((e.start_ms for e in ev if e.lane==lane and e.start_ms>onset_ms),default=self.end)
        allowed=(self.grid>onset_ms)&(self.grid<=bound)&(self.grid<self.end)
        return allowed.any(-1),allowed,bound==self.end
