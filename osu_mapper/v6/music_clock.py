"""Physical timebase, ordered metrical windows, and amplitude-preserving support.

No learned estimator or resampler is hidden here. Timing points are the supplied
red lines, not inferred BPM. Features are sample-domain reductions on the input
sample grid; caller owns decoding/resampling and its measured alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable
import numpy as np

from osu_mapper.hybrid.beatmap import RawTimingPoint
from .events import Event, validate


@dataclass(frozen=True)
class Phrase:
    start_ms: Fraction
    stop_ms: Fraction
    beat_ms: Fraction | None
    meter: int | None
    anchor_ms: Fraction | None
    # True if the window traverses exactly the requested number of complete bars.
    full: bool


def phrases(timing: Iterable[RawTimingPoint], duration_ms: int, *, bars: int = 2) -> tuple[Phrase,...]:
    if type(duration_ms) is not int or duration_ms <= 0 or type(bars) is not int or bars < 1:
        raise ValueError('invalid duration or bars')
    red = sorted([t for t in timing if t.uninherited],key=lambda t:t.time)
    if not red or any(not math.isfinite(t.time) or not math.isfinite(t.beat_len) or t.beat_len <= 0 or type(t.meter) is not int or t.meter < 1 for t in red):
        raise ValueError('valid red timing points required')
    anchors = [Fraction(str(t.time)) for t in red]
    if len(set(anchors)) != len(anchors):
        raise ValueError('ambiguous simultaneous red timing points')
    end=Fraction(duration_ms); out=[]
    if anchors[0] > 0:
        out.append(Phrase(Fraction(0), min(end,anchors[0]),None,None,None,False))
    for i,t in enumerate(red):
        a=anchors[i]; b=min(end,anchors[i+1]) if i+1<len(red) else end
        start=max(Fraction(0),a)
        if start>=b: continue
        beat=Fraction(str(t.beat_len)); span=beat*t.meter*bars
        # First boundary strictly after visible start, anchored to actual red point.
        j=(start-a)//span+1
        while start<b:
            stop=min(b,a+j*span)
            if stop<=start: raise ValueError('nonincreasing phrase boundary')
            out.append(Phrase(start,stop,beat,t.meter,a,(start-a)%span==0 and stop-start==span))
            start=stop; j+=1
    if not out or out[0].start_ms!=0 or out[-1].stop_ms!=end or any(x.stop_ms!=y.start_ms for x,y in zip(out,out[1:])):
        raise ValueError('physical audio domain was not covered exactly')
    return tuple(out)


def phrase_observations(events: Iterable[Event], phrase: Phrase) -> dict:
    """Measured geometry, not inferred piano/voice style or human quality labels."""
    ev=validate(events)
    starts=[e for e in ev if phrase.start_ms<=e.start_ms<phrase.stop_ms]
    by_time={e.start_ms for e in starts}
    span=float(phrase.stop_ms-phrase.start_ms)/1000
    if span<=0:raise ValueError('empty phrase')
    hold=[e for e in starts if e.kind=='ln']
    overlap=sum(max(Fraction(0),min(phrase.stop_ms,e.end_ms)-max(phrase.start_ms,e.start_ms)) for e in ev if e.kind=='ln')
    return {'note_count':len(starts),'onset_count':len(by_time),'nps':len(starts)/span,
            'ln_count':len(hold),'micro_ln_count':sum(e.end_ms-e.start_ms<=60 for e in hold),
            'simultaneous_extra_notes':len(starts)-len(by_time),
            'lane_occupancy_fraction':float(overlap/(4*(phrase.stop_ms-phrase.start_ms))),
            'meter_known':phrase.meter is not None,'human_style_known':False,'source_label_known':False}


def sample_support(wave: np.ndarray | None, sample_rate: int, *, start_ms: int, stop_ms: int, frame_ms: int = 1,
                   physical_samples: int) -> dict[str,np.ndarray]:
    """Absolute RMS by physical frame and distinct padding/source/partial masks.

    ``physical_samples`` is the actual duration of the song on this sample grid;
    an unavailable stem has wave=None, NOT a recording of silence. Partial end
    frames retain their observed RMS and a fractional coverage weight.
    """
    if any(type(x) is not int for x in (sample_rate,start_ms,stop_ms,frame_ms,physical_samples)) or sample_rate<1000 or start_ms<0 or stop_ms<=start_ms or frame_ms<=0 or physical_samples<0 or (stop_ms-start_ms)%frame_ms:
        raise ValueError('invalid sample/frame extent')
    if wave is not None:
        wave=np.asarray(wave,dtype=np.float64)
        if wave.ndim not in (1,2) or len(wave)!=physical_samples or not np.isfinite(wave).all() or (wave.ndim==2 and wave.shape[1]==0):
            raise ValueError('unaligned or invalid source samples')
    ticks=np.arange(start_ms,stop_ms+1,frame_ms,dtype=np.int64)
    # sample indices with t in [a,b), exact integer ceiling of a*sr/1000
    boundaries=(ticks*sample_rate+999)//1000
    lengths=boundaries[1:]-boundaries[:-1]
    observed=np.clip(physical_samples-boundaries[:-1],0,lengths)
    in_audio=observed>0
    known=in_audio & (wave is not None)
    rms=np.zeros(len(lengths),dtype=np.float64)
    if wave is not None:
        for i in np.flatnonzero(known):
            samples=wave[boundaries[i]:boundaries[i]+observed[i]]
            rms[i]=np.sqrt(np.mean(samples*samples))
    return {'start_ms':ticks[:-1],'audio_mask':in_audio,'source_mask':known,'coverage':observed/lengths,'rms':rms}
