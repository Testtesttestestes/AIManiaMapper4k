"""Physical, channel-preserving resampling for the V6 feature grid.

The source duration is retained as an exact rational; rounding to output
samples is explicit. No pitch/rate augmentation or gain normalization here.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class AlignedWave:
    samples: np.ndarray
    sample_rate: int
    source_duration: Fraction

    @property
    def grid_duration(self) -> Fraction:
        return Fraction(len(self.samples), self.sample_rate)

    @property
    def physical_end_ms(self) -> int:
        return math.ceil(self.source_duration*1000)


def resample_aligned(wave: np.ndarray, sample_rate: int, target_rate: int) -> AlignedWave:
    """Anti-alias before downsampling, centered rational polyphase FIR.

    Axis 0 is time, axis 1 (if present) is channel. Output grid origin is
    unchanged, with ceil(source_samples * target/source) output samples.
    The final grid sample may only partially cover the source duration.
    Do not substitute grid duration for the original physical duration.
    """
    if any(type(r) is not int or r<1000 for r in (sample_rate,target_rate)):
        raise ValueError('invalid sampling rate')
    a=np.asarray(wave)
    if a.ndim not in (1,2) or not len(a) or (a.ndim==2 and not a.shape[1]) or not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all():
        raise ValueError('invalid finite floating-point source waveform')
    duration=Fraction(len(a),sample_rate)
    if sample_rate==target_rate:
        return AlignedWave(a.copy(),target_rate,duration)
    gcd=math.gcd(sample_rate,target_rate)
    out=resample_poly(a,target_rate//gcd,sample_rate//gcd,axis=0,window=('kaiser',8.6),padtype='constant')
    if len(out)!=math.ceil(duration*target_rate) or not np.isfinite(out).all():
        raise ValueError('resampler returned wrong physical grid')
    return AlignedWave(out,target_rate,duration)
