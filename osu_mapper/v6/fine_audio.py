"""G0.3: absolute 1-ms physical features, crop after extraction on exact clock.

No gain normalisation, interpolation across subbins, inferred source presence or
resampling. Use decoded aligned sources on a declared common sample grid.
"""
from __future__ import annotations

import numpy as np


class PreparedFineAudio:
    """Validated immutable sample-grid input, reused across exact crops."""
    def __init__(self,wave: np.ndarray, sample_rate: int):
        if type(sample_rate) is not int or sample_rate<1000:
            raise ValueError("invalid prepared sample clock")
        x=np.array(wave,dtype=np.float64,copy=True)
        if x.ndim==1:x=x[:,None]
        if x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("invalid source samples")
        x.setflags(write=False)
        self._wave=x;self.sample_rate=sample_rate;self.physical_samples=len(x)

    def crop(self,start_ms:int,stop_ms:int,*,group_ms:int=10):
        return fine_audio(self,self.sample_rate,self.physical_samples,start_ms,stop_ms,group_ms=group_ms)


def fine_audio(wave: np.ndarray | PreparedFineAudio | None, sample_rate: int, physical_samples: int,
               start_ms: int, stop_ms: int, *, group_ms: int = 10, expected_channels: int | None = None) -> dict[str, np.ndarray]:
    """Compute signed crops in absolute ms; groups keep true 1-ms subbins.

    A derivative at a crop boundary uses the actual previous physical ms, not
    the preceding local row. Unobserved bins have independent masks, not a
    fabricated silence observation. Feature channels are mono or per-source
    channel; channels are not mixed before energy measurement.
    """
    if any(type(n) is not int for n in (sample_rate, physical_samples, start_ms, stop_ms, group_ms)):
        raise ValueError("integer clock coordinates required")
    if sample_rate < 1000 or physical_samples < 0 or group_ms <= 0 or stop_ms <= start_ms or (stop_ms-start_ms) % group_ms:
        raise ValueError("invalid physical extent")
    if expected_channels is not None and (type(expected_channels) is not int or expected_channels < 1):
        raise ValueError("invalid expected channel count")
    if isinstance(wave,PreparedFineAudio):
        if sample_rate!=wave.sample_rate or physical_samples!=wave.physical_samples:raise ValueError("prepared sample clock mismatch")
        x=wave._wave
    else:
        x = None if wave is None else np.asarray(wave,dtype=np.float64)
    if x is not None and not isinstance(wave,PreparedFineAudio):
        if x.ndim == 1: x = x[:, None]
        if x.ndim != 2 or x.shape[0] != physical_samples or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("unaligned or invalid source")
    # Include real history for the derivative to avoid crop-dependent peaks.
    ticks = np.arange(start_ms - 1, stop_ms + 1, dtype=np.int64)
    bounds = (ticks * sample_rate + 999) // 1000
    lengths = np.diff(bounds)
    lo = np.clip(bounds[:-1], 0, physical_samples)
    hi = np.clip(bounds[1:], 0, physical_samples)
    counts = hi - lo
    audio_valid = counts > 0
    source_valid = audio_valid & (x is not None)
    channels = (expected_channels or 1) if x is None else x.shape[1]
    if expected_channels is not None and channels != expected_channels:
        raise ValueError("source channel schema mismatch")
    rms = np.zeros((len(counts), channels), dtype=np.float64)
    if x is not None:
        for i in np.flatnonzero(source_valid):
            s = x[lo[i]:hi[i]]
            rms[i] = np.sqrt(np.mean(s*s, axis=0))
    log_rms = np.log(np.maximum(rms, 1e-12))
    delta_valid = source_valid[1:] & source_valid[:-1]
    delta = np.diff(log_rms, axis=0)
    delta[~delta_valid] = 0
    log_rms[~source_valid] = 0
    shape = (-1, group_ms)
    return {
        "start_ms": ticks[1:-1].reshape(shape),
        "audio_mask": audio_valid[1:].reshape(shape),
        "source_mask": source_valid[1:].reshape(shape),
        "derivative_mask": delta_valid.reshape(shape),
        "coverage": (counts/lengths)[1:].reshape(shape),
        "rms": rms[1:].reshape(-1, group_ms, channels),
        "log_rms": log_rms[1:].reshape(-1, group_ms, channels),
        "log_delta": delta.reshape(-1, group_ms, channels),
    }
