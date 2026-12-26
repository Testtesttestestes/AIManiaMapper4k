import unittest
from fractions import Fraction
import numpy as np
from osu_mapper.v6.resampling import resample_aligned


class TestAlignedResampling(unittest.TestCase):
    def test_exact_extent_and_impulse(self):
        a=np.zeros((44101,2),dtype=np.float64)
        a[4410]=[1,-1]
        b=resample_aligned(a,44100,24000)
        self.assertEqual(len(b.samples),24001)
        self.assertEqual(b.source_duration,Fraction(44101,44100))
        self.assertEqual(b.physical_end_ms,1001)
        self.assertLess(b.grid_duration-b.source_duration,Fraction(1,24000))
        self.assertEqual(int(np.argmax(b.samples[:,0])),2400)
        np.testing.assert_allclose(b.samples[:,0],-b.samples[:,1])
    def test_antialias_and_gain(self):
        t=np.arange(44100,dtype=np.float64)/44100
        # Diagnostic calibration tones only; no music.
        a=np.sin(2*np.pi*1000*t); hi=np.sin(2*np.pi*18000*t)
        b=resample_aligned(a,44100,24000).samples[200:-200]
        c=resample_aligned(hi,44100,24000).samples[200:-200]
        self.assertGreater(float(np.sqrt(np.mean(b*b))),.69)
        self.assertLess(float(np.sqrt(np.mean(c*c))),.001)
        np.testing.assert_allclose(resample_aligned(a*.25,44100,24000).samples[200:-200],b*.25,atol=1e-10)
    def test_invalid_missing(self):
        with self.assertRaises(ValueError):resample_aligned(np.array([np.nan]),44100,24000)
