import unittest
import numpy as np
from osu_mapper.v6.physical_cache import physical_features, FINE_SCHEMA, COARSE_SCHEMA
from osu_mapper.v6.acoustic_identity import distance, acoustic_candidates

class TestPhysical(unittest.TestCase):
    def test_exact_gain_stereo_and_partial(self):
        sr=24000;t=np.arange(24001)/sr
        x=np.stack([.5*np.sin(2*np.pi*440*t),-.5*np.sin(2*np.pi*440*t)],1)
        fine,c=physical_features(x,sr)
        self.assertEqual(fine.shape,(1001,12))
        self.assertEqual(c.shape,(101,67))
        self.assertAlmostEqual(float(fine[-1,5]),1/24,places=6)
        self.assertAlmostEqual(float(c[-1,6]),1/240,places=6)
        self.assertTrue(np.all(fine[:,6]==0))
        self.assertGreater(float(fine[:-1,8].mean()),.3)
        self.assertGreater(float(c[:-1,10].mean()),.3)
        f2,c2=physical_features(x*.1,sr)
        np.testing.assert_allclose(f2[:,8:10],fine[:,8:10]*.1,atol=1e-6)
        self.assertTrue(np.all(c[:,4:6]==0))
    def test_mono_silence_not_missing(self):
        f,c=physical_features(np.zeros((44101,1)),44100)
        self.assertEqual(len(f),1001)
        self.assertTrue(np.all(f[:,0:2]==1))
        self.assertTrue(np.all(f[:,2]==0))
        self.assertTrue(np.all(c[:,2]==0))
        self.assertTrue(np.all(f[:,6]==0))
        self.assertEqual(f[0,3],0)
        self.assertEqual(f[1,3],1)
        self.assertAlmostEqual(float(f[-1,5]),1000/44100,places=6)
    def test_bands_and_fingerprint(self):
        t=np.arange(48000)/24000
        a=np.sin(2*np.pi*440*t);b=np.sin(2*np.pi*6500*t)
        _,x=physical_features(a,24000);_,y=physical_features(b,24000)
        self.assertEqual(np.argmax(x[60,11:20]),3)
        self.assertEqual(np.argmax(y[60,11:20]),7)
        rng=np.random.default_rng(42)
        fp=rng.integers(0,2**32,1000,dtype=np.uint32)
        shifted=np.concatenate([rng.integers(0,2**32,17,dtype=np.uint32),fp])
        unrelated=rng.integers(0,2**32,1000,dtype=np.uint32)
        res=list(acoustic_candidates({'a':fp,'b':shifted,'c':unrelated}))
        self.assertEqual(len(res),1)
        self.assertEqual(res[0]['offset_frames'],17)
        self.assertEqual(res[0]['bit_error'],0)
        self.assertGreater(distance(fp,unrelated,0)['bit_error'],.45)
