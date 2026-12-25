import unittest
from fractions import Fraction
import numpy as np
from osu_mapper.hybrid.beatmap import RawTimingPoint,Note
from osu_mapper.v6.events import from_notes
from osu_mapper.v6.music_clock import phrases,phrase_observations,sample_support


class TestMusicClock(unittest.TestCase):
    def test_fractional_bpm_offset_meter_change(self):
        t=[RawTimingPoint(12.125,333.333,3),RawTimingPoint(3012.5,-50,uninherited=False),RawTimingPoint(3500.25,250.125,7)]
        p=phrases(t,7000,bars=2)
        self.assertEqual(p[0].stop_ms,Fraction('12.125'));self.assertIsNone(p[0].beat_ms)
        self.assertEqual(p[1].stop_ms,Fraction('2012.123'));self.assertTrue(p[1].full)
        self.assertEqual(p[2].stop_ms,Fraction('3500.25'));self.assertFalse(p[2].full)
        self.assertEqual(p[3].meter,7);self.assertEqual(p[-1].stop_ms,7000)
        self.assertTrue(all(a.stop_ms==b.start_ms for a,b in zip(p,p[1:])))
        ev=from_notes([Note(3500,0,3501,True),Note(3501,1,3501)],identity='timing')
        self.assertEqual(sum(phrase_observations(ev,x)['note_count'] for x in p),2)
        self.assertFalse(phrase_observations(ev,p[3])['human_style_known'])

    def test_red_before_zero_and_duplicate(self):
        p=phrases([RawTimingPoint(-100,100,3)],2000)
        self.assertEqual(p[0].stop_ms,500);self.assertFalse(p[0].full)
        self.assertTrue(p[1].full)
        with self.assertRaises(ValueError):phrases([RawTimingPoint(0,100),RawTimingPoint(0,200)],1000)

    def test_absolute_gain_and_missing_source_not_silence(self):
        wave=np.zeros(221);wave[45:88]=.5
        opt=dict(sample_rate=44100,start_ms=0,stop_ms=8,physical_samples=len(wave))
        a=sample_support(wave,**opt); b=sample_support(wave*.1,**opt);missing=sample_support(None,**opt)
        np.testing.assert_allclose(b['rms'],a['rms']*.1)
        self.assertTrue(a['source_mask'][0]);self.assertEqual(a['rms'][0],0)  # real silence
        self.assertTrue(missing['audio_mask'][0]);self.assertFalse(missing['source_mask'][0])
        self.assertFalse(a['audio_mask'][-1]);self.assertFalse(a['source_mask'][-1])
        self.assertTrue(np.all((a['coverage']>=0)&(a['coverage']<=1)))
        with self.assertRaises(ValueError):sample_support(wave[:-1],**opt)
