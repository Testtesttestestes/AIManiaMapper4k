import unittest
import numpy as np
from osu_mapper.v6.fine_audio import fine_audio
from osu_mapper.v6.events import Event
from osu_mapper.v6.event_targets import compile_targets, edit_window
from osu_mapper.v6.supervision import supervision


class TestFineAudio(unittest.TestCase):
    def test_exact_subbin_crop_and_history(self):
        # Nonmusical impulse on a 44.1k physical grid.
        sr=44100; x=np.zeros(4410)
        x[(47*sr+999)//1000]=1
        full=fine_audio(x,sr,len(x),0,100)
        sub=fine_audio(x,sr,len(x),5,105)
        self.assertEqual(full["start_ms"].flatten()[full["rms"].argmax()],47)
        self.assertEqual(sub["rms"].argmax(),42)
        for k in ("rms","log_rms","log_delta"):
            np.testing.assert_array_equal(full[k].reshape(-1)[5:],sub[k].reshape(-1)[:95])
        for k in ("audio_mask","source_mask","derivative_mask"):
            np.testing.assert_array_equal(full[k].flatten()[5:],sub[k].flatten()[:95])
        self.assertFalse(sub["audio_mask"].flatten()[-1])

    def test_stereo_phase_gain_partial_and_missing(self):
        # Antiphase must not cancel energy before feature extraction.
        a=np.full(49,.25); x=np.stack((a,-a),axis=1)
        f=fine_audio(x,44100,len(x),-1,3,group_ms=1)
        np.testing.assert_allclose(f["rms"].reshape(4,2)[1:3],.25)
        self.assertTrue(f["audio_mask"][2,0]); self.assertLess(f["coverage"][2,0],1)
        self.assertFalse(f["audio_mask"][0,0]); self.assertFalse(f["audio_mask"][3,0])
        b=fine_audio(x*.5,44100,len(x),-1,3,group_ms=1)
        np.testing.assert_allclose(b["rms"],f["rms"]*.5)
        missing=fine_audio(None,44100,len(x),-1,3,group_ms=1,expected_channels=2)
        self.assertEqual(missing["rms"].shape,f["rms"].shape)
        np.testing.assert_array_equal(missing["audio_mask"],f["audio_mask"])
        self.assertFalse(missing["source_mask"].any())
        self.assertFalse(missing["derivative_mask"].any())


class TestDecisionContract(unittest.TestCase):
    def fixture(self):
        return (Event(5,0,20,"ln","carry"),Event(11,1,12,"ln","micro"),
                Event(12,1,12,"tap","release-onset"),Event(12,3,12,"tap","chord",True),
                Event(18,2,24,"ln","cross"),Event(24,2,24,"tap","next"))
    def test_stagger_eos_and_occupancy(self):
        ev=self.fixture()
        d=compile_targets(ev,10,20,song_end_ms=40)
        self.assertEqual([(i.frame,i.sub_ms) for i in d[:-1]],[(1,1),(1,2),(1,8)])
        self.assertEqual(d[0].occupied_mask,1);self.assertEqual(d[1].lane_mask,10)
        self.assertIn(10,d[1].allowed_masks);self.assertNotIn(1,d[1].allowed_masks)
        self.assertEqual(d[0].end_ms,(None,12,None,None))
        self.assertEqual(d[-1].kind,"window_end");self.assertEqual(d[-1].occupied_mask,4)
        self.assertEqual(compile_targets(ev,30,40,song_end_ms=40)[0].kind,"eos")
        self.assertEqual(compile_targets(ev,25,30,song_end_ms=40)[0].kind,"window_end")
    def test_atomic_edit(self):
        ev=self.fixture(); own=[e for e in ev if 10<=e.start_ms<20]
        self.assertEqual(edit_window(ev,own,10,20,song_end_ms=40),ev)
        for bad in ([e for e in own if not e.locked],
                    own+[Event(13,0,13,"tap","busy")],
                    own+[Event(23,1,23,"tap","outside")],
                    [e for e in own if e.event_id!="cross"]+[Event(18,2,25,"ln","cross")]):
            with self.assertRaises(ValueError):edit_window(ev,bad,10,20,song_end_ms=40)


class TestSupervision(unittest.TestCase):
    def test_masks_are_evidence_not_tier_guesses(self):
        h=supervision("H",physical_verified=True,alignment_verified=True,style_reviewed=True,preference_reviewed=True)
        self.assertTrue(h.human_preference and h.router_task)
        a=supervision("A",physical_verified=True,alignment_verified=True,style_reviewed=True,preference_reviewed=True)
        self.assertFalse(a.human_preference)
        s=supervision("S",physical_verified=True,alignment_verified=True)
        self.assertTrue(s.physical_aux);self.assertFalse(s.geometry or s.router_task or s.human_style)
        self.assertFalse(supervision("H",physical_verified=False,alignment_verified=False).occurrence)
        self.assertFalse(supervision("P",physical_verified=True,alignment_verified=True).transfer_geometry)
        p=supervision("P",physical_verified=True,alignment_verified=True,style_reviewed=True,transfer_confidence=.4)
        self.assertTrue(p.transfer_geometry and p.transfer_style);self.assertFalse(p.human_style or p.human_preference or p.router_task)
        self.assertFalse(supervision("N",physical_verified=True,alignment_verified=True).negative_structure)
        self.assertTrue(supervision("N",physical_verified=False,alignment_verified=False,negative_verified=True).negative_structure)
        with self.assertRaises(ValueError):supervision("S",physical_verified=True,alignment_verified=True,style_reviewed=True)
        with self.assertRaises(ValueError):supervision("H",physical_verified=False,alignment_verified=True)
