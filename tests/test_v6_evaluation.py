import importlib.util
import unittest
from osu_mapper.hybrid.beatmap import Note,ManiaMap,RawTimingPoint
from osu_mapper.v6.events import from_notes
from osu_mapper.v6.evaluation import geometry,actual_stars


class TestEvaluation(unittest.TestCase):
    def test_false_density_cannot_score_perfect(self):
        ref=from_notes([Note(100,0,120,True),Note(100,1,100),Note(200,2,200)],identity='ref')
        pred=from_notes([Note(100,0,130,True),Note(101,1,101),Note(102,1,102),Note(200,2,200)],identity='pred')
        r=geometry(pred,ref,tolerances=(0,5,10))
        self.assertEqual(r['exact_event']['matched'],1)
        self.assertEqual(r['tolerances']['5']['typed_lane_onset']['matched'],3)
        self.assertEqual(r['tolerances']['5']['complete_chord_mask']['matched'],1)
        self.assertEqual(r['tolerances']['5']['ln_onset_and_release']['matched'],0)
        self.assertEqual(r['tolerances']['10']['matched_ln_release_mae_ms'],10)
        self.assertEqual(r['tolerances']['10']['ln_onset_and_release']['matched'],1)
        self.assertIsNone(geometry([],[])['exact_event']['f1'])
        self.assertIsNone(geometry([],ref)['tolerances']['5']['matched_start_mae_ms'])

    @unittest.skipUnless(importlib.util.find_spec('rosu_pp_py'),'requires actual rosu')
    def test_stars_uses_real_calculator(self):
        notes=[Note(i*100,i%4,i*100) for i in range(80)]
        res=actual_stars(from_notes(notes,identity='test'),ManiaMap(notes=notes,timing_points=[RawTimingPoint(0,400)]))
        self.assertGreater(res['stars'],0);self.assertEqual(res['calculator'],'rosu-pp-py');self.assertTrue(res['version'])
