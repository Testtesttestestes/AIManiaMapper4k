import unittest
import numpy as np
from osu_mapper.v6.grammar import PhysicalGrammar
from osu_mapper.v6.events import Event,validate


class TestPhysicalGrammar(unittest.TestCase):
    def test_exact_onset_and_release_masks(self):
        g=PhysicalGrammar(31)
        e=(Event(10,0,20,"ln","a"),Event(15,1,15,"tap","b"),Event(17,2,17,"tap","c"),Event(20,0,20,"tap","d"))
        frame,off=g.onset(e,after_ms=12,start_ms=5,stop_ms=19)
        self.assertEqual(frame.tolist(),[False,True,False,False])
        np.testing.assert_array_equal(np.flatnonzero(off.flatten()),np.arange(13,19))
        legal=g.masks(e,15)
        self.assertFalse(legal[0]);self.assertFalse(legal[1]);self.assertTrue(legal[3]);self.assertTrue(legal[11])
        # Future onset limits end, but equality release-onset is legal.
        _,o,at_end=g.release(e,13,2)
        self.assertFalse(at_end);np.testing.assert_array_equal(np.flatnonzero(o.flatten()),np.arange(14,18))
        self.assertEqual(validate((*e,Event(13,2,17,"ln","new")))[1].end_ms,17)
        _,o,at_end=g.release(e,30,3)
        self.assertTrue(at_end);self.assertFalse(o.any())  # EOS separate exact release
        with self.assertRaises(ValueError):g.release(e,15,1)
    def test_all_lanes_busy_and_terminal_edge(self):
        g=PhysicalGrammar(21)
        e=tuple(Event(0,l,20,"ln",str(l)) for l in range(4))
        frame,off=g.onset(e)
        np.testing.assert_array_equal(np.flatnonzero(off.flatten()),[20])
        self.assertTrue(g.masks(e,20).all())
        self.assertFalse(g.onset(e,after_ms=20)[0].any())
