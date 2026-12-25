import unittest
import numpy as np
from osu_mapper.v6.sampling import conditional_boost,head_exposure


class TestSampling(unittest.TestCase):
    def test_exact_parent_mass_and_neutral(self):
        p=np.array([.001,.399,.3,.3]);parent=['a','a','b','b'];m=np.array([True,False,False,False])
        np.testing.assert_array_equal(conditional_boost(p,parent,m),p)
        q=conditional_boost(p,parent,m,delta=.25)
        self.assertAlmostEqual(q[:2].sum(),p[:2].sum());self.assertAlmostEqual(q[0]/p[0],1.25/(1+.25*.001/.4))
        np.testing.assert_array_equal(q[2:],p[2:])
        self.assertLessEqual(head_exposure(p,q,np.ones(4),np.ones(4,dtype=bool),parent)['joint_max_ratio'],1.25)
        with self.assertRaises(ValueError):conditional_boost(p,parent,m,delta=.5)

    def test_combined_cap_and_no_support(self):
        p=np.array([.001,.499,.5]);parent=['a','a','b'];m=np.array([True,False,False]);q=conditional_boost(p,parent,m,delta=.25)
        with self.assertRaises(ValueError):head_exposure(p,q,np.array([1.25,1,1]),np.ones(3,dtype=bool),parent)
        with self.assertRaises(ValueError):head_exposure([0.,.5,.5],[.01,.49,.5],np.ones(3),np.ones(3,dtype=bool),parent)
        self.assertIsNone(head_exposure(p,q,np.ones(3),np.zeros(3,dtype=bool),parent)['joint_max_ratio'])
