import unittest
import torch
from osu_mapper.v6.context import AudioContext
from osu_mapper.v6.decoder import EventDecoder
from osu_mapper.v6.event_targets import allowed_lane_masks


class TestDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.d=24;self.m=EventDecoder(6,d=self.d,heads=4)
        self.audio=AudioContext(torch.randn(1,5,24),torch.randn(1,2,24),
            torch.tensor([[True,True,True,True,False]]),torch.ones(1,2,dtype=torch.bool),
            torch.ones(1,5,1),torch.tensor([[0,0,1,1,0]]),frame_ms=torch.tensor([[0,10,20,30,0]]))
        self.h=torch.randn(1,3,6);self.t=torch.tensor([[0,12,17]])
        self.v=torch.ones(1,3,dtype=torch.bool)
    def test_future_event_history_cannot_change_earlier_query(self):
        a=self.m.queries(self.audio,self.h,self.t,self.v)
        h=self.h.clone();h[:,2]+=50
        b=self.m.queries(self.audio,h,self.t,self.v)
        torch.testing.assert_close(a[:,:2],b[:,:2],rtol=1e-6,atol=1e-6)
        self.assertGreater(float((a[:,2]-b[:,2]).abs().max()),1e-4)
    def test_factorized_masks_and_subframe_release(self):
        q=self.m.queries(self.audio,self.h,self.t,self.v)[:,:1]
        f=self.m.next_frame(q,self.audio,torch.ones(1,1,5,dtype=torch.bool),torch.ones(1,1,dtype=torch.bool))
        self.assertEqual(f.shape[-1],6);self.assertTrue(torch.isneginf(f[...,4]).all())
        allow=torch.arange(10)[None,None,:]>=7
        h,off=self.m.onset_offset(q,self.audio,torch.tensor([[1]]),allow)
        self.assertTrue(torch.isneginf(off[...,:7]).all())
        legal=torch.tensor([m in allowed_lane_masks(5) for m in range(1,16)])[None,None,:]
        h,chord=self.m.joint_mask(h,torch.tensor([[8]]),legal)
        self.assertEqual(int(torch.isfinite(chord).sum()),3)
        h,type_logits,mem=self.m.lane_types(h,torch.tensor([[10]]))
        self.assertEqual(mem.tolist(),[[[False,True,False,True]]])
        self.assertEqual(type_logits.shape,(1,1,4,2))
        r,rf=self.m.release_frames(h,self.audio,torch.ones(1,1,4,5,dtype=torch.bool),torch.ones(1,1,4,dtype=torch.bool))
        self.assertTrue(torch.isneginf(rf[...,4]).all())
        # Exact same-frame microLN release at 19ms from 18ms onset.
        offsets=torch.zeros(1,1,4,10,dtype=torch.bool);offsets[...,9]=True
        rr=self.m.release_offset(r,self.audio,torch.ones(1,1,4,dtype=torch.long),offsets)
        self.assertEqual(rr.argmax(-1).tolist(),[[[9,9,9,9]]])
        loss=-f.log_softmax(-1)[...,1].mean()-off.log_softmax(-1)[...,8].mean()-chord.log_softmax(-1)[...,9].mean()+type_logits.square().mean()-rf.log_softmax(-1)[...,2].mean()
        loss.backward()
        self.assertGreater(float(self.m.pointer.weight.grad.abs().sum()),0)
    def test_no_legal_choice_fails_loudly(self):
        q=self.m.queries(self.audio,self.h,self.t,self.v)[:,:1]
        with self.assertRaises(ValueError):
            self.m.next_frame(q,self.audio,torch.zeros(1,1,5,dtype=torch.bool),torch.zeros(1,1,dtype=torch.bool))
