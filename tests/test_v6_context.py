import unittest
import torch
from osu_mapper.v6.context import OrderedContext


class TestContext(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(143)
        self.m=OrderedContext({"mix":3,"voice":2},2,d=24,heads=4).eval()
        self.a={"mix":torch.randn(1,12,3),"voice":torch.randn(1,12,2)}
        self.s=torch.ones(1,12,2,dtype=torch.bool);self.s[:,4:8,1]=False
        self.v=torch.ones(1,12,dtype=torch.bool)
        self.t=torch.arange(12)[None]*10
        self.pi=torch.arange(3)[None].repeat_interleave(4,dim=1)
        self.pv=torch.ones(1,3,dtype=torch.bool)
        self.pt=torch.tensor([[0,40,80]])
        self.c=torch.tensor([[[2.,.1],[4.,.5],[6.,.8]]])
        self.ck=torch.ones_like(self.c,dtype=torch.bool)
    def forward(self,**kwargs):
        args=dict(parts=self.a,source_valid=self.s,frame_valid=self.v,frame_ms=self.t,
                  phrase_index=self.pi,phrase_valid=self.pv,phrase_ms=self.pt,controls=self.c,control_known=self.ck)
        return self.m(**(args|kwargs))
    def test_future_audio_and_local_controls_are_observable(self):
        a=self.forward()
        b=self.forward(parts={"mix":self.a["mix"]+torch.cat([torch.zeros(1,8,3),torch.full((1,4,3),3.)],1),"voice":self.a["voice"]})
        self.assertGreater(float((a.phrases[:,0]-b.phrases[:,0]).abs().max()),1e-4)
        c=self.c.clone();c[:,2,0]=2.
        self.assertGreater(float((a.phrases-self.forward(controls=c).phrases).abs().max()),1e-4)
    def test_missing_source_and_unknown_control_ignore_values(self):
        a=self.forward(); x=self.a["voice"].clone();x[:,4:8]=float("nan")
        b=self.forward(parts=self.a|{"voice":x})
        torch.testing.assert_close(a.frames,b.frames)
        self.assertTrue((a.source_weights[:,4:8,1]==0).all())
        known=self.ck.clone();known[:,1,0]=False
        c=self.c.clone();c[:,1,0]=float("nan")
        torch.testing.assert_close(self.forward(control_known=known).frames,self.forward(control_known=known,controls=c).frames)
    def test_padding_is_not_observation(self):
        baseline=self.forward()
        parts={k:torch.cat((x,torch.full((1,4,x.shape[-1]),float("nan"))),1) for k,x in self.a.items()}
        pad=torch.zeros(1,4,dtype=torch.bool)
        result=self.forward(parts=parts,source_valid=torch.cat((self.s,pad[...,None].expand(-1,-1,2)),1),
            frame_valid=torch.cat((self.v,pad),1),frame_ms=torch.cat((self.t,torch.full((1,4),-1)),1),
            phrase_index=torch.cat((self.pi,torch.full((1,4),-1)),1))
        torch.testing.assert_close(baseline.frames,result.frames[:,:12],atol=1e-6,rtol=1e-6)
        self.assertFalse(result.frames[:,12:].any())
        with self.assertRaises(ValueError):self.forward(parts=dict(reversed(list(self.a.items()))))
    def test_gradient_and_all_missing_row(self):
        s=self.s.clone();s[:,0]=False
        out=self.forward(source_valid=s)
        self.assertTrue(torch.isfinite(out.frames).all())
        self.assertFalse(out.source_weights[:,0].any())
        out.frames[:,:,0].sum().backward()
        self.assertGreater(float(self.m.sources[0].weight.grad.abs().sum()),0)

    def test_subframe_red_line_phrase_without_grid_point(self):
        # A real-corpus measurement found five internal phrases shorter than
        # 10ms with no grid start. Reproduce geometry without a music sample.
        starts=torch.tensor([[0.,20.714285714296,21.,80.]],dtype=torch.float64)
        ids=torch.tensor([[0,0,0,2,2,2,2,2,3,3,3,3]])
        pv=torch.ones(1,4,dtype=torch.bool)
        controls=torch.zeros(1,4,2);known=torch.zeros_like(controls,dtype=torch.bool)
        a=self.forward(phrase_index=ids,phrase_ms=starts,phrase_valid=pv,controls=controls,control_known=known)
        self.assertTrue(torch.isfinite(a.phrases).all())
        self.assertEqual(a.phrase_frame_present.tolist(),[[True,False,True,True]])
        self.assertEqual(a.phrase_audio_known.tolist(),[[True,False,True,True]])
        self.assertTrue(a.phrase_valid[0,1])
        s=self.s.clone();s[:,:3]=False
        b=self.forward(source_valid=s,phrase_index=ids,phrase_ms=starts,phrase_valid=pv,controls=controls,control_known=known)
        self.assertEqual(b.phrase_frame_present.tolist(),[[True,False,True,True]])
        self.assertEqual(b.phrase_audio_known.tolist(),[[False,False,True,True]])
