"""One real optimizer step through common context, decoder and physical grammar.

Synthetic numerical tensors/intervals only, no artistic training/evaluation.
This exercises the integration seam before a real data collator is available.
"""
import copy
import io
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from osu_mapper.v6.context import OrderedContext
from osu_mapper.v6.decoder import EventDecoder
from osu_mapper.v6.events import Event
from osu_mapper.v6.event_targets import compile_targets
from osu_mapper.v6.grammar import PhysicalGrammar
from osu_mapper.v6.logical_batch import head_term,UpdateClock


class TestPipeline(unittest.TestCase):
    def test_exact_teacher_chain_and_resume(self):
        torch.manual_seed(77)
        events=(Event(7,0,9,"ln","micro"),Event(9,0,9,"tap","release-onset"),
                Event(9,2,9,"tap","chord"),Event(26,3,41,"ln","eos-release"))
        grammar=PhysicalGrammar(41)
        decisions=compile_targets(events,0,41,song_end_ms=41)
        x={"mix":torch.randn(1,5,3),"stem":torch.randn(1,5,2)}
        available=torch.ones(1,5,2,dtype=torch.bool);available[:,1,1]=False
        valid=torch.ones(1,5,dtype=torch.bool)
        def model():
            return torch.nn.ModuleDict({"audio":OrderedContext({"mix":3,"stem":2},1,d=24,heads=4),
                                         "event":EventDecoder(5,d=24,heads=4)})
        def loss(m):
            a=m["audio"](x,available,valid,torch.arange(5)[None]*10,
                 torch.tensor([[0,0,1,1,1]]),torch.ones(1,2,dtype=torch.bool),
                 torch.tensor([[0,20]]),torch.tensor([[[2.],[6.]]]),torch.ones(1,2,1,dtype=torch.bool))
            # BOS/previous decisions only. No current/future teacher target.
            history=torch.zeros(1,len(decisions),5);previous=torch.zeros(1,len(decisions),dtype=torch.long)
            for i,prev in enumerate(decisions[:-1],1):
                previous[0,i]=prev.start_ms
                history[0,i]=torch.tensor([prev.lane_mask/15,prev.ln_mask/15,prev.start_ms/41,1.,0.])
            q=m["event"].queries(a,history,previous,torch.ones_like(previous,dtype=torch.bool))
            prefix=[];after=-1;heads={}
            def one(name,z,target):
                assert bool(torch.isfinite(z[...,target]).all()),(name,target)
                heads.setdefault(name,[]).append(-z.log_softmax(-1)[...,target].reshape(()))
            for i,d in enumerate(decisions):
                query=q[:,i:i+1]
                fm,sub=grammar.onset(prefix,after_ms=after)
                z=m["event"].next_frame(query,a,torch.from_numpy(fm)[None,None],torch.ones(1,1,dtype=torch.bool))
                one("pointer",z,d.frame if d.kind=="onset" else grammar.frames)
                if d.kind!="onset":continue
                h,z=m["event"].onset_offset(query,a,torch.tensor([[d.frame]]),torch.from_numpy(sub[d.frame])[None,None])
                one("offset",z,d.sub_ms)
                h,z=m["event"].joint_mask(h,torch.tensor([[d.sub_ms]]),torch.from_numpy(grammar.masks(prefix,d.start_ms))[None,None])
                one("joint",z,d.lane_mask-1)
                h,z,members=m["event"].lane_types(h,torch.tensor([[d.lane_mask]]))
                releases=np.zeros((4,grammar.frames),bool);eos=np.ones(4,bool)
                offs={};selected=np.zeros(4,dtype=np.int64)
                for lane in range(4):
                    if members[0,0,lane]:
                        ln=bool(d.ln_mask & (1<<lane));one("types",z[:,:,lane],int(ln))
                        if ln:
                            f,o,edge=grammar.release(prefix,d.start_ms,lane)
                            releases[lane]=f;eos[lane]=edge
                            end=d.end_ms[lane]
                            if end!=grammar.end:
                                frame,offset=divmod(end,grammar.frame_ms)
                                selected[lane]=frame;offs[lane]=(o[frame],offset)
                r,z=m["event"].release_frames(h,a,torch.from_numpy(releases)[None,None],torch.from_numpy(eos)[None,None])
                for lane in range(4):
                    if d.ln_mask&(1<<lane):
                        end=d.end_ms[lane]
                        one("release_frame",z[:,:,lane],grammar.frames if end==grammar.end else end//grammar.frame_ms)
                if offs:
                    allowed=np.zeros((4,10),bool);allowed[:,0]=True
                    for lane,(mask,_) in offs.items():allowed[lane]=mask
                    z=m["event"].release_offset(r,a,torch.from_numpy(selected)[None,None],torch.from_numpy(allowed)[None,None])
                    for lane,(_,offset) in offs.items():one("release_sub",z[:,:,lane],offset)
                prefix.extend(e for e in events if e.start_ms==d.start_ms);after=d.start_ms
            self.assertEqual({k:len(v) for k,v in heads.items()},
                {"pointer":4,"offset":3,"joint":3,"types":4,"release_frame":2,"release_sub":1})
            terms=[]
            for items in heads.values():
                losses=torch.stack(items)
                terms.append(head_term(losses,torch.ones_like(losses),torch.ones_like(losses,dtype=torch.bool),float(len(items))))
            return sum(terms)
        m=model();opt=torch.optim.AdamW(m.parameters(),lr=.001);clock=UpdateClock()
        a=loss(m);self.assertTrue(torch.isfinite(a));a.backward();self.assertTrue(clock.finish(opt))
        b=io.BytesIO();torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"clock":clock.state_dict(),"rng":torch.get_rng_state()},b)
        b.seek(0);state=torch.load(b,weights_only=True)
        other=model();other.load_state_dict(state["model"]);oo=torch.optim.AdamW(other.parameters(),lr=.001);oo.load_state_dict(state["optimizer"])
        cc=UpdateClock();cc.load_state_dict(state["clock"]);torch.set_rng_state(state["rng"])
        l1=loss(m);l2=loss(other);torch.testing.assert_close(l1,l2)
        l1.backward();l2.backward();self.assertTrue(clock.finish(opt));self.assertTrue(cc.finish(oo))
        for p,q in zip(m.parameters(),other.parameters()):torch.testing.assert_close(p,q)
        self.assertEqual(clock.state_dict(),cc.state_dict())
