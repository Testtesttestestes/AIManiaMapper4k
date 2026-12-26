"""Regression cases for checkpoint 3 findings, synthetic data only."""
import copy
import itertools
import math
import random
import unittest
from fractions import Fraction
from pathlib import Path
import tempfile
import zipfile
import numpy as np
import torch

from osu_mapper.hybrid.beatmap import Note,RawTimingPoint
from osu_mapper.v6.events import Event,from_notes
from osu_mapper.v6.evaluation import geometry,_optimal_pairs
from osu_mapper.v6.context import OrderedContext
from osu_mapper.v6.decoder import EventDecoder,blocked_pointer_nll
from osu_mapper.v6.music_clock import Phrase,phrases,observation_spans,observations_many,phrase_observations
from osu_mapper.v6.logical_batch import head_term,UpdateClock
from osu_mapper.v6.grammar import PhysicalGrammar
from osu_mapper.v6.split import freeze,verify_frozen
from osu_mapper.v6.identity import digest
from osu_mapper.v6.inventory import scan,_inspect,audio_ref
from osu_mapper.v6.artifacts import feature_schema_id,validate_feature_tensor,verify_training_lineage
from osu_mapper.v6.sampling import realized_head_exposure
from osu_mapper.v6.fine_audio import PreparedFineAudio,fine_audio
from tests.test_v6_contracts import chart,archive,review


class TestMetrics(unittest.TestCase):
    def test_exact_ln_match_not_consumed_by_wrong_neighbor(self):
        p=[Event(0,0,1,'ln','a'),Event(10,0,100,'ln','b')];r=[Event(10,0,100,'ln','r')]
        a=geometry(p,r,tolerances=(10,))['tolerances']['10']
        self.assertEqual(a['ln_onset_and_release']['matched'],1)
        self.assertAlmostEqual(a['ln_onset_and_release']['f1'],2/3)
        self.assertEqual(a['matched_start_mae_ms'],0)
        self.assertEqual(a['matched_joint_ln_release_mae_ms'],0)

    def test_joint_matching_optimal_against_enumeration(self):
        rng=random.Random(741)
        for k in range(120):
            def seq(prefix):
                t=0;out=[]
                for i in range(rng.randrange(1,6)):
                    t+=rng.randrange(1,7);end=t+rng.randrange(1,9)
                    out.append(Event(t,0,end,'ln',prefix+str(i)));t=end
                return out
            p,r=seq('p'),seq('r');tol=rng.randrange(1,12)
            all_scores=[(0,0)]
            for n in range(1,min(len(p),len(r))+1):
                for pp in itertools.combinations(p,n):
                    for rr in itertools.permutations(r,n):
                        if all(abs(x.start_ms-y.start_ms)<=tol and abs(x.end_ms-y.end_ms)<=tol for x,y in zip(pp,rr)):
                            all_scores.append((n,-sum(abs(x.start_ms-y.start_ms)+abs(x.end_ms-y.end_ms) for x,y in zip(pp,rr))))
            pairs=_optimal_pairs(p,r,tol,joint_release=True)
            result=(len(pairs),-sum(abs(p[i].start_ms-r[j].start_ms)+abs(p[i].end_ms-r[j].end_ms) for i,j in pairs))
            self.assertEqual(result,max(all_scores))


class TestPaddingAndCoordinates(unittest.TestCase):
    def test_pad_timestamp_invariance_and_shifted_address(self):
        for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(55);m=OrderedContext({'mix':2},1,d=24,heads=4).to(dev).eval()
            parts={'mix':torch.randn(1,5,2,device=dev)}
            fv=torch.tensor([[1,1,1,1,0]],dtype=torch.bool,device=dev);sv=fv[...,None]
            ft=torch.tensor([[100,110,130,140,-999]],device=dev);idx=torch.tensor([[0,0,1,1,-1]],device=dev)
            pv=torch.tensor([[True,True,False]],device=dev);ctrl=torch.zeros(1,3,1,device=dev);ck=pv[...,None]
            def run(x):
                return m(parts,sv,fv,ft,idx,pv,torch.tensor([[100.,120.,x]],dtype=torch.float64,device=dev),ctrl,ck)
            for amp in (False,True) if dev=='cuda' else (False,):
                with torch.autocast(dev,dtype=torch.float16,enabled=amp):
                    a=run(0.);b=run(float('nan'));c=run(float('inf'))
                self.assertTrue(torch.isfinite(b.frames).all())
                torch.testing.assert_close(a.frames,b.frames);torch.testing.assert_close(a.frames,c.frames)
            self.assertEqual(a.absolute_frame_ids().tolist(),[[10,11,13,14,-1]])
            t=torch.tensor([[13]],device=dev);self.assertEqual(a.local_indices(t).item(),2)
            sel=a.select_absolute_frames(torch.tensor([[11,14]],device=dev))
            self.assertIs(sel.phrases,a.phrases)
            torch.testing.assert_close(sel.frames,a.frames[:,[1,3]])
            self.assertEqual(sel.absolute_choices(torch.tensor([[0,1,2]],device=dev)).tolist(),[[11,14,-1]])
            global_mask=torch.zeros(1,1,15,dtype=torch.bool,device=dev);global_mask[...,13]=True
            self.assertEqual(a.project_global_mask(global_mask).tolist(),[[[False,False,True,False,False]]])
            dec=EventDecoder(2,d=24).to(dev)
            q=torch.zeros(1,1,24,device=dev);allowed=torch.ones(1,1,10,dtype=torch.bool,device=dev)
            h,z=dec.onset_offset(q,a,t,allowed);self.assertTrue(torch.isfinite(z).all())
            with self.assertRaises(ValueError):dec.onset_offset(q,a,torch.tensor([[12]],device=dev),allowed)
            with self.assertRaises(ValueError):a.local_indices(torch.tensor([[15]],device=dev))

    def test_selected_release_and_blocked_loss_gradient_parity(self):
        torch.manual_seed(55)
        dev='cuda' if torch.cuda.is_available() else 'cpu'
        enc=OrderedContext({'mix':2},0,d=24,heads=4).to(dev).eval()
        a=enc({'mix':torch.randn(1,6,2,device=dev)},torch.ones(1,6,1,dtype=torch.bool,device=dev),
              torch.ones(1,6,dtype=torch.bool,device=dev),torch.arange(6,device=dev)[None]*10,
              torch.zeros(1,6,dtype=torch.long,device=dev),torch.ones(1,1,dtype=torch.bool,device=dev),
              torch.zeros(1,1,dtype=torch.long,device=dev),torch.empty(1,1,0,device=dev),torch.empty(1,1,0,dtype=torch.bool,device=dev))
        mod=EventDecoder(2,d=24).to(dev);h=torch.randn(1,3,24,device=dev,requires_grad=True)
        members=torch.tensor([[[True,False,True,False],[False]*4,[False,True,False,False]]],device=dev)
        allowed=torch.ones(1,3,4,6,dtype=torch.bool,device=dev);eos=torch.ones(1,3,4,dtype=torch.bool,device=dev)
        full_r,full=mod.release_frames(h,a,allowed,eos)
        ids,r,compact=mod.selected_release_frames(h,a,members,allowed[members],eos[members])
        torch.testing.assert_close(compact,full[members]);torch.testing.assert_close(r,full_r[members])
        q=torch.randn(5,24,device=dev,requires_grad=True);mem=torch.randn(13,24,device=dev,requires_grad=True)
        stop=torch.randn(5,device=dev,requires_grad=True);mask=torch.rand(5,13,device=dev)>.6
        mask[0,:]=False;mask[1,6]=True
        stop_mask=torch.tensor([True,False,True,True,True],device=dev);target=torch.tensor([13,6,13,13,13],device=dev)
        logits=torch.cat((q@mem.T/math.sqrt(24),stop[:,None]),-1).masked_fill(~torch.cat((mask,stop_mask[:,None]),-1),-torch.inf)
        expected=-logits.log_softmax(-1).gather(1,target[:,None])[:,0]
        g1=torch.autograd.grad(expected.sum(),(q,mem,stop),retain_graph=True)
        actual=blocked_pointer_nll(q,mem,lambda a,b,c,d:mask[a:b,c:d],target,stop,stop_mask,query_block=2,frame_block=4)
        g2=torch.autograd.grad(actual.sum(),(q,mem,stop))
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        for x,y in zip(g1,g2):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)


class TestSupportAndOptimization(unittest.TestCase):
    def test_tiny_density_not_training_target_and_counts_preserved(self):
        p=(Phrase(Fraction(0),Fraction('10.02'),None,None,None,False),
           Phrase(Fraction('10.02'),Fraction('11.001'),Fraction(400),4,Fraction(0),False),
           Phrase(Fraction('11.001'),Fraction(1000),Fraction(400),4,Fraction(0),False))
        es=from_notes([Note(11,0,12,True),Note(12,1,12)],identity='f')
        a=observations_many(es,p)
        self.assertGreater(a[1]['raw_nps_diagnostic'],1000);self.assertIsNone(a[1]['nps']);self.assertEqual(a[1]['density_weight_seconds'],0)
        spans=observation_spans(p);self.assertEqual(tuple(x for span in spans for x in span.segments),p)
        b=observations_many(es,spans)
        self.assertEqual(sum(x['note_count'] for x in a),sum(x['note_count'] for x in b))
        self.assertTrue(all(x['density_known'] for x in b))
        self.assertAlmostEqual(sum(x['density_weight_seconds'] for x in b),1)
        for p0,x in zip(p,a):self.assertEqual(phrase_observations(es,p0),x)

    def test_zero_support_and_finite_wide_norm(self):
        for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            p=torch.nn.Parameter(torch.tensor([1.],device=dev));opt=torch.optim.AdamW([p],lr=.1,weight_decay=.1);clock=UpdateClock();calls=[]
            head_term(p.square(),torch.ones_like(p),torch.zeros_like(p,dtype=torch.bool),0).backward()
            self.assertFalse(clock.finish(opt,valid_support=0,callbacks=[lambda:calls.append(1)]))
            self.assertEqual(float(p.detach()),1.);self.assertEqual(len(opt.state),0);self.assertFalse(calls)
            # Zero mathematical derivative on a genuinely supervised objective is still valid.
            (p*0).sum().backward();self.assertTrue(clock.finish(opt,valid_support=1))
            self.assertNotEqual(float(p.detach()),1.)
            opt.zero_grad(set_to_none=True);sc=torch.amp.GradScaler(dev,init_scale=2,growth_interval=1)
            sc.scale((p*1e30).sum()).backward()
            self.assertTrue(clock.finish(opt,valid_support=1,scaler=sc,max_grad_norm=1.))
            self.assertTrue(torch.isfinite(p).all());self.assertEqual(clock.successful,2)

    def test_realized_mass_not_ratio_of_population_means(self):
        r=realized_head_exposure([[0],[1],[]],[1.25,1.],np.array([True,True]),['a','b'])
        np.testing.assert_array_equal(r['mass'],[.5,.5]);self.assertEqual(r['empty_updates'],1)
        r2=realized_head_exposure([[0,1]],[1.25,1.],np.array([True,True]),['a','b'])
        np.testing.assert_allclose(r2['mass'],[1.25/2.25,1/2.25])

    def test_cached_wave_and_atomic_incremental_masks(self):
        x=np.random.default_rng(42).standard_normal((4411,2)).astype(np.float32)
        s=PreparedFineAudio(x,44100)
        e=fine_audio(x,44100,len(x),5,105)
        y=s.crop(5,105)
        for k in e:np.testing.assert_array_equal(e[k],y[k])
        x[:]=0;np.testing.assert_array_equal(s.crop(5,105)['rms'],e['rms'])
        g=PhysicalGrammar(1000);events=[Event(10,0,20,'ln','a'),Event(30,2,30,'tap','b'),Event(500,1,800,'ln','locked',True)]
        state=g.prepare(events[:2]);state.append(events[2:])
        np.testing.assert_array_equal(g.occupancy(state),g.occupancy(events))
        for t in (0,10,20,499,500,799,999):
            np.testing.assert_array_equal(g.masks(state,t),g.masks(events,t))
            a=g.onset(state,after_ms=t);b=g.onset(events,after_ms=t)
            for x1,x2 in zip(a,b):np.testing.assert_array_equal(x1,x2)
        visible=np.array([20,49,50,79,80,99])
        a=g.onset(state,visible_frames=visible);b=g.onset(events)
        for x1,x2 in zip(a,b):np.testing.assert_array_equal(x1,x2[visible])
        before=g.occupancy(state)
        with self.assertRaises(ValueError):state.append([Event(400,0,400,'tap','new'),Event(700,1,700,'tap','bad')])
        np.testing.assert_array_equal(g.occupancy(state),before)
        a=g.release(state,400,1);b=g.release(events,400,1)
        for x1,x2 in zip(a,b):np.testing.assert_array_equal(x1,x2)


class TestManifestAndSchema(unittest.TestCase):
    def test_nested_audio_fractional_meter_and_revision(self):
        text=chart(1)
        files={'folder/a.osu':text.encode(),'folder/recording.wav':b'right','recording.wav':b'wrong'}
        rs=[];re=[];_inspect('fixture','1'*64,list(files),files.__getitem__,rs,re)
        self.assertEqual(rs[0]['audio'],'folder/recording.wav')
        bad=text.replace('12.125,333.333,3,','12.125,333.333,3.5,')
        self.assertNotEqual(text,bad);files['folder/a.osu']=bad.encode()
        rs=[];re=[];_inspect('fixture','1'*64,list(files),files.__getitem__,rs,re)
        self.assertEqual(len(rs),0);self.assertEqual(len(re),1)
        with self.assertRaises(ValueError):audio_ref('../x.wav',['x.wav'],chart='folder/a.osu')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for i in range(6):
                text=chart(i+1)
                if i<2:text=text.replace('BeatmapID:0','BeatmapID:712')
                archive(p/f'{i}.osz',text,audio=f'a{i}'.encode())
            inv=scan(p);rev=review(inv)
            with self.assertRaises(ValueError):freeze(inv,rev)
            ids=[r['record_id'] for r in inv['records'] if r['beatmap_id']=='712']
            rev['decisions'][ids[0]]['revision_role']='primary';rev['decisions'][ids[1]]['revision_role']='alternate'
            f=freeze(inv,rev);verify_frozen(f)
            self.assertEqual(sum(r['human_target'] for r in f['records'] if r['beatmap_id']=='712'),1)
            bad=copy.deepcopy(f);x=next(r for r in bad['records'] if r['split']=='train');y=next(r for r in bad['records'] if r['split']=='test')
            bad['grouping_edges'].append({'left':x['record_id'],'right':y['record_id'],'reason':'reviewed_family'})
            bad['manifest_sha256']=digest({k:v for k,v in bad.items() if k!='manifest_sha256'})
            with self.assertRaises(ValueError):verify_frozen(bad)
            with self.assertRaises(ValueError):verify_training_lineage({'manifest_sha256':bad['manifest_sha256'],'artifact_sha256':'f'*64,'training_record_ids':[x['record_id']]},bad,inventory=inv,review=rev)

    def test_schema_masks_and_tensor(self):
        c=[{'name':'source','start':0,'width':2,'frame_ms':10,'units':'latent','role':'feature','dtype':'float32','availability_mask':'known','padding_mask':'physical'},
           {'name':'known','start':2,'width':1,'frame_ms':10,'units':'bool','role':'availability_mask','dtype':'bool'},
           {'name':'physical','start':3,'width':1,'frame_ms':10,'units':'bool','role':'padding_mask','dtype':'bool'}]
        sig=feature_schema_id(c)
        validate_feature_tensor(np.array([[1.,2.,1.,1.],[np.nan,np.nan,0.,0.]]),c,schema_id=sig)
        with self.assertRaises(ValueError):feature_schema_id([{**c[0],'availability_mask':'source'},*c[1:]])
        with self.assertRaises(ValueError):validate_feature_tensor(np.array([[1.,2.,1.,0.]]),c,schema_id=sig)
        with self.assertRaises(ValueError):validate_feature_tensor(np.array([[1.,2.,.5,1.]]),c,schema_id=sig)
