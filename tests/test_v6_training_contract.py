"""Synthetic actual PyTorch gradient tests for logical-batch invariance."""
import unittest
import torch
from osu_mapper.v6.logical_batch import head_denominator, head_term, actual_routes, router_balance_term, UpdateClock


class TestLogicalBatch(unittest.TestCase):
    def test_unequal_microbatches_have_same_update(self):
        x=torch.tensor([1.,2.,3.,4.,5.,6.,7.,8.,9.,10.])
        y=torch.tensor([1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.])
        w=torch.tensor([4.,1.,1.,0.,1.,1.,1.,1.,1.,1.]); m=torch.tensor([True,True,True,True,False,True,True,True,True,True])
        def go(parts,ddp=False):
            p=torch.nn.Parameter(torch.tensor(.13)); opt=torch.optim.AdamW([p],lr=.01)
            den=head_denominator([(w[i],m[i]) for i in parts]); logs=[]
            for i in parts:
                loss=(p*x[i]-y[i]).square()
                t=head_term(loss,w[i],m[i],den,world_size=len(parts) if ddp else 1)
                if ddp:t=t/len(parts)  # Simulate DDP's final average; not actual distributed transport.
                logs.append(float(t));t.backward()
            grad=p.grad.detach().clone(); opt.step()
            return sum(logs),grad,p.detach(),opt.state[p]['exp_avg'].detach(),opt.state[p]['exp_avg_sq'].detach()
        full=go([slice(None)]); micro=go([slice(0,1),slice(1,None)])
        ddp=go([slice(0,1),slice(1,None)],ddp=True)
        for res in (micro,ddp):
            self.assertAlmostEqual(full[0],res[0],places=6)
            for a,b in zip(full[1:],res[1:]):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)

    def test_zero_and_invalid_masks(self):
        p=torch.tensor([2.,3.],requires_grad=True); w=torch.ones(2); m=torch.zeros(2,dtype=torch.bool)
        self.assertEqual(head_denominator([(w,m)]),0)
        head_term(p.square(),w,m,0).backward();torch.testing.assert_close(p.grad,torch.zeros_like(p))
        with self.assertRaises(ValueError): head_term(p.square(),w,~m,1)
        with self.assertRaises(ValueError): head_denominator([(torch.tensor([float('nan'),1.]),m)])
        with self.assertRaises(ValueError): head_denominator([(w,m.float())])

    def test_top_two_actual_route_counts_and_global_balance(self):
        ids=torch.tensor([[0,1],[0,2],[2,3],[2,3],[-1,-1]])
        valid=torch.tensor([True,True,True,True,False])
        plan=actual_routes([(ids[:2],valid[:2]),(ids[2:],valid[2:])],experts=4,top_k=2)
        self.assertEqual(plan.counts,(2,1,3,2));self.assertEqual(plan.valid_tokens,4)
        logits0=torch.tensor([[.9,.8,.2,.1],[.81,.1,.79,.2],[.1,.2,.9,.8],[.2,.1,.7,.9],[0.,0.,0.,0.]])
        def solve(parts):
            l=logits0.clone().requires_grad_(); out=[]
            for i in parts:
                term=router_balance_term(l[i].softmax(-1),valid[i],plan);out.append(float(term));term.backward()
            return sum(out),l.grad
        a,g=solve([slice(None)]);b,h=solve([slice(0,2),slice(2,None)])
        self.assertAlmostEqual(a,b,places=6);torch.testing.assert_close(g,h,rtol=1e-6,atol=1e-7)
        with self.assertRaises(ValueError):actual_routes([(torch.tensor([[0,0]]),torch.tensor([True]))],experts=4,top_k=2)
        p=torch.zeros((1,4),requires_grad=True);m=torch.tensor([False]);empty=actual_routes([(torch.tensor([[-1,-1]]),m)],experts=4,top_k=2)
        router_balance_term(p,m,empty).backward();torch.testing.assert_close(p.grad,torch.zeros_like(p))

    def test_scaler_skip_does_not_advance_side_effects(self):
        p=torch.nn.Parameter(torch.tensor([1.])); opt=torch.optim.AdamW([p],lr=.01)
        scaler=torch.amp.GradScaler('cpu',init_scale=65536.)
        clock=UpdateClock();calls=[];cb=lambda:calls.append('successful')
        scaler.scale(p.square().sum()).backward()
        self.assertTrue(clock.finish(opt,valid_support=1,scaler=scaler,max_grad_norm=1.,callbacks=[cb]))
        before=p.detach().clone(); opt_step=opt.state[p]['step'].clone(); scale=scaler.get_scale()
        scaler.scale((p*float('inf')).sum()).backward()
        self.assertFalse(clock.finish(opt,valid_support=1,scaler=scaler,max_grad_norm=1.,callbacks=[cb]))
        torch.testing.assert_close(p,before); torch.testing.assert_close(opt.state[p]['step'],opt_step)
        self.assertLess(scaler.get_scale(),scale);self.assertEqual(calls,['successful']);self.assertEqual(clock.state_dict(),{'attempted':2,'successful':1})
        restored=UpdateClock();restored.load_state_dict(clock.state_dict());self.assertEqual(restored.state_dict(),clock.state_dict())
