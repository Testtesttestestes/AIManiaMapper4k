"""CPU-only mechanical sparse prototype; no music or training corpus."""
import copy
import unittest
import torch
from osu_mapper.v6.sparse import SparseFFN,FeedForward
from osu_mapper.v6.logical_batch import actual_routes,router_balance_term


class TestSparse(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261226)
        self.x=torch.randn(3,7,12)
        self.c=torch.randn(3,7,5)
        self.valid=torch.tensor([[True]*7,[True]*4+[False]*3,[False]*7])

    def test_reference_forward_backward_dropless(self):
        for n in (4,6):
            for gated in (False,True):
                for skew in (False,True):
                    m=SparseFFN(12,5,experts=n,gated=gated)
                    if skew:
                        with torch.no_grad():
                            m.router.weight.zero_();m.router.bias.copy_(torch.linspace(2,-2,n))
                    r=copy.deepcopy(m)
                    def run(module,backend):
                        x=self.x.clone().requires_grad_();c=self.c.clone().requires_grad_()
                        o=module(x,c,self.valid,backend=backend)
                        plan=actual_routes([(o.ids,self.valid)],experts=n,top_k=2)
                        self.assertEqual(list(plan.counts),o.counts.tolist())
                        loss=o.residual.square().mean()+.01*router_balance_term(o.probabilities,self.valid,plan)
                        loss.backward()
                        return o,x.grad,c.grad
                    a,g,h=run(m,"sorted"); b,gg,hh=run(r,"dense_reference")
                    self.assertEqual(int(a.counts.sum()),2*int(self.valid.sum()))
                    torch.testing.assert_close(a.residual,b.residual,rtol=1e-5,atol=1e-6)
                    torch.testing.assert_close(a.ids,b.ids)
                    torch.testing.assert_close(g,gg,rtol=1e-5,atol=1e-6)
                    torch.testing.assert_close(h,hh,rtol=1e-5,atol=1e-6)
                    for (_,p),(_,q) in zip(m.named_parameters(),r.named_parameters()):
                        pgrad=torch.zeros_like(p) if p.grad is None else p.grad
                        qgrad=torch.zeros_like(q) if q.grad is None else q.grad
                        torch.testing.assert_close(pgrad,qgrad,rtol=1e-5,atol=1e-6)

    def test_real_task_gradient_without_aux_and_unselected_experts_not_called(self):
        m=SparseFFN(12,5)
        with torch.no_grad():
            m.router.weight.zero_();m.router.bias.copy_(torch.tensor([2.,1.,0.,-1.]))
        calls=[]; handles=[e.register_forward_hook(lambda mod,inp,out,k=k:calls.append((k,len(inp[0])))) for k,e in enumerate(m.experts)]
        try:
            o=m(self.x,self.c,self.valid);o.residual.square().sum().backward()
        finally:
            for hook in handles:hook.remove()
        self.assertEqual(calls,[(0,11),(1,11)])
        self.assertGreater(float(m.router.weight.grad.abs().sum()),0)
        self.assertIsNone(m.experts[2].up.weight.grad)
        self.assertTrue((o.ids[~self.valid]==-1).all())

    def test_stable_ties_batch_padding_and_amp(self):
        m=SparseFFN(12,5).eval()
        with torch.no_grad():m.router.weight.zero_();m.router.bias.zero_()
        before=m.selection_bias.clone()
        a=m(self.x,self.c,self.valid)
        self.assertTrue((a.ids[self.valid]==torch.tensor([0,1])).all())
        self.assertTrue((a.boundary_margin==0).all())
        for i in range(3):
            b=m(self.x[i:i+1],self.c[i:i+1],self.valid[i:i+1])
            torch.testing.assert_close(b.residual,a.residual[i:i+1])
            torch.testing.assert_close(b.ids,a.ids[i:i+1])
        with torch.autocast("cpu",dtype=torch.bfloat16):
            p=m(self.x,self.c,self.valid)
        self.assertEqual(p.probabilities.dtype,torch.float32)
        torch.testing.assert_close(p.weights,a.weights)
        torch.testing.assert_close(m.selection_bias,before)
        self.assertEqual(int(p.counts.sum()),22)

    def test_bias_selection_not_gate_weights_and_allpad(self):
        m=SparseFFN(12,5)
        with torch.no_grad():
            m.router.weight.zero_();m.router.bias.copy_(torch.tensor([2.,1.,0.,-1.]));m.selection_bias.copy_(torch.tensor([0.,0.,4.,0.]))
        a=m(self.x,self.c,self.valid)
        self.assertTrue((a.ids[self.valid]==torch.tensor([2,0])).all())
        expected=torch.tensor([0.,2.]).softmax(0).expand(11,2)
        torch.testing.assert_close(a.weights[self.valid],expected)
        e=m(self.x,self.c,torch.zeros_like(self.valid));e.residual.sum().backward()
        self.assertEqual(int(e.counts.sum()),0);self.assertEqual(float(e.residual.abs().sum()),0)
        bad=self.x.clone();bad[0,0,0]=float("nan")
        with self.assertRaises(ValueError):m(bad,self.c,self.valid)

    def test_dense_width_and_gated_comparator(self):
        d=12; m=SparseFFN(d,5)
        dense=FeedForward(d,4*d)
        # Linear matrix arithmetic only, excludes bias/router/dispatch.
        linear=lambda ff:ff.up.weight.numel()+ff.down.weight.numel()
        self.assertEqual(linear(dense),linear(m.shared)+2*linear(m.experts[0]))
        gated=FeedForward(d,32,gated=True)
        self.assertEqual(linear(dense),linear(gated))
