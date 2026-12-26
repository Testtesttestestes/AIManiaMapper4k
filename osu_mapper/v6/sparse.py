"""Isolated pre-gate G2 mechanical prototype, not a trained V6 model.

Shared + real dropless routed Top-2 experts. Dense-all is only a correctness
reference. Routing consumes a caller's event representation and independently
provided context; no genre/technique labels, no request-time balancing.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


class FeedForward(nn.Module):
    """Common dense comparator and expert transform."""
    def __init__(self, d: int, width: int, *, gated: bool = False):
        super().__init__()
        if type(d) is not int or type(width) is not int or min(d,width) < 1:
            raise ValueError("positive dimensions required")
        self.gated = gated
        self.up = nn.Linear(d, width*(2 if gated else 1))
        self.down = nn.Linear(width,d)

    def forward(self, x):
        u = self.up(x)
        if self.gated:
            a,b = u.chunk(2,dim=-1)
            u = F.gelu(a)*b
        else:
            u = F.gelu(u)
        return self.down(u)


@dataclass
class RoutedOutput:
    residual: torch.Tensor
    ids: torch.Tensor          # -1 for padding
    weights: torch.Tensor      # FP32, zero for padding
    probabilities: torch.Tensor # full unbiased probability for balance
    boundary_margin: torch.Tensor # biased kth - (k+1), zero outside valid
    counts: torch.Tensor       # detached number of actual assignments


class SparseFFN(nn.Module):
    """E4/top2 initial prototype; E6/top2 supported as comparator.

    `context` is separate from hidden; the caller must supply identical
    canonical phrase/time/control context for comparable replay. The shared
    path and 2 routed width-d branches match ordinary dense width-4d active
    matrix arithmetic, excluding router and dispatch overhead. For gated FFNs
    compare separately by actual multiply counts.
    """
    def __init__(self, d: int, context_dim: int, *, experts: int = 4,
                 routed_width: int | None = None, shared_width: int | None = None,
                 gated: bool = False):
        super().__init__()
        if any(type(n) is not int for n in (d,context_dim,experts)) or d < 1 or context_dim < 0 or experts < 3:
            raise ValueError("invalid dimensions/experts")
        self.d,self.context_dim,self.n_experts = d,context_dim,experts
        self.router = nn.Linear(d+context_dim,experts)
        self.shared = FeedForward(d,2*d if shared_width is None else shared_width,gated=gated)
        self.experts = nn.ModuleList(FeedForward(d,d if routed_width is None else routed_width,gated=gated) for _ in range(experts))
        self.register_buffer("selection_bias",torch.zeros(experts,dtype=torch.float32))

    def forward(self, hidden: torch.Tensor, context: torch.Tensor, valid: torch.Tensor,
                *, backend: str = "sorted") -> RoutedOutput:
        if backend not in {"sorted","dense_reference"}:
            raise ValueError("unknown dispatch backend")
        if (hidden.ndim < 2 or hidden.shape[-1]!=self.d or context.shape!=(*hidden.shape[:-1],self.context_dim) or
            valid.shape!=hidden.shape[:-1] or valid.dtype!=torch.bool or hidden.device!=context.device or
            valid.device!=hidden.device or not hidden.is_floating_point() or not context.is_floating_point()):
            raise ValueError("hidden/context/mask mismatch")
        x,c = hidden[valid],context[valid]
        if not torch.isfinite(x).all() or not torch.isfinite(c).all() or not torch.isfinite(self.selection_bias).all():
            raise ValueError("nonfinite valid input or router bias")
        # Autocast must not quantise the router scores. FP32 weights are used
        # even when the expert compute is under AMP.
        with torch.autocast(device_type=hidden.device.type,enabled=False):
            z = F.linear(torch.cat([x.float(),c.float()],dim=-1),self.router.weight.float(),self.router.bias.float())
            if not torch.isfinite(z).all(): raise ValueError("nonfinite router scores")
            biased = z + self.selection_bias.float()
            if not torch.isfinite(biased).all(): raise ValueError("nonfinite biased scores")
            ranked = torch.argsort(biased,dim=-1,descending=True,stable=True)
            selected = ranked[:,:2]
            w = torch.softmax(z.gather(1,selected),dim=-1)
            p = torch.softmax(z,dim=-1)
            margin = biased.gather(1,ranked[:,1:2])[:,0]-biased.gather(1,ranked[:,2:3])[:,0]
        nnz = x.shape[0]
        counts = torch.bincount(selected.reshape(-1),minlength=self.n_experts)
        shared = self.shared(x)
        if backend == "dense_reference":
            dense = torch.stack([f(x) for f in self.experts],dim=1)
            routed = dense.gather(1,selected[...,None].expand(-1,-1,self.d))
        else:
            # Sort slots once, copy each selected output into unique slots.
            # No capacity factor, no drop, and no repeated CUDA scatter-adds.
            order = torch.argsort(selected.reshape(-1),stable=True)
            slots = shared.new_zeros((nnz*2,self.d))
            chunks=[]
            start=0
            for expert, count in zip(self.experts,counts.tolist()):
                if count:
                    slot_ids=order[start:start+count]
                    values=expert(x.index_select(0,slot_ids//2))
                    chunks.append(values.to(slots.dtype))
                start+=count
            if chunks:slots=slots.index_copy(0,order,torch.cat(chunks,dim=0))
            routed=slots.reshape(nnz,2,self.d)
        mix = (routed.float()*w[...,None]).sum(dim=1)
        real = (shared.float()+mix).to(hidden.dtype)
        # Scatter into true positions and leave padding outputs / route logits zero.
        residual = torch.zeros_like(hidden); residual[valid]=real
        ids = torch.full((*valid.shape,2),-1,dtype=torch.long,device=hidden.device); ids[valid]=selected
        weights = z.new_zeros((*valid.shape,2)); weights[valid]=w
        probs = z.new_zeros((*valid.shape,self.n_experts)); probs[valid]=p
        margins = z.new_zeros(valid.shape); margins[valid]=margin
        return RoutedOutput(residual,ids,weights,probs,margins,counts)
