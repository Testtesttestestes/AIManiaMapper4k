"""Neutral sampler and explicitly capped conditional corrections (G0.12).

Base probabilities are caller-provided from a frozen eligible population. This
module does not manufacture extra maps, synthesize targets or rebalance SR.
Every correction is auditable at the final joint sampler x head-weight level.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np


def _prob(p) -> np.ndarray:
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=1 or not p.size or not np.isfinite(p).all() or (p<0).any() or not math.isclose(float(p.sum()),1,abs_tol=1e-10):
        raise ValueError('population probabilities must be nonnegative and sum to one')
    return p


def _groups(parent,n):
    if len(parent)!=n:raise ValueError('parent length mismatch')
    g=defaultdict(list)
    for i,k in enumerate(parent):
        if not isinstance(k,str) or not k:raise ValueError('explicit nonempty parent identity required')
        g[k].append(i)
    return g


def conditional_boost(base, parent, eligible, *, delta: float=0., max_ratio: float=1.25) -> np.ndarray:
    p=_prob(base); groups=_groups(parent,len(p)); m=np.asarray(eligible)
    if m.shape!=p.shape or m.dtype!=np.bool_ or not math.isfinite(delta) or delta<0 or not math.isfinite(max_ratio) or max_ratio<1:
        raise ValueError('invalid conditional correction')
    out=p.copy()
    for idx in groups.values():
        orig=p[idx]; mass=orig.sum()
        if mass==0:continue
        correction=1+delta*m[idx]
        weighted=orig*correction
        out[idx]=weighted*(mass/weighted.sum())
    selected=p>0
    if np.any(out[selected]/p[selected]>max_ratio+1e-10):
        raise ValueError('conditional boost exceeds final sampler density ratio cap')
    return _prob(out)


def head_exposure(base, sample, weight, valid, parent, *, max_joint_ratio: float=1.25) -> dict:
    """Population ratio-of-masses diagnostic, not realized normalized update mass or gradient budget.

    Normalize probability only over valid targets, then measure combined ratio.

    This is exact for a discrete population with one target unit per atom; for
    variable event counts pass atoms/weights at the chosen target granularity.
    No baseline support -> no concentration ratio, reported as N/A or rejected
    if a new eligible atom is introduced without support.
    """
    p,q=_prob(base),_prob(sample);w=np.asarray(weight,dtype=np.float64);m=np.asarray(valid)
    if p.shape!=q.shape or p.shape!=w.shape or p.shape!=m.shape or m.dtype!=np.bool_ or not np.isfinite(w).all() or (w<0).any() or not math.isfinite(max_joint_ratio) or max_joint_ratio<1:
        raise ValueError('invalid effective exposure inputs')
    groups=_groups(parent,len(p));b=p*m; e=q*w*m
    if np.any((b==0)&(e>0)):raise ValueError('new unsupported supervised target')
    if b.sum()==0:
        return {'support':0,'joint_max_ratio':None,'ess':None,'parent_ess':None,'base_ess':None,'base_parent_ess':None}
    if e.sum()==0:raise ValueError('all supported target exposure was removed')
    b=b/b.sum();e=e/e.sum();ratio=float((e[b>0]/b[b>0]).max())
    if ratio>max_joint_ratio+1e-10:raise ValueError('combined normalized sampler/head weight exceeds cap')
    gp=np.array([e[i].sum() for i in groups.values()]); gb=np.array([b[i].sum() for i in groups.values()])
    return {'support':int((e>0).sum()),'joint_max_ratio':ratio,'ess':float(1/np.square(e).sum()),
            'parent_ess':float(1/np.square(gp).sum()),'base_ess':float(1/np.square(b).sum()),'base_parent_ess':float(1/np.square(gb).sum())}


def realized_head_exposure(batches,weight,valid,parent) -> dict:
    """Mean of actual per-update normalized target mass, with repeated atoms.

    Atom IDs must represent the intended target granularity. This measures
    realized objective coefficients, not gradient norm or artistic preference.
    """
    w=np.asarray(weight,dtype=np.float64);m=np.asarray(valid)
    if w.ndim!=1 or not w.size or m.shape!=w.shape or m.dtype!=np.bool_ or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('invalid realized exposure inputs')
    groups=_groups(parent,len(w));tot=np.zeros(len(w));support=0;empty=0;units=0
    for batch in batches:
        ids=np.asarray(batch)
        if ids.size==0:empty+=1;continue
        if ids.ndim!=1 or ids.dtype.kind not in ('i','u') or (ids<0).any() or (ids>=len(w)).any():raise ValueError('invalid sampled target index')
        actual=w[ids]*m[ids];total=actual.sum()
        if total==0:empty+=1;continue
        np.add.at(tot,ids,actual/total);support+=1;units+=int((actual>0).sum())
    if not support:return {'valid_updates':0,'empty_updates':empty,'valid_units':0,'mass':None,'parent_mass':None,'ess':None}
    mass=tot/support;parent_mass={k:float(mass[idx].sum()) for k,idx in groups.items()}
    return {'valid_updates':support,'empty_updates':empty,'valid_units':units,'mass':mass,'parent_mass':parent_mass,'ess':float(1/np.square(mass).sum())}
