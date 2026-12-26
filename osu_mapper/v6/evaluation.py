"""Independent reference-chart geometry metrics, not an aesthetic score.

Every tolerance is in physical milliseconds; matching is one-to-one within
lane and event type. Empty/no-support ratios are None, not fabricated successes.
"""
from __future__ import annotations

from importlib.metadata import version
import math
from bisect import bisect_left,bisect_right
from typing import Iterable
import numpy as np

from osu_mapper.hybrid.metrics import match_times
from osu_mapper.hybrid.beatmap import ManiaMap, map_to_osu_text
from .events import Event, validate, onset_groups, to_notes


def _counts(tp: int, n_pred: int, n_ref: int) -> dict:
    return {'matched':tp,'predicted':n_pred,'reference':n_ref,
            'precision':tp/n_pred if n_pred else None,'recall':tp/n_ref if n_ref else None,
            'f1':2*tp/(n_pred+n_ref) if n_pred+n_ref else None}


def _optimal_pairs(pred,ref,tol,*,joint_release=False):
    """Sparse monotone maximum-cardinality/minimum-error matching.

    Same-lane non-overlapping LN endpoints and starts are both ordered:
    crossing feasible pairs can be uncrossed without losing feasibility or
    increasing L1 cost. A Fenwick prefix-max DP handles only tolerance edges.
    """
    starts=[e.start_ms for e in ref]
    nodes=[]; tree=[-1]*(len(ref)+1)
    def better(a,b):
        if a<0:return b
        if b<0:return a
        return a if (-nodes[a][0],nodes[a][1],a)<=(-nodes[b][0],nodes[b][1],b) else b
    def query(k):
        best=-1
        while k:
            best=better(best,tree[k]);k-=k&-k
        return best
    for i,e in enumerate(pred):
        updates=[]
        for j in range(bisect_left(starts,e.start_ms-tol),bisect_right(starts,e.start_ms+tol)):
            r=ref[j]; ds=abs(e.start_ms-r.start_ms);de=abs(e.end_ms-r.end_ms)
            if joint_release and de>tol:continue
            prev=query(j)
            count,cost=(0,0) if prev<0 else nodes[prev][:2]
            nodes.append((count+1,cost+ds+(de if joint_release else 0),i,j,prev))
            updates.append((j+1,len(nodes)-1))
        # Delaying updates prevents matching a prediction twice.
        for k,node in updates:
            while k<len(tree):
                tree[k]=better(tree[k],node);k+=k&-k
    best=query(len(ref));pairs=[]
    while best>=0:
        _,_,i,j,best=nodes[best];pairs.append((i,j))
    return list(reversed(pairs))


def geometry(predicted: Iterable[Event], reference: Iterable[Event], *, tolerances=(0,5,10,20)) -> dict:
    pred,ref=validate(predicted),validate(reference)
    if not tolerances or any(type(t) is not int or t<0 for t in tolerances) or len(set(tolerances))!=len(tolerances):
        raise ValueError('invalid timing tolerances')
    pset={(e.start_ms,e.lane,e.end_ms,e.kind) for e in pred};rset={(e.start_ms,e.lane,e.end_ms,e.kind) for e in ref}
    rep={'exact_event':_counts(len(pset&rset),len(pred),len(ref)),'tolerances':{}}
    pg,rg=onset_groups(pred),onset_groups(ref)
    for t in tolerances:
        starts,releases,joint_releases,joint_starts=[],[],[],[]
        for lane in range(4):
            for kind in ('tap','ln'):
                pa=[e for e in pred if e.lane==lane and e.kind==kind]; ra=[e for e in ref if e.lane==lane and e.kind==kind]
                pairs=_optimal_pairs(pa,ra,t)
                starts.extend(abs(pa[i].start_ms-ra[j].start_ms) for i,j in pairs)
                if kind=='ln':
                    releases.extend(abs(pa[i].end_ms-ra[j].end_ms) for i,j in pairs)
                    joint=_optimal_pairs(pa,ra,t,joint_release=True)
                    joint_releases.extend(abs(pa[i].end_ms-ra[j].end_ms) for i,j in joint)
                    joint_starts.extend(abs(pa[i].start_ms-ra[j].start_ms) for i,j in joint)
        chords=0
        for masks in sorted({(x.lane_mask,x.ln_mask) for x in (*pg,*rg)}):
            p=np.array([x.start_ms for x in pg if (x.lane_mask,x.ln_mask)==masks]);r=np.array([x.start_ms for x in rg if (x.lane_mask,x.ln_mask)==masks])
            chords+=len(match_times(p,r,t))
        np_ln=sum(e.kind=='ln' for e in pred);nr_ln=sum(e.kind=='ln' for e in ref)
        rep['tolerances'][str(t)]={'typed_lane_onset':_counts(len(starts),len(pred),len(ref)),
                                  'complete_chord_mask':_counts(chords,len(pg),len(rg)),
                                  'ln_onset_and_release':_counts(len(joint_releases),np_ln,nr_ln),
                                  'matched_joint_ln_release_mae_ms':float(np.mean(joint_releases)) if joint_releases else None,
                                  'matched_joint_ln_start_mae_ms':float(np.mean(joint_starts)) if joint_starts else None,
                                  'matched_start_mae_ms':float(np.mean(starts)) if starts else None,
                                  'matched_ln_release_mae_ms':float(np.mean(releases)) if releases else None,
                                  'matched_ln_onsets':len(releases)}
    return rep


def actual_stars(events: Iterable[Event], template: ManiaMap) -> dict:
    """Use rosu directly; no fallback formula or clipping. Record package version."""
    import rosu_pp_py
    chart=ManiaMap(notes=to_notes(events),timing_points=template.timing_points,keys=4,
                   overall_difficulty=template.overall_difficulty,hp_drain=template.hp_drain,metadata=template.metadata)
    parsed=rosu_pp_py.Beatmap(content=map_to_osu_text(chart))
    stars=float(rosu_pp_py.Difficulty(mods=0).calculate(parsed).stars)
    if not math.isfinite(stars) or stars<0:raise ValueError('invalid rosu difficulty')
    return {'stars':stars,'calculator':'rosu-pp-py','version':version('rosu-pp-py'),'mods':0}
