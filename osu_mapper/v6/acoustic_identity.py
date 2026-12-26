"""Chromaprint candidate screening, never automatic human/source approval."""
from collections import Counter, defaultdict
import numpy as np

_POP=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
_MASKS=(0x0000ffff,0xffff0000,0x55555555,0xaaaaaaaa)

def distance(a,b,offset):
    """Mean fraction of different bits over a common interval, signed offset."""
    a=np.asarray(a,dtype='<u4');b=np.asarray(b,dtype='<u4')
    i=max(0,-offset);j=max(0,offset);n=min(len(a)-i,len(b)-j)
    if n<=0:return None
    d=(a[i:i+n]^b[j:j+n]).view(np.uint8)
    return {'offset_frames':int(offset),'frames':int(n),'coverage_shorter':n/min(len(a),len(b)),'bit_error':float(_POP[d].mean()/8)}

def acoustic_candidates(fingerprints, *, stride=12, min_frames=80, max_code_hits=100, min_votes=6):
    """Candidate-only signed alignment using four 16-bit projections.
    Strided reference positions and every query position, no same-record matches.
    High-frequency codes skipped; this is a heuristic, not exhaustive clearance.
    """
    refs={k:np.asarray(v,dtype='<u4') for k,v in sorted(fingerprints.items())}
    idx=defaultdict(list)
    for k,a in refs.items():
        for i in range(0,len(a),stride):
            v=int(a[i])
            for j,m in enumerate(_MASKS):idx[(j,v&m)].append((k,i))
    idx={key:rows for key,rows in idx.items() if len(rows)<=max_code_hits}
    for k,a in refs.items():
        votes=Counter()
        for i,v in enumerate(a):
            v=int(v)
            for j,m in enumerate(_MASKS):
                for other,t in idx.get((j,v&m),()):
                    if other>k:votes[(other,t-i)]+=1
        by=defaultdict(list)
        for (other,off),count in votes.items():
            if count>=min_votes:by[other].append((count,off))
        for other,opts in by.items():
            best=None
            tested=set()
            for count,off in sorted(opts,reverse=True)[:6]:
                for shift in range(off-2,off+3):
                    if shift in tested:continue
                    tested.add(shift)
                    x=distance(a,refs[other],shift)
                    if x and x['frames']>=min_frames and x['coverage_shorter']>=.5:
                        if best is None or x['bit_error']<best['bit_error']:best=x
            if best and best['bit_error']<=.25:
                yield {'left':k,'right':other,**best,'evidence':'chromaprint_candidate_only'}
