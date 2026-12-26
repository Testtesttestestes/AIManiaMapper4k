"""G1 pre-gate factorized event-decision prototype.

Stages must be called in order: previous decision history -> next frame/stop ->
exact sub-ms -> legal joint mask -> types -> releases. Teacher choices may
condition *later* stages only. It is not a sampler or a complete trained model.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .context import AudioContext, position_ms


def masked_logits(z: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    if allowed.dtype!=torch.bool or allowed.shape!=z.shape or not allowed.any(-1).all():
        raise ValueError("each decision needs at least one legal option")
    if not torch.isfinite(z[allowed]).all(): raise ValueError("nonfinite valid logits")
    return z.masked_fill(~allowed,-torch.inf)


def select_memory(memory, index):
    if index.dtype!=torch.long or index.ndim!=2 or index.shape[0]!=memory.shape[0] or ((index<0)|(index>=memory.shape[1])).any():
        raise ValueError("invalid chosen frame")
    return memory.gather(1,index[...,None].expand(-1,-1,memory.shape[-1]))


class EventDecoder(nn.Module):
    """Dense baseline mechanical skeleton: joint 15-way mask and exact-ms heads.

    A stop class means window_end or EOS according to physical context, never
    a learned claim that the actual song is shorter. Frame/offset legality is
    passed explicitly from grammar/physical domain (no fixed density floors).
    """
    def __init__(self, history_dim: int, d: int=64, heads: int=4, layers: int=2, frame_ms: int=10):
        super().__init__()
        if history_dim<1 or d%heads or d%2 or frame_ms<1:raise ValueError("invalid decoder dimensions")
        self.d,self.frame_ms,self.history_dim=d,frame_ms,history_dim
        self.history=nn.Linear(history_dim,d)
        layer=nn.TransformerEncoderLayer(d,heads,4*d,dropout=0.,batch_first=True,norm_first=True)
        self.sequence=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.cross=nn.MultiheadAttention(d,heads,dropout=0.,batch_first=True)
        self.norm=nn.LayerNorm(d)
        self.pointer=nn.Linear(d,d);self.stop=nn.Linear(d,1)
        self.timing=nn.Linear(2*d,d)
        self.sub=nn.Linear(d,frame_ms);self.sub_emb=nn.Embedding(frame_ms,d)
        self.joint=nn.Linear(d,15);self.mask_emb=nn.Embedding(16,d)
        self.types=nn.Linear(d,4*2)
        self.release_query=nn.Linear(d,4*d)
        self.release_at_end=nn.Linear(d,4)
        self.release_sub=nn.Linear(2*d,frame_ms) # exact EOS is its separate release class

    def queries(self, audio: AudioContext, history: torch.Tensor, previous_ms: torch.Tensor, valid: torch.Tensor):
        if history.shape!=(*valid.shape,self.history_dim) or valid.ndim!=2 or valid.dtype!=torch.bool or previous_ms.shape!=valid.shape or previous_ms.dtype!=torch.long:
            raise ValueError("invalid history/query mask")
        if not valid[:,0].all() or (valid[:,1:] & ~valid[:,:-1]).any() or not torch.isfinite(history[valid]).all():
            raise ValueError("query sequence must be finite with trailing padding only")
        h=(self.history(history.masked_fill(~valid[...,None],0))+position_ms(previous_ms.masked_fill(~valid,0),self.d).to(history.dtype)).masked_fill(~valid[...,None],0)
        Q=history.shape[1]
        causal=torch.ones(Q,Q,dtype=torch.bool,device=h.device).triu(diagonal=1)
        for layer in self.sequence.layers:
            h=layer(h,src_mask=causal,src_key_padding_mask=~valid).masked_fill(~valid[...,None],0)
        phrase=audio.phrases.masked_fill(~audio.phrase_valid[...,None],0)
        a,_=self.cross(h,phrase,phrase,key_padding_mask=~audio.phrase_valid,need_weights=False)
        return self.norm(h+a).masked_fill(~valid[...,None],0)

    def next_frame(self, q: torch.Tensor, audio: AudioContext, allowed: torch.Tensor, may_stop: torch.Tensor):
        """One distribution over physical coarse frame indices plus stop."""
        if allowed.shape!=(*q.shape[:-1],audio.frames.shape[1]) or may_stop.shape!=q.shape[:-1] or may_stop.dtype!=torch.bool:
            raise ValueError("invalid next-frame mask")
        memory=audio.frames.masked_fill(~audio.frame_valid[...,None],0)
        z=self.pointer(q)@memory.transpose(1,2)/math.sqrt(self.d)
        return masked_logits(torch.cat((z,self.stop(q)),dim=-1),
            torch.cat((allowed & audio.frame_valid[:,None,:],may_stop[...,None]),dim=-1))

    def onset_offset(self,q: torch.Tensor,audio: AudioContext,chosen_frame: torch.Tensor, allowed: torch.Tensor):
        local=audio.local_indices(chosen_frame,self.frame_ms)
        memory=select_memory(audio.frames,local)
        h=F.gelu(self.timing(torch.cat((q,memory),dim=-1)))
        return h,masked_logits(self.sub(h),allowed)

    def joint_mask(self,h: torch.Tensor,sub_ms: torch.Tensor,allowed: torch.Tensor):
        if sub_ms.dtype!=torch.long or sub_ms.shape!=h.shape[:-1] or ((sub_ms<0)|(sub_ms>=self.frame_ms)).any():
            raise ValueError("invalid selected sub-ms")
        state=h+self.sub_emb(sub_ms)
        return state,masked_logits(self.joint(state),allowed)

    def lane_types(self,h: torch.Tensor,chosen_mask: torch.Tensor):
        """Per selected lane tap/LN. Caller masks nonmembers out of loss."""
        if chosen_mask.dtype!=torch.long or chosen_mask.shape!=h.shape[:-1] or ((chosen_mask<1)|(chosen_mask>15)).any():
            raise ValueError("chosen mask is not one of 15 nonempty masks")
        state=h+self.mask_emb(chosen_mask)
        members=(chosen_mask[...,None] & (1<<torch.arange(4,device=h.device)))!=0
        return state,self.types(state).reshape(*h.shape[:-1],4,2),members

    def release_frames(self,h: torch.Tensor,audio: AudioContext,allowed: torch.Tensor,may_end_at_eos: torch.Tensor):
        """Per-lane release frame or exact end-of-audio; called only for LN members.

        For inactive lanes caller provides a harmless valid dummy class and masks
        its loss. No release label crosses the physical EOS.
        """
        r=self.release_query(h).reshape(*h.shape[:-1],4,self.d)
        memory=audio.frames.masked_fill(~audio.frame_valid[...,None],0)
        z=torch.einsum("bqld,btd->bqlt",r,memory)/math.sqrt(self.d)
        if allowed.shape!=z.shape or may_end_at_eos.shape!=z.shape[:-1]:raise ValueError("invalid release frame mask")
        return r,masked_logits(torch.cat((z,self.release_at_end(h)[...,None]),-1),
            torch.cat((allowed & audio.frame_valid[:,None,None,:],may_end_at_eos[...,None]),-1))

    def release_offset(self,r: torch.Tensor,audio: AudioContext,chosen: torch.Tensor,allowed: torch.Tensor):
        if chosen.dtype!=torch.long or chosen.shape!=r.shape[:-1]:raise ValueError("invalid release choice")
        B,Q,L=chosen.shape
        idx=audio.local_indices(chosen,self.frame_ms).reshape(B,Q*L)
        mem=select_memory(audio.frames,idx).reshape(B,Q,L,self.d)
        if not audio.frame_valid.gather(1,idx).all():raise ValueError("chosen release frame is padding")
        return masked_logits(self.release_sub(torch.cat((r,mem),-1)),allowed)


    def selected_release_frames(self,h: torch.Tensor,audio: AudioContext,ln_members: torch.Tensor,
                                allowed: torch.Tensor,may_end_at_eos: torch.Tensor):
        """Compute only true LN rows, avoiding B*Q*4*T logits for inactive lanes.

        allowed is [N,T] in local memory order, N=sum(ln_members); rows
        follow nonzero(ln_members). No dummy lane targets or masked loss.
        """
        if ln_members.dtype!=torch.bool or ln_members.shape!=(*h.shape[:-1],4):
            raise ValueError("invalid LN membership")
        ids=ln_members.nonzero(as_tuple=False)
        B,Q,L=ids.unbind(-1)
        r=self.release_query(h).reshape(*h.shape[:-1],4,self.d)[B,Q,L]
        if allowed.shape!=(len(ids),audio.frames.shape[1]) or may_end_at_eos.shape!=(len(ids),) or may_end_at_eos.dtype!=torch.bool:
            raise ValueError("invalid selected release mask")
        # Group by song, not by LN row: never duplicate the whole T*D memory.
        memory=audio.frames.masked_fill(~audio.frame_valid[...,None],0)
        z=r.new_zeros((len(ids),memory.shape[1]))
        for b in range(memory.shape[0]):
            rows=(B==b).nonzero(as_tuple=True)[0]
            if len(rows):
                values=r[rows]@memory[b].transpose(0,1)/math.sqrt(self.d)
                z=z.index_copy(0,rows,values.to(z.dtype))
        eos=self.release_at_end(h)[B,Q,L]
        logits=masked_logits(torch.cat((z,eos[:,None]),-1),
            torch.cat((allowed & audio.frame_valid[B],may_end_at_eos[:,None]),-1))
        return ids,r,logits

    def selected_release_offset(self,ids,r,audio: AudioContext,absolute: torch.Tensor,allowed: torch.Tensor):
        if ids.dtype!=torch.long or ids.shape!=(len(r),3) or absolute.dtype!=torch.long or absolute.shape!=(len(r),):
            raise ValueError("invalid selected release coordinates")
        ids_frame=audio.absolute_frame_ids(self.frame_ms)
        b=ids[:,0]
        if (b<0).any() or (b>=len(ids_frame)).any() or (absolute<0).any():
            raise ValueError("invalid selected release batch or frame")
        # Group searches by song; do not materialize N copies of T timestamps.
        local=torch.empty_like(absolute)
        for bi in range(len(ids_frame)):
            rows=(b==bi).nonzero(as_tuple=True)[0]
            if len(rows):
                grid=ids_frame[bi].masked_fill(~audio.frame_valid[bi],torch.iinfo(torch.long).max)
                loc=torch.searchsorted(grid.contiguous(),absolute[rows].contiguous()).clamp_max(grid.numel()-1)
                if not (audio.frame_valid[bi,loc] & (ids_frame[bi,loc]==absolute[rows])).all():
                    raise ValueError("selected release outside visible memory")
                local[rows]=loc
        mem=audio.frames[b,local]
        return masked_logits(self.release_sub(torch.cat((r,mem),-1)),allowed)


    def pointer_loss(self,q: torch.Tensor,audio: AudioContext,allowed,absolute_target: torch.Tensor,
                     may_stop: torch.Tensor,query_valid: torch.Tensor,*,query_block=64,frame_block=2048):
        """Valid event rows only, absolute targets (-1=stop), exact blocked CE.

        allowed is [B,Q,T] in local memory order, or pure callback
        (batch_id, original_query_ids, absolute_frame_ids)->Boolean block.
        Padded memory is masked here irrespective of the caller.
        """
        if absolute_target.shape!=q.shape[:-1] or absolute_target.dtype!=torch.long or query_valid.shape!=absolute_target.shape or query_valid.dtype!=torch.bool or may_stop.shape!=absolute_target.shape or may_stop.dtype!=torch.bool:
            raise ValueError("invalid pointer loss inputs")
        if not callable(allowed) and (allowed.dtype!=torch.bool or allowed.shape!=(*q.shape[:-1],audio.frames.shape[1])):
            raise ValueError("invalid local pointer masks")
        ids=audio.absolute_frame_ids(self.frame_ms);pieces=[]
        projected=self.pointer(q);stop=self.stop(q).squeeze(-1)
        for b in range(q.shape[0]):
            rows=query_valid[b].nonzero(as_tuple=True)[0]
            if not len(rows):continue
            target=_absolute_targets(ids[b],audio.frame_valid[b],absolute_target[b,rows])
            memory=audio.frames[b].masked_fill(~audio.frame_valid[b,:,None],0)
            def legal(q0,q1,t0,t1,b=b,rows=rows):
                rr=rows[q0:q1];ff=ids[b,t0:t1]
                mask=allowed(b,rr,ff) if callable(allowed) else allowed[b,rr,t0:t1]
                return mask & audio.frame_valid[b,None,t0:t1]
            pieces.append(blocked_pointer_nll(projected[b,rows],memory,legal,target,stop[b,rows],may_stop[b,rows],
                                              query_block=query_block,frame_block=frame_block))
        return torch.cat(pieces) if pieces else q.reshape(-1,q.shape[-1])[:0].float().sum(-1)

    def selected_release_loss(self,h: torch.Tensor,audio: AudioContext,ln_members: torch.Tensor,
                              allowed,absolute_target: torch.Tensor,may_end_at_eos: torch.Tensor,*,query_block=64,frame_block=2048):
        """Exact blocked CE for selected LN members only; -1 is EOS.

        allowed is [B,Q,4,T] local mask or pure callback
        (batch_id, original_query_ids, lane_ids, absolute_frame_ids)->Boolean block.
        Return member indices, projected rows, and unreduced loss in row order.
        """
        if ln_members.dtype!=torch.bool or ln_members.shape!=(*h.shape[:-1],4) or absolute_target.shape!=ln_members.shape or absolute_target.dtype!=torch.long or may_end_at_eos.shape!=ln_members.shape or may_end_at_eos.dtype!=torch.bool:
            raise ValueError("invalid selected release targets")
        if not callable(allowed) and (allowed.dtype!=torch.bool or allowed.shape!=(*ln_members.shape,audio.frames.shape[1])):
            raise ValueError("invalid local release masks")
        ids=ln_members.nonzero(as_tuple=False);B,Q,L=ids.unbind(-1)
        r=self.release_query(h).reshape(*h.shape[:-1],4,self.d)[B,Q,L]
        eos=self.release_at_end(h)[B,Q,L]
        frame_ids=audio.absolute_frame_ids(self.frame_ms);pieces=[]
        for b in range(h.shape[0]):
            rows=(B==b).nonzero(as_tuple=True)[0]
            if not len(rows):continue
            qi=Q[rows];li=L[rows]
            target=_absolute_targets(frame_ids[b],audio.frame_valid[b],absolute_target[b,qi,li])
            memory=audio.frames[b].masked_fill(~audio.frame_valid[b,:,None],0)
            def legal(q0,q1,t0,t1,b=b,qi=qi,li=li):
                qq=qi[q0:q1];ll=li[q0:q1];ff=frame_ids[b,t0:t1]
                mask=allowed(b,qq,ll,ff) if callable(allowed) else allowed[b,qq,ll,t0:t1]
                return mask & audio.frame_valid[b,None,t0:t1]
            pieces.append(blocked_pointer_nll(r[rows],memory,legal,target,eos[rows],may_end_at_eos[b,qi,li],
                                              query_block=query_block,frame_block=frame_block))
        return ids,r,torch.cat(pieces) if pieces else r.float().sum(-1)


def _absolute_targets(frame_ids,valid,absolute):
    if (absolute< -1).any():raise ValueError("invalid absolute target")
    T=frame_ids.numel();grid=frame_ids.masked_fill(~valid,torch.iinfo(torch.long).max)
    loc=torch.searchsorted(grid.contiguous(),absolute.clamp_min(0).contiguous()).clamp_max(T-1)
    if not ((absolute==-1)|(valid[loc]&(frame_ids[loc]==absolute))).all():raise ValueError("absolute target outside visible memory")
    return torch.where(absolute==-1,torch.full_like(loc,T),loc)



def blocked_pointer_nll(query: torch.Tensor,memory: torch.Tensor,allowed,target: torch.Tensor,
                        stop_logits: torch.Tensor,stop_allowed: torch.Tensor, *,
                        query_block: int=64,frame_block: int=2048) -> torch.Tensor:
    """Exact (up to FP32 reduction) per-row CE without a retained N x T matrix.

    Inputs are already projected query vectors. target is local frame index,
    or T for stop/EOS. allowed may be a Boolean [N,T] or a deterministic
    callable (q0,q1,t0,t1)->Boolean block. Checkpoint each score block so
    backward recomputes logits, not retains the whole dense matrix.
    """
    N,D=query.shape;T=memory.shape[0]
    if memory.ndim!=2 or memory.shape[1]!=D or target.shape!=(N,) or target.dtype!=torch.long or stop_logits.shape!=(N,) or stop_allowed.shape!=(N,) or stop_allowed.dtype!=torch.bool or min(query_block,frame_block)<1 or T<1:
        raise ValueError("invalid blocked pointer dimensions")
    if ((target<0)|(target>T)).any():raise ValueError("invalid pointer target")
    if not callable(allowed) and (allowed.shape!=(N,T) or allowed.dtype!=torch.bool):
        raise ValueError("invalid pointer mask")
    if not torch.isfinite(query).all() or not torch.isfinite(memory).all() or not torch.isfinite(stop_logits[stop_allowed]).all():
        raise ValueError("nonfinite valid pointer input")
    if N==0:return query.float().sum(-1)
    def block(q0,q1,t0,t1):
        m=allowed(q0,q1,t0,t1) if callable(allowed) else allowed[q0:q1,t0:t1]
        if m.shape!=(q1-q0,t1-t0) or m.dtype!=torch.bool or m.device!=query.device:
            raise ValueError("invalid allowed block")
        return m
    parts=[]
    for q0 in range(0,N,query_block):
        q1=min(N,q0+query_block);q=query[q0:q1];t=target[q0:q1]
        stop=stop_logits[q0:q1].float();sok=stop_allowed[q0:q1]
        lse=stop.masked_fill(~sok,-torch.inf);has=sok.clone();target_ok=(t==T)&sok
        for t0 in range(0,T,frame_block):
            t1=min(T,t0+frame_block); m=block(q0,q1,t0,t1); any_ok=m.any(-1)
            rows=(t>=t0)&(t<t1)
            target_ok=target_ok|(rows & m.gather(1,(t-t0).clamp(0,t1-t0-1)[:,None])[:,0])
            # Bound defaults: recomputation must not capture next block's loop variables.
            def calc(q,k,q0=q0,q1=q1,t0=t0,t1=t1):
                mask=block(q0,q1,t0,t1);ok=mask.any(-1)
                with torch.autocast(device_type=q.device.type,enabled=False):
                    z=q.float()@k.float().transpose(0,1)/math.sqrt(D)
                    z=z.masked_fill(~mask,-torch.inf).masked_fill(~ok[:,None],0)
                    return torch.logsumexp(z,-1).masked_fill(~ok,-torch.inf)
            part=checkpoint(calc,q,memory[t0:t1],use_reentrant=False) if torch.is_grad_enabled() else calc(q,memory[t0:t1])
            both=has|any_ok
            lse=torch.logaddexp(lse.masked_fill(~both,0),part.masked_fill(~both,0)).masked_fill(~both,-torch.inf)
            has=both
        if not (has&target_ok).all():raise ValueError("pointer target is not legal")
        with torch.autocast(device_type=query.device.type,enabled=False):
            score=(q.float()*memory[t.clamp_max(T-1)].float()).sum(-1)/math.sqrt(D)
            score=torch.where(t==T,stop,score)
        parts.append(lse-score)
    return torch.cat(parts)
