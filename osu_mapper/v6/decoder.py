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
        h=self.history(history.masked_fill(~valid[...,None],0))+position_ms(previous_ms,self.d).to(history.dtype)
        Q=history.shape[1]
        causal=torch.ones(Q,Q,dtype=torch.bool,device=h.device).triu(diagonal=1)
        h=self.sequence(h,mask=causal,src_key_padding_mask=~valid)
        a,_=self.cross(h,audio.phrases,audio.phrases,key_padding_mask=~audio.phrase_valid,need_weights=False)
        return self.norm(h+a).masked_fill(~valid[...,None],0)

    def next_frame(self, q: torch.Tensor, audio: AudioContext, allowed: torch.Tensor, may_stop: torch.Tensor):
        """One distribution over physical coarse frame indices plus stop."""
        if allowed.shape!=(*q.shape[:-1],audio.frames.shape[1]) or may_stop.shape!=q.shape[:-1] or may_stop.dtype!=torch.bool:
            raise ValueError("invalid next-frame mask")
        z=self.pointer(q)@audio.frames.transpose(1,2)/math.sqrt(self.d)
        return masked_logits(torch.cat((z,self.stop(q)),dim=-1),
            torch.cat((allowed & audio.frame_valid[:,None,:],may_stop[...,None]),dim=-1))

    def onset_offset(self,q: torch.Tensor,audio: AudioContext,chosen_frame: torch.Tensor, allowed: torch.Tensor):
        memory=select_memory(audio.frames,chosen_frame)
        if not audio.frame_valid.gather(1,chosen_frame).all():raise ValueError("chosen onset frame is padding")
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
        z=torch.einsum("bqld,btd->bqlt",r,audio.frames)/math.sqrt(self.d)
        if allowed.shape!=z.shape or may_end_at_eos.shape!=z.shape[:-1]:raise ValueError("invalid release frame mask")
        return r,masked_logits(torch.cat((z,self.release_at_end(h)[...,None]),-1),
            torch.cat((allowed & audio.frame_valid[:,None,None,:],may_end_at_eos[...,None]),-1))

    def release_offset(self,r: torch.Tensor,audio: AudioContext,chosen: torch.Tensor,allowed: torch.Tensor):
        if chosen.dtype!=torch.long or chosen.shape!=r.shape[:-1]:raise ValueError("invalid release choice")
        B,Q,L=chosen.shape
        idx=chosen.reshape(B,Q*L)
        mem=select_memory(audio.frames,idx).reshape(B,Q,L,self.d)
        if not audio.frame_valid.gather(1,idx).all():raise ValueError("chosen release frame is padding")
        return masked_logits(self.release_sub(torch.cat((r,mem),-1)),allowed)
