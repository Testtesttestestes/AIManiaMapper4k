"""G1 pre-gate shared source-aware audio/ordered-phrase prototype.

The interface accepts aligned feature tensors, not audio files, and returns
context for a future event decoder. The encoder is not a pretrained MERT
replacement, and this module is not a full mapper. Long-song/GPU profiling
and feature-column calibration remain separate steps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


def position_ms(times: torch.Tensor, d: int) -> torch.Tensor:
    """Absolute physical clock, independent of crop origin."""
    if d%2: raise ValueError("even position width required")
    scale=torch.exp(torch.linspace(0,-math.log(10000),d//2,device=times.device))
    phase=times.float()[...,None]*.01*scale
    return torch.cat((phase.sin(),phase.cos()),dim=-1)


@dataclass
class AudioContext:
    frames: torch.Tensor
    phrases: torch.Tensor
    frame_valid: torch.Tensor
    phrase_valid: torch.Tensor
    source_weights: torch.Tensor
    frame_phrase: torch.Tensor
    phrase_frame_present: torch.Tensor | None = None
    phrase_audio_known: torch.Tensor | None = None
    frame_ms: torch.Tensor | None = None
    phrase_start_ms: torch.Tensor | None = None

    def absolute_frame_ids(self, frame_ms: int=10) -> torch.Tensor:
        if type(frame_ms) is not int or frame_ms<1 or self.frame_ms is None:
            raise ValueError("explicit physical frame timestamps required")
        t=self.frame_ms
        if t.shape!=self.frame_valid.shape or t.dtype!=torch.long:
            raise ValueError("invalid physical frame timestamps")
        if ((t[self.frame_valid]<0)|(t[self.frame_valid]%frame_ms!=0)).any():
            raise ValueError("memory is not on the absolute decoder grid")
        ids=t//frame_ms
        if (self.frame_valid[:,1:] & ~self.frame_valid[:,:-1]).any() or ((ids[:,1:]<=ids[:,:-1]) & self.frame_valid[:,1:]).any():
            raise ValueError("frame ids must be strictly ordered with trailing padding")
        return ids.masked_fill(~self.frame_valid,-1)

    def local_indices(self, absolute: torch.Tensor, frame_ms: int=10) -> torch.Tensor:
        ids=self.absolute_frame_ids(frame_ms)
        if absolute.dtype!=torch.long or absolute.ndim<2 or absolute.shape[0]!=ids.shape[0] or (absolute<0).any():
            raise ValueError("invalid absolute frame target")
        shape=absolute.shape
        flat=absolute.reshape(shape[0],-1)
        sorted_ids=ids.masked_fill(~self.frame_valid,torch.iinfo(torch.long).max)
        loc=torch.searchsorted(sorted_ids.contiguous(),flat.contiguous()).clamp_max(ids.shape[1]-1)
        if not (self.frame_valid.gather(1,loc)&(ids.gather(1,loc)==flat)).all():
            raise ValueError("absolute frame target outside visible memory")
        return loc.reshape(shape)

    def project_global_mask(self, allowed: torch.Tensor, frame_ms: int=10) -> torch.Tensor:
        """Gather a full-song coarse mask by absolute frame ID, never by crop index."""
        ids=self.absolute_frame_ids(frame_ms)
        if allowed.dtype!=torch.bool or allowed.ndim<2 or allowed.shape[0]!=ids.shape[0] or not allowed.shape[-1]:
            raise ValueError("invalid absolute coarse mask")
        if (ids[self.frame_valid]>=allowed.shape[-1]).any():
            raise ValueError("visible frame outside global mask")
        view=(ids.shape[0],)+(1,)*(allowed.ndim-2)+(ids.shape[1],)
        ix=ids.clamp_min(0).reshape(view).expand(*allowed.shape[:-1],ids.shape[1])
        return allowed.gather(-1,ix)&self.frame_valid.reshape(view)


    def absolute_choices(self,local: torch.Tensor,frame_ms: int=10) -> torch.Tensor:
        """Map sampled local classifier indices back to physical frame IDs.

        The extra final class is stop/EOS and maps to -1.
        """
        ids=self.absolute_frame_ids(frame_ms);T=ids.shape[1]
        if local.dtype!=torch.long or local.ndim<2 or local.shape[0]!=ids.shape[0] or ((local<0)|(local>T)).any():
            raise ValueError("invalid local pointer choice")
        flat=local.reshape(local.shape[0],-1);ix=flat.clamp_max(T-1)
        if not ((flat==T)|self.frame_valid.gather(1,ix)).all():
            raise ValueError("local choice points at padding")
        return torch.where(flat==T,torch.full_like(flat,-1),ids.gather(1,ix)).reshape(local.shape)

    def select_absolute_frames(self,absolute: torch.Tensor,frame_ms: int=10):
        """Slice already-encoded full-song memory, retaining global phrase context."""
        if absolute.ndim!=2 or not absolute.shape[1] or (absolute[:,1:]<=absolute[:,:-1]).any():
            raise ValueError("selected frames must be a nonempty ordered sequence")
        ix=self.local_indices(absolute,frame_ms)
        gather=lambda x:x.gather(1,ix[...,None].expand(-1,-1,x.shape[-1]))
        return AudioContext(gather(self.frames),self.phrases,self.frame_valid.gather(1,ix),self.phrase_valid,
                            gather(self.source_weights),self.frame_phrase.gather(1,ix),
                            self.phrase_frame_present,self.phrase_audio_known,self.frame_ms.gather(1,ix),self.phrase_start_ms)


class OrderedContext(nn.Module):
    """Masked sources -> full resolution skip + coarse local context -> ordered phrases.

    Source score weights are diagnostics, not proof of causal attribution.
    The whole-song phrase layer can use future audio, but never future chart
    targets; only requested local control and its known-mask enter here.
    """
    def __init__(self, groups: dict[str,int], control_dim: int, d: int=64,
                 heads: int=4, phrase_layers: int=2):
        super().__init__()
        if not groups or any(type(w) is not int or w<=0 for w in groups.values()) or control_dim<0 or d%2 or d%heads:
            raise ValueError("invalid group/hidden dimensions")
        self.names=tuple(groups);self.widths=tuple(groups.values());self.d=d;self.control_dim=control_dim
        self.sources=nn.ModuleList(nn.Linear(w,d) for w in self.widths)
        self.score=nn.Linear(d,1)
        self.availability=nn.Linear(len(groups),d,bias=False)
        self.phrase_support=nn.Linear(2,d,bias=False)
        self.local=nn.Conv1d(d,d,3,padding=1)
        self.coarse=nn.Conv1d(d,d,3,padding=1)
        self.join=nn.Linear(d*2,d)
        self.cond=nn.Linear(control_dim*2,d,bias=False) if control_dim else None
        layer=nn.TransformerEncoderLayer(d,heads,4*d,dropout=0.,batch_first=True,norm_first=True)
        self.sequence=nn.TransformerEncoder(layer,phrase_layers,enable_nested_tensor=False)
        self.phrase_norm=nn.LayerNorm(d)
        self.frame_norm=nn.LayerNorm(d)

    def forward(self, parts: dict[str,torch.Tensor], source_valid: torch.Tensor,
                frame_valid: torch.Tensor, frame_ms: torch.Tensor,
                phrase_index: torch.Tensor, phrase_valid: torch.Tensor,
                phrase_ms: torch.Tensor, controls: torch.Tensor,
                control_known: torch.Tensor) -> AudioContext:
        if tuple(parts)!=self.names:
            raise ValueError("feature groups must match declared schema order")
        if frame_valid.ndim!=2 or frame_valid.dtype!=torch.bool or phrase_valid.ndim!=2 or phrase_valid.dtype!=torch.bool:
            raise ValueError("frame/phrase Boolean masks required")
        B,T=frame_valid.shape; P=phrase_valid.shape[1]; G=len(self.names)
        if not B or not T or not P or phrase_valid.shape[0]!=B or not phrase_valid.any(dim=1).all():
            raise ValueError("each song needs at least one valid phrase")
        if (source_valid.shape!=(B,T,G) or source_valid.dtype!=torch.bool or frame_ms.shape!=(B,T) or frame_ms.dtype!=torch.long or
            phrase_index.shape!=(B,T) or phrase_index.dtype!=torch.long or phrase_ms.shape!=(B,P) or phrase_ms.dtype not in (torch.long,torch.float64) or
            controls.shape!=(B,P,self.control_dim) or control_known.shape!=controls.shape or control_known.dtype!=torch.bool):
            raise ValueError("inconsistent time, group or control shape")
        if (source_valid & ~frame_valid[...,None]).any() or (control_known & ~phrase_valid[...,None]).any():
            raise ValueError("known source/control outside physical support")
        if (phrase_index[frame_valid]<0).any() or (phrase_index[frame_valid]>=P).any():
            raise ValueError("invalid frame phrase index")
        ids=phrase_index.masked_fill(~frame_valid,0)
        if not phrase_valid.gather(1,ids)[frame_valid].all():
            raise ValueError("valid frame references padded phrase")
        if (frame_valid[:,1:] & ~frame_valid[:,:-1]).any() or (phrase_valid[:,1:] & ~phrase_valid[:,:-1]).any():
            raise ValueError("padding must be a suffix")
        # No reordering or hidden compression of phrase sequence.
        for b in range(B):
            ft=frame_ms[b,frame_valid[b]]; pt=phrase_ms[b,phrase_valid[b]]; pi=ids[b,frame_valid[b]]
            if not torch.isfinite(pt).all() or (ft<0).any() or (pt<0).any() or (ft[1:]<=ft[:-1]).any() or (pt[1:]<=pt[:-1]).any() or (pi[1:]<pi[:-1]).any():
                raise ValueError("physical time/phrase sequence must be ordered")
            if (ft < pt[pi]).any() or ((pi+1<pt.numel()) & (ft>=pt[(pi+1).clamp_max(pt.numel()-1)])).any():
                raise ValueError("frame is outside assigned phrase")
        embeds=[]
        for i,(name,w,proj) in enumerate(zip(self.names,self.widths,self.sources)):
            x=parts[name]; valid=source_valid[...,i]
            if x.shape!=(B,T,w) or not x.is_floating_point() or not torch.isfinite(x[valid]).all():
                raise ValueError("invalid source tensor")
            embeds.append(proj(x.masked_fill(~valid[...,None],0)))
        e=torch.stack(embeds,dim=2)
        logits=self.score(e).squeeze(-1).float().masked_fill(~source_valid,-torch.inf)
        known=source_valid.any(-1,keepdim=True)
        logits=torch.where(known,logits,torch.zeros_like(logits))
        weights=logits.softmax(-1).masked_fill(~source_valid,0)
        h=(e*weights[...,None].to(e.dtype)).sum(2)+self.availability(source_valid.to(e.dtype))
        h=(h+position_ms(frame_ms.masked_fill(~frame_valid,0),self.d).to(h.dtype)).masked_fill(~frame_valid[...,None],0)
        local=F.gelu(self.local(h.transpose(1,2)).transpose(1,2)).masked_fill(~frame_valid[...,None],0)
        # 4-frame masked mean; never pack unrelated source padding as silence.
        pad=(-T)%4
        v=F.pad(frame_valid,(0,pad)).reshape(B,-1,4)
        l=F.pad(local,(0,0,0,pad)).reshape(B,-1,4,self.d)
        pooled=l.sum(2)/v.sum(2).clamp_min(1)[...,None]
        coarse=F.gelu(self.coarse(pooled.transpose(1,2)).transpose(1,2)).masked_fill(~v.any(-1)[...,None],0)
        full=self.join(torch.cat((local,coarse.repeat_interleave(4,dim=1)[:,:T]),-1))
        full=(full+h).masked_fill(~frame_valid[...,None],0)
        sums=torch.zeros(B,P,self.d,device=full.device,dtype=torch.float32).scatter_add(1,ids[...,None].expand(-1,-1,self.d),full.float())
        n=torch.zeros(B,P,device=full.device,dtype=torch.float32).scatter_add(1,ids,frame_valid.float())
        # Fractional red-line transitions may be shorter than one 10-ms frame.
        # Retain them as ordered physical phrases, but never invent audio for them.
        frame_present=(n>0)&phrase_valid
        observed=torch.zeros(B,P,device=full.device,dtype=torch.float32).scatter_add(1,ids,source_valid.any(-1).float())
        audio_known=(observed>0)&phrase_valid
        support=torch.stack((frame_present,audio_known),dim=-1).to(full.dtype)
        safe_phrase_ms=phrase_ms.masked_fill(~phrase_valid,0)
        phrase=(sums/n.clamp_min(1)[...,None]).to(full.dtype)+position_ms(safe_phrase_ms,self.d).to(full.dtype)+self.phrase_support(support)
        if self.cond is not None:
            ctrl=controls.masked_fill(~control_known,0)
            if not torch.isfinite(ctrl).all():raise ValueError("invalid known control")
            phrase=phrase+self.cond(torch.cat((ctrl,control_known.to(ctrl.dtype)),dim=-1))
        phrase=phrase.masked_fill(~phrase_valid[...,None],0)
        for layer in self.sequence.layers:
            phrase=layer(phrase,src_key_padding_mask=~phrase_valid).masked_fill(~phrase_valid[...,None],0)
        phrase=self.phrase_norm(phrase).masked_fill(~phrase_valid[...,None],0)
        frames=self.frame_norm(full+phrase.gather(1,ids[...,None].expand(-1,-1,self.d))).masked_fill(~frame_valid[...,None],0)
        return AudioContext(frames,phrase,frame_valid,phrase_valid,weights,ids,frame_present,audio_known,frame_ms.masked_fill(~frame_valid,0),safe_phrase_ms)
