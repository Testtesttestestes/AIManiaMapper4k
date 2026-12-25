"""G0.11: explicit target eligibility, separate human taste/physical auxiliaries.

Provenance is not inferred from a filename or data presence. An augmentation
must preserve the proven physical relationship for the specific heads it uses.
P is a separately reviewed transfer, never an independent human anchor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Supervision:
    occurrence: bool
    geometry: bool
    release: bool
    musical_alignment: bool
    human_style: bool
    human_preference: bool
    physical_aux: bool
    router_task: bool
    negative_structure: bool
    transfer_geometry: bool
    transfer_style: bool
    transfer_confidence: float


def supervision(tier: str, *, physical_verified: bool, alignment_verified: bool,
                style_reviewed: bool = False, preference_reviewed: bool = False,
                negative_verified: bool = False, transfer_confidence: float = 0.) -> Supervision:
    if tier not in {"H","A","S","N","P"} or any(type(v) is not bool for v in
            (physical_verified,alignment_verified,style_reviewed,preference_reviewed,negative_verified)):
        raise ValueError("unknown tier or nonboolean evidence")
    if type(transfer_confidence) not in (int,float) or not math.isfinite(transfer_confidence) or not 0<=transfer_confidence<=1:
        raise ValueError("invalid transfer confidence")
    if alignment_verified and not physical_verified:
        raise ValueError("alignment requires verified physical clock")
    if tier in {"S","N"} and style_reviewed or tier in {"S","N","P"} and preference_reviewed:
        raise ValueError("nonhuman tiers cannot be human artistic targets")
    if (tier!="N" and negative_verified) or (tier!="P" and transfer_confidence):
        raise ValueError("tier-specific evidence mismatch")
    # H=reviewed human, A=verified human-derived invariant augmentation,
    # S=synthetic physics, N=verified negative structure, P=reviewed transfer.
    human = tier in {"H","A"} and physical_verified
    aligned = human and alignment_verified
    transfer = tier=="P" and physical_verified and alignment_verified and transfer_confidence>0
    return Supervision(human,human,human,aligned,aligned and style_reviewed,
                       tier=="H" and aligned and preference_reviewed,
                       tier=="S" and physical_verified,aligned,
                       tier=="N" and negative_verified,transfer,transfer and style_reviewed,
                       float(transfer_confidence) if transfer else 0.)
