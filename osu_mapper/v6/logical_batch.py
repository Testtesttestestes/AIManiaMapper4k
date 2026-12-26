"""G0.13: exact supervised objective and actual hard routing accounting.

Counts are detached and fixed before backward, across the entire logical batch.
The caller must replay the same labels/masks/assignments used to make the plan.
No division by microbatch count: sum the returned terms, including in gradient
accumulation. DDP callers all-reduce denominators/counts, then use world_size
as numerator scale to compensate DDP's gradient averaging.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


def _weight_mask(weights: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if weights.shape != valid.shape or valid.dtype != torch.bool or not torch.is_floating_point(weights):
        raise ValueError('weight/boolean-mask shape or dtype mismatch')
    if weights.requires_grad or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('weights must be detached, finite, nonnegative')
    return weights.double() * valid


def head_denominator(parts: list[tuple[torch.Tensor,torch.Tensor]]) -> float:
    return math.fsum(float(_weight_mask(w,m).sum()) for w,m in parts)


def head_term(loss: torch.Tensor, weights: torch.Tensor, valid: torch.Tensor, denominator: float, *, world_size: int = 1) -> torch.Tensor:
    wm = _weight_mask(weights,valid)
    if loss.shape != wm.shape or loss.device != wm.device or not torch.is_floating_point(loss) or not torch.isfinite(loss).all():
        raise ValueError('loss must be finite, same shape and device as weights; compute masked losses safely upstream')
    if not math.isfinite(denominator) or denominator < 0 or type(world_size) is not int or world_size < 1:
        raise ValueError('invalid logical denominator or DDP scale')
    local = float(wm.sum())
    if local > denominator + max(1e-12, denominator*1e-8):
        raise ValueError('local effective weight exceeds logical denominator')
    if denominator == 0:
        return loss.double().sum()*0
    return (loss.double()*wm).sum() * (world_size / denominator)


@dataclass(frozen=True)
class RoutePlan:
    counts: tuple[int,...]
    valid_tokens: int
    top_k: int

    def __post_init__(self):
        if not self.counts or type(self.top_k) is not int or not 1 <= self.top_k <= len(self.counts) or type(self.valid_tokens) is not int or self.valid_tokens < 0 or any(type(c) is not int or c < 0 or c > self.valid_tokens for c in self.counts) or sum(self.counts) != self.valid_tokens*self.top_k:
            raise ValueError('invalid actual routing totals')


def actual_routes(parts: list[tuple[torch.Tensor,torch.Tensor]], *, experts: int, top_k: int) -> RoutePlan:
    if type(experts) is not int or type(top_k) is not int or not 1 <= top_k <= experts:
        raise ValueError('invalid top-k configuration')
    counts = torch.zeros(experts,dtype=torch.int64)
    tokens = 0
    for ids,mask in parts:
        if ids.shape != (*mask.shape,top_k) or mask.dtype != torch.bool or ids.dtype != torch.long:
            raise ValueError('invalid assignment tensor/mask')
        real = ids[mask]
        if ((real < 0) | (real >= experts)).any():
            raise ValueError('invalid assigned expert ID')
        ordered = real.sort(dim=-1).values
        if top_k > 1 and (ordered[:,1:] == ordered[:,:-1]).any():
            raise ValueError('duplicate expert in one token')
        counts += torch.bincount(real.flatten(),minlength=experts).cpu()
        tokens += len(real)
    return RoutePlan(tuple(counts.tolist()),tokens,top_k)


def router_balance_term(prob: torch.Tensor, valid: torch.Tensor, plan: RoutePlan, *, world_size: int = 1) -> torch.Tensor:
    experts = len(plan.counts)
    if prob.shape != (*valid.shape,experts) or valid.dtype != torch.bool or not torch.is_floating_point(prob) or type(world_size) is not int or world_size < 1:
        raise ValueError('invalid router probability tensor/mask/DDP scale')
    # Compute FP32 gates/probabilities upstream, and do not silently accept NaNs.
    if not torch.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
        raise ValueError('invalid router probabilities')
    real = prob[valid].float()
    if len(real) > plan.valid_tokens or not torch.allclose(real.sum(-1),torch.ones_like(real[:,0]),atol=1e-5,rtol=1e-5):
        raise ValueError('route probability normalization or logical token count mismatch')
    if plan.valid_tokens == 0:
        return prob.double().sum()*0
    hard_f = real.new_tensor(plan.counts)/(plan.valid_tokens*plan.top_k)
    return experts * (hard_f * real.sum(dim=0)).sum() * (world_size/plan.valid_tokens)


@dataclass
class UpdateClock:
    """Successful optimizer updates, not calls to scaler.step.

    Call finish once after accumulated backward; valid_support is global active
    objective support (including authorized auxiliaries), not gradient norm.
    All ranks must agree before finish. On an overflow, no scheduled
    side effects run. The caller saves scaler, optimizer, RNG, model and this
    clock together. DDP synchronization of skip decisions is a separate task.
    """
    attempted: int = 0
    successful: int = 0

    def finish(self, optimizer, *, valid_support: float, scaler=None, max_grad_norm=None, callbacks=()) -> bool:
        params = [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
        if type(valid_support) not in (int,float) or not math.isfinite(valid_support) or valid_support<0:
            raise ValueError('explicit global valid support required')
        if not params and valid_support>0:
            raise ValueError('optimizer has no accumulated gradients')
        if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError('invalid gradient norm limit')
        self.attempted += 1
        if valid_support==0:
            optimizer.zero_grad(set_to_none=True)
            return False
        amp = scaler is not None and scaler.is_enabled()
        if amp:
            scaler.unscale_(optimizer)
        finite = all(bool(torch.isfinite(p.grad).all()) for p in params)
        norm_ok = finite
        if finite and max_grad_norm is not None:
            # Norm of finite FP32 gradients may overflow a FP32 sum-of-squares.
            # Accumulate in FP64, then clip with a safe scalar.
            norm=math.hypot(*(float(torch.linalg.vector_norm(p.grad.detach().double())) for p in params))
            norm_ok=math.isfinite(norm)
            if norm_ok and norm>max_grad_norm:
                factor=max_grad_norm/(norm+1e-12)
                for p in params:p.grad.mul_(factor)
        stepped = []
        hook = optimizer.register_step_post_hook(lambda *args: stepped.append(True))
        try:
            if amp:
                # unscale_ already recorded nonfinite gradients for GradScaler.
                # If only the norm reduction overflowed, skip manually.
                if not finite or norm_ok:
                    scaler.step(optimizer)
                if finite and not norm_ok:
                    scaler.update(new_scale=scaler.get_scale()*scaler.get_backoff_factor())
                else:
                    scaler.update()
            elif norm_ok:
                optimizer.step()
        finally:
            hook.remove()
        # Fused AMP optimizers may run their own internal skip even when called;
        # finite/norm checks and the observed call must BOTH agree for success.
        success = finite and norm_ok and bool(stepped)
        if success:
            self.successful += 1
            for callback in callbacks: callback()
        optimizer.zero_grad(set_to_none=True)
        return success

    def state_dict(self):
        return {'attempted':self.attempted,'successful':self.successful}

    def load_state_dict(self,state):
        a,s=state['attempted'],state['successful']
        if type(a) is not int or type(s) is not int or not 0<=s<=a:
            raise ValueError('invalid update clock state')
        self.attempted,self.successful=a,s
