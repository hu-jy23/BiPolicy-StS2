"""Train the second combat pass from the live embedding shared with its teacher."""

import torch

from .eval_acceleration import encode_recycled_base
from .model import RoutePolicyValueNet


class RecycleBaseLearnerNet(RoutePolicyValueNet):
    """Carry one differentiable token embedding through a single forward call."""

    def _recycle(self, batch):
        if not torch.is_grad_enabled():
            return super()._recycle(batch)
        # Keep first-pass tensors scoped to this call. AD's _recycle invokes
        # _encode once under no_grad, then produces trainable recycling terms.
        first = dict(batch.items())
        first["_first_view"] = None
        base, context, global_view = super()._encode(first)
        first["_first_view"] = base.detach(), context.detach(), global_view.detach()
        recycle = super()._recycle(first)
        recycle["_training_base"] = base
        return recycle

    def _encode(self, batch, rec=None):
        if isinstance(batch, dict) and "_first_view" in batch:
            return batch["_first_view"]
        if rec is not None and "_training_base" in rec:
            return encode_recycled_base(self, batch, rec["_training_base"], rec)
        return super()._encode(batch, rec)

    def _attend_packed(self, batch, embedding, pools):
        if isinstance(batch, dict) and "_first_view" in batch:
            # Only the shared base needs a graph. Equivalently AD computes the
            # entire first-pass attention and scoring under no_grad.
            with torch.no_grad():
                return super()._attend_packed(batch, embedding, pools)
        return super()._attend_packed(batch, embedding, pools)

    def compile_for_learner(self):
        # Both passes now use the same content projection with gradients. The
        # detached-cache preparation in the default compiler is unnecessary.
        return torch.compile(self.forward_all, dynamic=True)
