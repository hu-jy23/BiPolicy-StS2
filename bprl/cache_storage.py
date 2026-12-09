"""Optional device-resident dense arrays for the per-update learner feature cache."""

from contextlib import nullcontext

import torch


class DenseFeatureStorage:
    """The consumer stream owns all four dense outputs, even with threaded CPU preparation."""

    keys = ("tok_ints", "tok_feats", "cand_ints", "cand_feats")

    def __init__(self, columns, device):
        self.device = torch.device(device)
        self.stream = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda"
            else None
        )
        need = sum(columns[key].nbytes for key in self.keys)
        self.budget = {"requested_bytes": need, "cache_limit_bytes": 2 * 2**30}
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reusable = torch.cuda.memory_reserved(
                self.device
            ) - torch.cuda.memory_allocated(self.device)
            reserve = 2 * 2**30
            self.budget.update(
                device_free_bytes=free,
                device_bytes=total,
                allocator_reusable_bytes=reusable,
                reserved_for_update_bytes=reserve,
            )
            if (
                need > self.budget["cache_limit_bytes"]
                or need + reserve > free + reusable
            ):
                raise MemoryError(
                    f"Dense feature cache exceeds the GPU budget: {self.budget}"
                )
        # Upload one column at a time and release its host copy. This is a
        # synchronous one-time transfer before preparation workers can access it.
        self.columns = {
            k: torch.from_numpy(columns.pop(k)).to(self.device) for k in self.keys
        }
        self.nbytes = sum(t.numel() * t.element_size() for t in self.columns.values())

    def gather(self, token_rows, candidate_rows):
        with (
            torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        ):
            tok = torch.from_numpy(token_rows).to(self.device, non_blocking=True)
            cand = torch.from_numpy(candidate_rows).to(self.device, non_blocking=True)
            return {
                k: torch.index_select(
                    v, 0, tok if k in ("tok_ints", "tok_feats") else cand
                )
                for k, v in self.columns.items()
            }
