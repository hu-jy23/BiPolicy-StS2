"""Compact input to the candidate scorer for the learner's DirectFlash path."""
import numpy as np
import torch


def reference_indices(public, token_count):
    """Map both candidate reference columns to the needed context/embedding rows.

    AD labels a core reference i in [0,S), a raw embedding j as S+j, and
    an absent reference as -1. Keep those original columns for the recycle
    logic. These extra columns are a pure reindexing of the same public data.
    """
    refs = np.concatenate((public["cand_a"], public["cand_b"]))
    core = (refs >= 0) & (refs < token_count)
    raw = refs >= token_count
    inverse = np.empty(token_count, dtype=np.int64)
    inverse[public["pk_core_tok"]] = public["pk_dest_core"]
    context_rows = inverse[refs[core]]
    embedding_rows = refs[raw] - token_count
    num_context = len(context_rows)
    num_present = num_context + len(embedding_rows)
    order = np.full(len(refs), num_present, dtype=np.int64)
    order[core] = np.arange(num_context)
    order[raw] = np.arange(num_context, num_present)
    return dict(ref_context_rows=context_rows, ref_embedding_rows=embedding_rows, ref_order=order)


def candidate_refs(batch, embedding, packed_context, none_ref):
    """Gather just the referenced rows rather than construct [2 * tokens, d]."""
    contextual = packed_context.index_select(0, batch["ref_context_rows"]).to(embedding.dtype)
    raw = embedding.index_select(0, batch["ref_embedding_rows"])
    referenced = torch.cat((contextual, raw, none_ref.reshape(1, -1)), dim=0)
    paired = referenced.index_select(0, batch["ref_order"])
    return paired.chunk(2, dim=0)
