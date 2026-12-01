"""Run-length codec: frame-level content codes <-> (tokens, durations).

Exact encoding preserves every frame, including runs split at ``max_run``. Optional
cosine merging is lossy: absorbed frames take the opening code of their run.
"""

from __future__ import annotations

import numpy as np
import torch


def dedup_sequence(
    codes: np.ndarray,
    codebook_unit: np.ndarray | None = None,
    merge_cosine: float = 0.0,
    max_run: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One utterance: (T,) codes -> 1-D tokens and durations summing to T.

    `merge_cosine` > 0 also absorbs a frame into the current run when its centroid is within
    that cosine of the RUN'S OPENING centroid -- the opener, not the previous frame, so a run
    cannot drift arbitrarily far through a chain of individually-close steps. Requires
    `codebook_unit`, the L2-normalised codebook.

    `max_run` splits long runs into repeated tokens, bounding the duration vocabulary
    without dropping frames. With merging disabled, `expand_sequence` is an exact inverse.
    """
    codes = np.asarray(codes).ravel()
    if codes.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if merge_cosine > 0.0 and codebook_unit is None:
        raise ValueError("merge_cosine > 0 requires codebook_unit (L2-normalised codebook)")

    if max_run is not None and max_run < 1:
        raise ValueError("max_run must be >= 1")

    tokens = [int(codes[0])]
    durations = [1]

    for x in codes[1:]:
        x = int(x)
        cur = tokens[-1]
        if x == cur or (
            merge_cosine > 0.0 and float(codebook_unit[cur] @ codebook_unit[x]) >= merge_cosine
        ):
            if max_run is not None and durations[-1] >= max_run:
                x = cur
            else:
                durations[-1] += 1
                continue
        tokens.append(x)
        durations.append(1)
    return np.asarray(tokens, dtype=np.int64), np.asarray(durations, dtype=np.int64)


def expand_sequence(
    tokens: np.ndarray, durations: np.ndarray, total: int | None = None
) -> np.ndarray:
    """
    (tokens, durations) -> (sum(durations),) frame codes. The exact inverse of
    `dedup_sequence(..., merge_cosine=0)`.

    `total` pads or truncates to a fixed length, which generation needs because the concat
    channel demands exactly 256 frames and sampled durations will not sum to that on their
    own. Padding repeats the LAST token rather than inserting a reserved value: the frames
    are fed to a renderer trained only on real content, so every frame must remain a real
    code -- and holding the final code is the least surprising way to do that.
    """
    tokens = np.asarray(tokens).ravel()
    durations = np.asarray(durations).ravel()
    if tokens.size != durations.size:
        raise ValueError(f"tokens {tokens.size} and durations {durations.size} disagree")
    if tokens.size == 0:
        if not total:
            return np.zeros(0, dtype=np.int64)
        raise ValueError("cannot expand an empty sequence to a fixed total")
    if (durations < 1).any():
        raise ValueError("durations must all be >= 1")

    out = np.repeat(tokens, durations).astype(np.int64)
    if total is None:
        return out
    if out.size >= total:
        return out[:total]
    return np.concatenate([out, np.full(total - out.size, out[-1], dtype=np.int64)])


def dedup_batch(
    codes: np.ndarray,
    codebook_unit: np.ndarray | None = None,
    merge_cosine: float = 0.0,
    max_tokens: int | None = None,
    pad_token: int = -1,
    max_run: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (N, T) frame codes -> (tokens, durations, lengths), the first two padded to `max_tokens`.

    Returns `lengths` rather than relying on a sentinel so the training mask is derived from
    an explicit count -- a padded duration of 0 and a real duration of 0 would otherwise be
    indistinguishable, and a silent off-by-one there would corrupt every sequence.
    """
    codes = np.asarray(codes)
    rows = [dedup_sequence(r, codebook_unit, merge_cosine, max_run) for r in codes]
    lengths = np.asarray([len(t) for t, _ in rows], dtype=np.int64)
    cap = int(max_tokens or lengths.max())
    if lengths.max() > cap:
        raise ValueError(
            f"longest deduped sequence is {lengths.max()} tokens but max_tokens={cap}; "
            "raise max_tokens rather than truncating, or utterances lose their tails"
        )
    tok = np.full((len(rows), cap), pad_token, dtype=np.int64)
    dur = np.zeros((len(rows), cap), dtype=np.int64)
    for i, (t, d) in enumerate(rows):
        tok[i, : len(t)] = t
        dur[i, : len(d)] = d
    return tok, dur, lengths


def unit_codebook(codes: torch.Tensor) -> np.ndarray:
    """L2-normalised codebook as numpy, for the merge_cosine path."""
    c = codes.float()
    n = c.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return (c / n).cpu().numpy()


def stats(codes: np.ndarray) -> dict:
    """Compression summary for a (N, T) code array -- what the build script reports."""
    codes = np.asarray(codes)
    changes = (codes[:, 1:] != codes[:, :-1]).sum(axis=1) + 1
    t = int(codes.shape[1])
    return {
        "frames": t,
        "mean_tokens": float(changes.mean()),
        "median_tokens": float(np.median(changes)),
        "max_tokens": int(changes.max()),
        "min_tokens": int(changes.min()),
        "compression": float(t / changes.mean()),
        "mean_run_frames": float(t / changes.mean()),
    }
