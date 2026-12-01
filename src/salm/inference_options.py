"""Resolve model choices while preserving checkpoint-defined architectures."""

from collections.abc import Mapping


def resolve_selection(
    mode: str | None,
    direction: str | None,
    model: str | None,
    content_source: str,
) -> tuple[str, str, str]:
    """Support direction/model flags and the existing control-mode interface."""
    if mode is None:
        if direction is None:
            raise ValueError("specify --direction s2a|a2s or an existing --mode")
        mode = direction
    if direction is None:
        direction = mode if mode in {"s2a", "a2s"} else "s2a"
    if mode in {"s2a", "a2s"} and mode != direction:
        raise ValueError(f"--mode {mode} conflicts with --direction {direction}")
    if model is not None:
        if mode != "a2s":
            raise ValueError("--model flat|hierarchical requires --direction a2s")
        if content_source not in {"none", "codebook_lm"}:
            raise ValueError(f"--model {model} conflicts with --content-source {content_source}")
        content_source = "codebook_lm"
    return mode, direction, content_source


def validate_checkpoint_direction(config: Mapping, direction: str) -> None:
    """Check saved direction before constructing the checkpoint's architecture."""
    arch_direction = str(config.get("arch", "")).split("_", 1)[0]
    if arch_direction not in {"s2a", "a2s"}:
        arch_direction = None
    saved = config.get("direction") or arch_direction or "s2a"
    if arch_direction is not None and saved != arch_direction:
        raise ValueError(
            f"checkpoint direction {saved!r} disagrees with architecture {config['arch']!r}"
        )
    if saved != direction:
        raise ValueError(
            f"requested --direction {direction}, but renderer checkpoint is {saved}; "
            "select matching weights"
        )


def validate_planner_selection(payload: Mapping, model: str | None) -> str:
    """Check the requested variant; checkpoint metadata still chooses its class."""
    if payload.get("hier") and not payload.get("dedup"):
        raise ValueError("hierarchical planner checkpoint is missing its dedup marker")
    actual = (
        "hierarchical" if payload.get("hier") else
        "flat" if payload.get("dedup") else
        "frame-level"
    )
    if model is not None and model != actual:
        raise ValueError(
            f"requested --model {model}, but planner checkpoint is {actual}; "
            "select matching weights or omit --model to use checkpoint metadata"
        )
    return actual
