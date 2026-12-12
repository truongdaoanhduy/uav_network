"""D1-C02: unambiguous transition-count warmup, preserving legacy pilot behavior."""
from __future__ import annotations


def resolve_learning_starts_v380(
    *, learning_starts: int | None,
    learning_starts_transitions: int | None,
    legacy_default: int,
) -> tuple[int | None, int | None]:
    """Return (legacy vector-step threshold, explicit transition threshold).

    Existing callers and historical JSONs keep the original vector-step meaning.
    New callers opt in via learning_starts_transitions; the two settings are
    mutually exclusive.  Deliberately do not silently reinterpret old files.
    """
    if learning_starts is not None and learning_starts_transitions is not None:
        raise ValueError('Specify either learning_starts or learning_starts_transitions, not both')
    if type(legacy_default) is not int or legacy_default < 0:
        raise ValueError('legacy_default must be nonnegative int')
    if learning_starts_transitions is not None:
        if type(learning_starts_transitions) is not int or learning_starts_transitions < 0:
            raise ValueError('learning_starts_transitions must be nonnegative int')
        return None, learning_starts_transitions
    if learning_starts is None:
        learning_starts = legacy_default
    if type(learning_starts) is not int or learning_starts < 0:
        raise ValueError('learning_starts must be nonnegative legacy vector steps')
    return learning_starts, None


def is_warmup_v380(*,vector_step: int, transitions_before: int,
                   legacy_steps: int | None, transitions_threshold: int | None) -> bool:
    return (vector_step < legacy_steps if transitions_threshold is None
            else transitions_before < transitions_threshold)


def may_update_v380(*,vector_step: int, transitions_after: int,
                    legacy_steps: int | None, transitions_threshold: int | None) -> bool:
    return (vector_step >= legacy_steps if transitions_threshold is None
            else transitions_after >= transitions_threshold)
