"""Sanitize only unused CPU snapshot copies; never touch live replay tensors."""


def zero_unused_snapshot_storage(replay,tensors):
    written=min(replay._total_steps,replay.time_capacity)
    for name in ('obs','act_cont','act_disc','reward','terminated','truncated','privileged'):
        value=tensors.get(name)
        if value is not None:value[written:].zero_()
    # The counter is already copied to CPU by state_dict(): no extra GPU sync.
    boundary_used=max(0,min(int(tensors['_boundary_ptr']),replay.boundary_capacity))
    for name in ('boundary_next_obs','boundary_next_priv'):
        value=tensors.get(name)
        if value is not None:
            value[boundary_used:replay.boundary_capacity].zero_()
            # Sink rows are write-only scratch and have no logical replay value.
            value[replay.boundary_capacity:].zero_()
