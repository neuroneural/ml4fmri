"""
LR schedules for the Trainer, stepped every batch; scheduler.name config picks one by 
its key in SCHEDULERS (or a dotted path picks your own); null means no schedule.

Schedulers added so far:
    - onecycle builds torch's OneCycleLR with the optimizer's lr as its peak.
    - cosine builds a linear warmup, then a cosine decay.
Both take (optimizer, total_steps, **params), the call the Trainer makes, and read the
optimizer's lr, so lr stays the one knob.
"""

from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, OneCycleLR, SequentialLR


def onecycle(optimizer, total_steps, pct_start=0.3, div_factor=25.0, final_div_factor=1e4):
    """
    Build torch's OneCycleLR with the optimizer's lr as its peak (it sets the lr from the
    first step):
        - start at lr / div_factor;
        - rise to lr over the first pct_start of the steps;
        - anneal to lr / (div_factor * final_div_factor).
    """
    max_lr = [group["lr"] for group in optimizer.param_groups]  # one peak per parameter group
    return OneCycleLR(
        optimizer, max_lr, total_steps=total_steps, pct_start=pct_start,
        div_factor=div_factor, final_div_factor=final_div_factor,
    )


def cosine(optimizer, total_steps, warmup=0.0, min_factor=0.0):
    """Build a warmup over a `warmup` fraction of steps, then cosine decay to lr * min_factor."""
    warmup_steps = int(warmup * total_steps)
    eta_min = optimizer.param_groups[0]["lr"] * min_factor
    decay = CosineAnnealingLR(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=eta_min
    )
    if warmup_steps == 0:
        return decay
    ramp = LinearLR(optimizer, start_factor=1e-3, total_iters=warmup_steps)
    return SequentialLR(optimizer, [ramp, decay], milestones=[warmup_steps])


SCHEDULERS = {"onecycle": onecycle, "cosine": cosine}
