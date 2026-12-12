"""Saturation is a diagnostic, not a universal pass/fail threshold."""
import torch


@torch.no_grad()
def saturation_report(z, alive=None):
    """Measure actual tanh output and its FP32 component derivative, before env maps."""
    if z.ndim != 3:
        raise ValueError("Expected [batch, agents, continuous_axes]")
    if alive is None:
        alive = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    a = z.tanh()
    derivative = 1 - a.square()

    def stats(mask):
        values, actions, grads = z[mask], a[mask], derivative[mask]
        if values.numel() == 0:
            return {"count": 0, "measured": False}
        finite = torch.isfinite(values) & torch.isfinite(actions) & torch.isfinite(grads)
        def pct(v):
            return float(v.float().mean() * 100)
        return dict(count=values.numel(), measured=True,
                    sat95_pct=pct(actions.abs() > .95), sat99_pct=pct(actions.abs() > .99),
                    sat999_pct=pct(actions.abs() > .999),
                    exact_endpoint_pct=pct(actions.abs() == 1),
                    zero_component_gradient_pct=pct(grads == 0),
                    component_gradient_mean=float(grads.mean()),
                    component_gradient_min=float(grads.min()),
                    max_abs_z=float(values.abs().max()), nonfinite=int((~finite).sum()))
    mask = alive[..., None].expand_as(z)
    overall = stats(mask)
    per_axis, per_agent = [], []
    for j in range(z.shape[-1]):
        m = torch.zeros_like(mask); m[..., j] = alive
        per_axis.append(stats(m))
    for i in range(z.shape[1]):
        m = torch.zeros_like(mask); m[:, i] = mask[:, i]
        per_agent.append(stats(m))
    return {"overall": overall, "per_axis": per_axis, "per_agent": per_agent,
            "scope": "component tanh, valid/alive observations; not the full executed-action Jacobian"}
