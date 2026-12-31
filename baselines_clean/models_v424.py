"""V424 models using pure box tanh (project_xy=False) matching TD3/MATD3/SAC & BenchMARL."""
from dataclasses import dataclass
from baselines_clean.models_v423 import build_model_v423
from baselines_clean.models_v423 import MATD3V423
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3ConfigV421


@dataclass
class MATD3ConfigV424(HiddenNormMATD3ConfigV421):
    xy_mapping_v424: str = 'box_tanh'
    project_xy: bool = False
    experiment_version: str = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'


class MATD3V424(MATD3V423):
    def __init__(self, config=None, *, device='cpu', **kwargs):
        cfg = config or MATD3ConfigV424(**kwargs)
        if cfg.xy_mapping_v424 != 'box_tanh':
            raise ValueError('Only box_tanh XY mapping is supported (BenchMARL/original tanh)')
        if cfg.project_xy:
            raise ValueError('V424 box_tanh requires project_xy=False')
        super().__init__(config=cfg, device=device)


def build_model_v424(algo, *, xy_mapping='box_tanh', **kwargs):
    if algo not in ('matd3', 'masac', 'maddpg', 'mappo', 'facmac'):
        raise ValueError('Expected matd3/masac/maddpg/mappo/facmac')
    if xy_mapping != 'box_tanh':
        raise ValueError('Only box_tanh XY mapping is supported (BenchMARL/original tanh)')
    if kwargs.get('project_xy', False):
        raise ValueError('V424 box_tanh requires project_xy=False')
    defaults = dict(
        hidden_norm=('layernorm' if algo == 'mappo' else 'batchnorm'),
        xy_geometry='box', project_xy=False, tau=.01,
        p_min_w=.025, p_max_w=.1, power_cap_w=.1,
    )
    defaults.update(kwargs)
    if algo == 'masac':
        raw_rs = defaults.get('reward_scale', 1.0)
        if not isinstance(raw_rs, bool):
            try:
                rs = float(raw_rs)
            except (TypeError, ValueError):
                rs = None
            if rs is not None and 0.0 < rs < 1.0:
                defaults.setdefault('init_alpha_c', max(0.005, 0.2 * rs))
                defaults.setdefault('init_alpha_d', max(0.005, 0.2 * rs))
                defaults.setdefault('log_alpha_min', -12.0)
                defaults.setdefault('log_alpha_max', 0.0)
        model = build_model_v423(algo, **defaults)
        model.cfg.experiment_version = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'
        return model
    if algo == 'maddpg':
        from baselines_clean.maddpg_v426 import MADDPGV426
        return MADDPGV426(xy_mapping_v424='box_tanh', **defaults)
    if algo == 'mappo':
        from baselines_clean.mappo_v426 import MAPPOV426
        return MAPPOV426(xy_mapping_v424='box_tanh', **defaults)
    if algo == 'facmac':
        from baselines_clean.facmac_v426 import FACMACV426
        return FACMACV426(xy_mapping_v424='box_tanh', **defaults)
    return MATD3V424(xy_mapping_v424='box_tanh', **defaults)
