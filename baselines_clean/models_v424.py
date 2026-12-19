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
    if xy_mapping != 'box_tanh':
        raise ValueError('Only box_tanh XY mapping is supported (BenchMARL/original tanh)')
    if kwargs.get('project_xy', False):
        raise ValueError('V424 box_tanh requires project_xy=False')
    if algo == 'masac':
        kwargs.setdefault('xy_geometry', 'box')
        kwargs['project_xy'] = False
        model = build_model_v423(algo, **kwargs)
        model.cfg.experiment_version = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'
        return model
    if algo != 'matd3':
        raise ValueError('Expected matd3/masac')
    defaults = dict(hidden_norm='batchnorm', xy_geometry='box', project_xy=False, tau=.01,
                    p_min_w=.025, p_max_w=.1, power_cap_w=.1)
    defaults.update(kwargs)
    return MATD3V424(xy_mapping_v424='box_tanh', **defaults)
