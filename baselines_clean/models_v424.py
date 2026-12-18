"""V424 models using square tanh + unit-disk projection for both MATD3 and MASAC."""
from dataclasses import dataclass
from baselines_clean.models_v423 import build_model_v423
from baselines_clean.models_v423 import MATD3V423
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3ConfigV421


@dataclass
class MATD3ConfigV424(HiddenNormMATD3ConfigV421):
    xy_mapping_v424: str = 'legacy_projected'
    experiment_version: str = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'


class MATD3V424(MATD3V423):
    def __init__(self, config=None, *, device='cpu', **kwargs):
        cfg = config or MATD3ConfigV424(**kwargs)
        if cfg.xy_mapping_v424 != 'legacy_projected':
            raise ValueError('Only legacy_projected XY mapping is supported (radial_tanh removed)')
        super().__init__(config=cfg, device=device)


def build_model_v424(algo, *, xy_mapping='legacy_projected', **kwargs):
    if xy_mapping != 'legacy_projected':
        raise ValueError('Only legacy_projected XY mapping is supported (radial_tanh removed)')
    if algo == 'masac':
        kwargs.setdefault('xy_geometry', 'box')
        kwargs.setdefault('project_xy', True)
        model = build_model_v423(algo, **kwargs)
        model.cfg.experiment_version = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'
        return model
    if algo != 'matd3':
        raise ValueError('Expected matd3/masac')
    defaults = dict(hidden_norm='batchnorm', xy_geometry='box', tau=.01,
                    p_min_w=.025, p_max_w=.1, power_cap_w=.1)
    defaults.update(kwargs)
    return MATD3V424(xy_mapping_v424='legacy_projected', **defaults)
