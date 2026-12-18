"""Explicit paired MATD3 geometries; reuse the existing BN/loss/Adam implementation."""
from dataclasses import dataclass
import torch
from torch import nn
from baselines_clean.models_v423 import build_model_v423
from baselines_clean.models_v423 import MATD3V423
from baselines_clean.matd3_hidden_norm_v421 import HiddenNormMATD3ConfigV421
from baselines_clean.matd3_components_v414 import _MATD3Actor
from baselines_clean.masac_components_v414 import radial_tanh_squash_and_log_det


@dataclass
class MATD3ConfigV424(HiddenNormMATD3ConfigV421):
    xy_mapping_v424: str = 'radial_tanh'
    experiment_version: str = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'


class GeometryActorV424(_MATD3Actor):
    def __init__(self, reference, mapping):
        # Retain parameter objects and optimizer/cache references exactly.
        nn.Module.__init__(self)
        for name in ('num_agents', 'obs_dim', 'cont_dim', 'disc_dim', 'share_actor'):
            setattr(self, name, getattr(reference, name))
        for name, module in reference.named_children():
            self.add_module(name, module)
        for name, buffer in reference.named_buffers(recurse=False):
            self.register_buffer(name, buffer,
                persistent=name not in reference._non_persistent_buffers_set)
        self.register_buffer('_radial_xy_v424', torch.tensor(mapping == 'radial_tanh',
                             device=next(reference.parameters()).device))
        self.train(reference.training)

    def forward(self, obs, *, return_preactivation=False):
        box, disc, raw = super().forward(obs, return_preactivation=True)
        radial, _ = radial_tanh_squash_and_log_det(raw[..., :2])
        xy = torch.where(self._radial_xy_v424, radial, box[..., :2])
        action = torch.cat([xy, box[..., 2:]], dim=-1)
        return (action, disc, raw) if return_preactivation else (action, disc)


class MATD3V424(MATD3V423):
    def __init__(self, config=None, *, device='cpu', **kwargs):
        cfg = config or MATD3ConfigV424(**kwargs)
        if cfg.xy_mapping_v424 not in ('legacy_projected', 'radial_tanh'):
            raise ValueError('Unknown V424 XY mapping')
        super().__init__(config=cfg, device=device)
        self.actor = GeometryActorV424(self.actor, cfg.xy_mapping_v424)
        self.target_actor = GeometryActorV424(self.target_actor, cfg.xy_mapping_v424)


def build_model_v424(algo, *, xy_mapping='radial_tanh', **kwargs):
    if algo == 'masac':
        if xy_mapping != 'radial_tanh':
            raise ValueError('MASAC already uses its exact radial-tanh density mapping')
        model = build_model_v423(algo, **kwargs)
        model.cfg.experiment_version = 'V424_HARD_BOUNDARY_ZHANG_MAX_1'
        return model
    if algo != 'matd3':
        raise ValueError('Expected matd3/masac')
    defaults = dict(hidden_norm='batchnorm', xy_geometry='radial_disk', tau=.01,
                    p_min_w=.025, p_max_w=.1, power_cap_w=.1)
    defaults.update(kwargs)
    if defaults.get('pre_tanh_reg', 0.) != 0.:
        raise ValueError('V424 paired trial retains pre-Tanh=0')
    return MATD3V424(xy_mapping_v424=xy_mapping, **defaults)
