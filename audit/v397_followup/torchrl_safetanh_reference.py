# Copyright (c) Meta Platforms, Inc. and affiliates.
# MIT License; see research_sources/torchrl/LICENSE.
# Exact _SafeTanhNoEps from TorchRL v0.10.1, utils.py blob a64d55276c3d11929421f245aa456f59243beaed.
# This extracted reference is used only by the V397 controlled trial.
import torch
from torch import autograd

class _SafeTanhNoEps(autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(input):
        output = input.tanh()
        eps = torch.finfo(input.dtype).resolution
        lim = 1.0 - eps
        output = output.clamp(-lim, lim)
        return output

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, *grad):
        grad = grad[0]
        (output,) = ctx.saved_tensors
        return (grad * (1 - output.pow(2)),)


safetanh_noeps = _SafeTanhNoEps.apply

