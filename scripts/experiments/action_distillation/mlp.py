from functools import wraps

import torch


def reduce_mlp_peak(model, *, training_only=False):
    from torch.utils.checkpoint import checkpoint

    def chunked(fn):
        @wraps(fn)
        def forward(h):
            if h.size(1) <= 2048 or (training_only and not model.training):
                return fn(h)

            def block(x):
                if torch.is_grad_enabled() and x.requires_grad:
                    return checkpoint(fn, x, use_reentrant=False)
                return fn(x)

            return torch.cat([block(x) for x in h.split(2048, dim=1)], dim=1)

        return forward

    for layer in model.get_base_model().model.layers:
        layer.mlp.forward = chunked(layer.mlp.forward)
