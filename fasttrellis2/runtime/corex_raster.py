"""CoreX UV-space inference rasterizer; public nvdiffrast remains unchanged.

The TRELLIS texture baker renders z=0,w=1 UV vertices and interpolates positions.
This adapter implements exactly that restricted operation.  It is not a 3D
perspective renderer or a differentiable training backend.
"""

import torch
import trellis_corex_uv


class RasterizeCudaContext:
    pass


def rasterize(context, pos, tri, resolution, **kwargs):
    if kwargs:
        raise ValueError(f"Unsupported UV rasterizer options: {tuple(kwargs)}")
    height, width = map(int, resolution)
    result = trellis_corex_uv.rasterize(pos.float(), tri.int(), height, width)
    return result, torch.empty(0, device=pos.device)


def interpolate(attr, rast, tri, **kwargs):
    if kwargs:
        raise ValueError(f"Unsupported UV interpolation options: {tuple(kwargs)}")
    result = trellis_corex_uv.interpolate(attr.float(), rast.float(), tri.int())
    return result, torch.empty(0, device=attr.device)
