"""Bounded explicit sparse convolution for full-resolution CoreX inference."""
import os
import torch


def explicit_convolution(feats, neighbor_map, weight, bias=None):
    out_channels, kw, kh, kd, in_channels = weight.shape
    volume = kw * kh * kd
    points = neighbor_map.shape[0]
    limit = int(os.environ.get('TRELLIS_COREX_CONV_CHUNK_MIB', '128')) * 1024**2
    rows = max(1, limit // max(1, volume * in_channels * feats.element_size()))
    # Keep the same im2col order and one complete dot product per output value.
    # Chunk only independent output rows, so no arithmetic is approximated.
    matrix = weight.reshape(out_channels, volume * in_channels).T
    output = feats.new_empty((points, out_channels))
    for start in range(0, points, rows):
        stop = min(points, start + rows)
        neighbors = neighbor_map[start:stop].reshape(-1)
        valid = neighbors != 0xffffffff
        gathered = feats.new_zeros(((stop - start) * volume, in_channels))
        gathered[valid] = feats[neighbors.long()[valid]]
        columns = gathered.reshape(stop - start, volume * in_channels)
        if bias is None:
            output[start:stop] = torch.mm(columns, matrix)
        else:
            output[start:stop] = torch.addmm(bias, columns, matrix)
    return output


def install():
    if not getattr(torch, 'corex', False):
        return
    from flex_gemm.ops import spconv
    from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction
    from flex_gemm.ops.spconv.sparse_conv3d import SparseConv3dFunction
    for owner, name in ((SubMConv3dFunction, '_sparse_submanifold_conv_forward'),
                        (SparseConv3dFunction, '_sparse_conv_forward')):
        if getattr(owner, '_corex_bounded', False):
            continue
        original = getattr(owner, name)

        def forward(feats, neighbor_cache, weight, bias=None, _original=original):
            if spconv.ALGORITHM == spconv.Algorithm.EXPLICIT_GEMM:
                return explicit_convolution(feats, neighbor_cache['neighbor_map'], weight, bias)
            return _original(feats, neighbor_cache, weight, bias)

        setattr(owner, name, staticmethod(forward))
        owner._corex_bounded = True
