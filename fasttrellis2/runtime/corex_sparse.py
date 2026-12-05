"""Bounded explicit sparse convolution for full-resolution CoreX inference."""
import os
import torch


def explicit_convolution(feats, neighbor_map, weight, bias=None):
    out_channels, kw, kh, kd, in_channels = weight.shape
    volume = kw * kh * kd
    points = neighbor_map.shape[0]
    limit = int(os.environ.get('TRELLIS_COREX_CONV_CHUNK_MIB', '128')) * 1024**2
    rows = max(1, limit // max(1, volume * in_channels * feats.element_size()))
    # CoreX FP32 GEMM with wide transposed decoder weights can fall back to a
    # slow path for irregular M. Align independent output rows; keep K and
    # the reference accumulation order unchanged.
    align_rows = (feats.dtype == torch.float32 and volume * in_channels == 27648
                  and out_channels in (1024, 4096) and rows >= 128)
    if align_rows:
        rows = rows // 128 * 128
    # Keep the same im2col order and one complete dot product per output value.
    # Chunk only independent output rows, so no arithmetic is approximated.
    matrix = weight.reshape(out_channels, volume * in_channels).T
    output = feats.new_empty((points, out_channels))
    # A fixed-size gather avoids CoreX nonzero and indexed writes for each chunk.
    # Map missing neighbors to a dedicated zero row, including for NaN features.
    padded = torch.cat((feats, feats.new_zeros((1, in_channels))), dim=0)
    for start in range(0, points, rows):
        stop = min(points, start + rows)
        neighbors = neighbor_map[start:stop].reshape(-1)
        indices = neighbors.long()
        indices = indices.masked_fill(indices == 0xffffffff, feats.shape[0])
        gathered = torch.index_select(padded, 0, indices)
        columns = gathered.reshape(stop - start, volume * in_channels)
        if align_rows and (stop - start) % 128:
            pad = (-(stop - start)) % 128
            columns = torch.nn.functional.pad(columns, (0, 0, 0, pad))
        if bias is None:
            output[start:stop] = torch.mm(columns, matrix)[:stop - start]
        else:
            output[start:stop] = torch.addmm(bias, columns, matrix)[:stop - start]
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
