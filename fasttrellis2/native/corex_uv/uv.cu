#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>

// UV baking has constant z=0, w=1.  One block visits a triangle's pixel box.
// Face ownership uses only the verified 32-bit atomicMin operation; the kernel
// has no warp-width assumptions, shared-memory barriers or 64-bit atomics.
__global__ void raster_owner(const float* pos, const int* faces, int* owner,
                             int triangles, int height, int width) {
    const int face = blockIdx.x;
    if (face >= triangles) return;
    const float* p0 = pos + 4 * faces[3 * face];
    const float* p1 = pos + 4 * faces[3 * face + 1];
    const float* p2 = pos + 4 * faces[3 * face + 2];
    const float den = (p0[0] - p2[0]) * (p1[1] - p2[1]) - (p0[1] - p2[1]) * (p1[0] - p2[0]);
    if (fabsf(den) < 1e-20f) return;
    const int x0 = max(0, (int)ceilf((fminf(p0[0], fminf(p1[0], p2[0])) + 1.f) * .5f * width - .5f));
    const int x1 = min(width - 1, (int)floorf((fmaxf(p0[0], fmaxf(p1[0], p2[0])) + 1.f) * .5f * width - .5f));
    const int y0 = max(0, (int)ceilf((fminf(p0[1], fminf(p1[1], p2[1])) + 1.f) * .5f * height - .5f));
    const int y1 = min(height - 1, (int)floorf((fmaxf(p0[1], fmaxf(p1[1], p2[1])) + 1.f) * .5f * height - .5f));
    if (x1 < x0 || y1 < y0) return;
    const int box_width = x1 - x0 + 1;
    const int pixels = box_width * (y1 - y0 + 1);
    for (int i = threadIdx.x; i < pixels; i += blockDim.x) {
        const int x = x0 + i % box_width;
        const int y = y0 + i / box_width;
        const float px = (x + .5f) * (2.f / width);
        const float py = (y + .5f) * (2.f / height);
        const float dx = px - 1.f - p2[0];
        const float dy = py - 1.f - p2[1];
        const float u = (dx * (p1[1] - p2[1]) - dy * (p1[0] - p2[0])) / den;
        const float v = ((p0[0] - p2[0]) * dy - (p0[1] - p2[1]) * dx) / den;
        if (u >= 0.f && v >= 0.f && u + v <= 1.f)
            atomicMin(owner + y * width + x, face);
    }
}

__global__ void raster_values(const float* pos, const int* faces, const int* owner,
                              float* output, int pixels, int height, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    const int face = owner[i];
    float* out = output + i * 4;
    out[0] = out[1] = out[2] = out[3] = 0.f;
    if (face == INT_MAX) return;
    const float* p0 = pos + 4 * faces[3 * face];
    const float* p1 = pos + 4 * faces[3 * face + 1];
    const float* p2 = pos + 4 * faces[3 * face + 2];
    const float den = (p0[0] - p2[0]) * (p1[1] - p2[1]) - (p0[1] - p2[1]) * (p1[0] - p2[0]);
    const float dx = ((i % width) + .5f) * (2.f / width) - 1.f - p2[0];
    const float dy = ((i / width) + .5f) * (2.f / height) - 1.f - p2[1];
    out[0] = (dx * (p1[1] - p2[1]) - dy * (p1[0] - p2[0])) / den;
    out[1] = ((p0[0] - p2[0]) * dy - (p0[1] - p2[1]) * dx) / den;
    out[3] = face + 1.f;
}

__global__ void interpolate_values(const float* attributes, const float* rast,
                                    const int* faces, float* output, int pixels, int channels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    const float* r = rast + i * 4;
    const int face = (int)r[3] - 1;
    for (int c = 0; c < channels; ++c) {
        float value = 0.f;
        if (face >= 0) {
            value = r[0] * attributes[faces[face * 3] * channels + c]
                  + r[1] * attributes[faces[face * 3 + 1] * channels + c]
                  + (1.f - r[0] - r[1]) * attributes[faces[face * 3 + 2] * channels + c];
        }
        output[i * channels + c] = value;
    }
}

torch::Tensor uv_raster_cuda(torch::Tensor pos, torch::Tensor faces, int64_t height, int64_t width) {
    TORCH_CHECK(pos.is_cuda() && faces.is_cuda(), "UV inputs must be CUDA tensors");
    TORCH_CHECK(pos.scalar_type() == torch::kFloat32 && faces.scalar_type() == torch::kInt32, "expected float32 vertices and int32 faces");
    TORCH_CHECK(pos.dim() == 3 && pos.size(0) == 1 && pos.size(2) == 4, "expected [1,V,4]");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3, "expected [F,3]");
    TORCH_CHECK(height > 0 && width > 0 && height * width < INT_MAX, "invalid texture size");
    const c10::cuda::CUDAGuard guard(pos.device());
    pos = pos.contiguous(); faces = faces.contiguous();
    auto owner = torch::full({height, width}, INT_MAX, faces.options());
    auto output = torch::empty({1, height, width, 4}, pos.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (faces.size(0)) raster_owner<<<faces.size(0), 128, 0, stream>>>(pos.data_ptr<float>(), faces.data_ptr<int>(), owner.data_ptr<int>(), faces.size(0), height, width);
    const int pixels = height * width;
    raster_values<<<(pixels + 255) / 256, 256, 0, stream>>>(pos.data_ptr<float>(), faces.data_ptr<int>(), owner.data_ptr<int>(), output.data_ptr<float>(), pixels, height, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor uv_interpolate_cuda(torch::Tensor attributes, torch::Tensor rast, torch::Tensor faces) {
    TORCH_CHECK(attributes.is_cuda() && rast.is_cuda() && faces.is_cuda(), "UV inputs must be CUDA tensors");
    TORCH_CHECK(attributes.scalar_type() == torch::kFloat32 && rast.scalar_type() == torch::kFloat32 && faces.scalar_type() == torch::kInt32, "expected float32 attributes/raster and int32 faces");
    TORCH_CHECK(attributes.dim() == 3 && attributes.size(0) == 1, "expected [1,V,C]");
    TORCH_CHECK(rast.dim() == 4 && rast.size(0) == 1 && rast.size(3) == 4, "expected [1,H,W,4]");
    const c10::cuda::CUDAGuard guard(attributes.device());
    attributes = attributes.contiguous(); rast = rast.contiguous(); faces = faces.contiguous();
    const int channels = attributes.size(2);
    const int pixels = rast.size(1) * rast.size(2);
    auto output = torch::empty({1, rast.size(1), rast.size(2), channels}, attributes.options());
    interpolate_values<<<(pixels + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(attributes.data_ptr<float>(), rast.data_ptr<float>(), faces.data_ptr<int>(), output.data_ptr<float>(), pixels, channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
