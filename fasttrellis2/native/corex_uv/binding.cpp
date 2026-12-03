#include <torch/extension.h>

torch::Tensor uv_raster_cuda(torch::Tensor vertices, torch::Tensor faces, int64_t height, int64_t width);
torch::Tensor uv_interpolate_cuda(torch::Tensor attributes, torch::Tensor raster, torch::Tensor faces);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("rasterize", &uv_raster_cuda);
    module.def("interpolate", &uv_interpolate_cuda);
}
