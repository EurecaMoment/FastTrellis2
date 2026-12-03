from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="trellis-corex-uv",
    version="0.1.0",
    ext_modules=[CUDAExtension(
        "trellis_corex_uv",
        ["binding.cpp", "uv.cu"],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": ["-O3", "-std=c++17", "--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11"],
        },
    )],
    cmdclass={"build_ext": BuildExtension},
)
