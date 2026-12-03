import inspect
from pathlib import Path
import runpy
import sys
import torch.utils.cpp_extension as extension

original_writer = extension._write_ninja_file
signature = inspect.signature(original_writer)

def write_corex_ninja(*args, **kwargs):
    bound = signature.bind(*args, **kwargs)
    flags = bound.arguments.get("cuda_cflags")
    if flags is not None:
        bound.arguments["cuda_cflags"] = ["-x", "ivcore"] + list(flags)
    if setup_path.parent.name == "nvdiffrast":
        for key in ["cuda_cflags", "cuda_post_cflags"]:
            value = bound.arguments.get(key)
            if value is None:
                continue
            filtered = []
            i = 0
            while i < len(value):
                if value[i:i+2] == ["-mllvm", "--skip-double"]:
                    i += 2
                else:
                    filtered.append(value[i])
                    i += 1
            bound.arguments[key] = filtered
    post = bound.arguments.get("cuda_post_cflags")
    if post is not None:
        cleaned = []
        index = 0
        while index < len(post):
            if post[index:index+2] == ["-x", "ivcore"]:
                index += 2
            else:
                cleaned.append(post[index])
                index += 1
        bound.arguments["cuda_post_cflags"] = cleaned
    return original_writer(*bound.args, **bound.kwargs)

extension._write_ninja_file = write_corex_ninja
setup_path = Path(sys.argv[1]).resolve()
sys.argv = [str(setup_path)] + (sys.argv[2:] or ["build_ext", "--inplace"])
runpy.run_path(str(setup_path), run_name="__main__")
