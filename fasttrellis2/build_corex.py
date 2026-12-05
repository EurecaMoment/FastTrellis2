"""Rebuild the CoreX modules used by the image and mesh-texturing services.

Run this with the activated FastTrellis2 Python. Dependency checkouts must match
deploy/corex-dependencies.json; --apply-patches applies the recorded source ports.
This builder never installs NVIDIA PyTorch wheels or changes the host SDK.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path('third_party'))
    parser.add_argument('--apply-patches', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check tools and sources without compiling')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    import torch
    if not getattr(torch, 'corex', False):
        parser.error('Activate the CoreX PyTorch environment first')
    root = Path(__file__).resolve().parents[1]
    deploy = root / 'fasttrellis2/deploy'
    source_root = args.source_root.expanduser().resolve()
    sources = {'FlexGEMM': source_root / 'FlexGEMM', 'CuMesh': source_root / 'CuMesh',
               'utils3d': source_root / 'utils3d'}
    sources['cubvh'] = sources['CuMesh'] / 'third_party/cubvh'
    sdk = Path(os.environ.get('COREX_HOME', '/usr/local/corex'))
    for tool in ('/usr/bin/g++-11', '/usr/bin/gcc-11', str(sdk / 'bin/nvcc')):
        if not Path(tool).is_file():
            parser.error('Missing compiler: ' + tool)
    versions = json.loads((deploy / 'corex-dependencies.json').read_text())
    for name, source in sources.items():
        if not any((source / filename).is_file() for filename in ('setup.py', 'pyproject.toml')) and name != 'cubvh':
            parser.error('Missing dependency source: ' + str(source))
        revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != versions[name]['commit']:
            parser.error(name + ' must use the revision recorded in corex-dependencies.json')
        print('source', name, revision, flush=True)
    if args.check:
        print('CoreX compilers and fixed dependency sources are ready', flush=True)
        return
    if args.apply_patches:
        for name, source in sources.items():
            if not versions[name].get('patch'):
                continue
            patch = deploy / 'corex-patches' / versions[name]['patch']
            reverse = subprocess.run(['git', '-C', str(source), 'apply', '--reverse', '--check', str(patch)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if reverse.returncode == 0:
                print('already patched', name, flush=True)
                continue
            subprocess.run(['git', '-C', str(source), 'apply', '--check', str(patch)], check=True)
            subprocess.run(['git', '-C', str(source), 'apply', str(patch)], check=True)
    build_environment = dict(os.environ)
    build_environment.update(COREX_HOME=str(sdk), CUDA_HOME=str(sdk),
                             CXX='/usr/bin/g++-11', CC='/usr/bin/gcc-11',
                             MAX_JOBS=str(max(1, args.jobs)),
                             CPLUS_INCLUDE_PATH='/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:/usr/include/c++/11/backward')
    build_environment['PATH'] = str(sdk / 'bin') + os.pathsep + build_environment['PATH']
    wrapper = deploy / 'corex_setup.py'
    for name, source in [('FlexGEMM', sources['FlexGEMM']), ('CuMesh', sources['CuMesh']),
                         ('O-Voxel', root / 'o-voxel'), ('CoreX-UV', root / 'fasttrellis2/native/corex_uv'),
                         ('utils3d', sources['utils3d'])]:
        if not (source / 'setup.py').exists():
            subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-index', '--no-deps',
                            '--no-build-isolation', '--wheel-dir', str(source / 'dist'), str(source)],
                           env=build_environment, check=True)
        else:
            build_setup_package(source, wrapper, build_environment)
        wheels = sorted((source / 'dist').glob('*.whl'), key=lambda path: path.stat().st_mtime)
        if not wheels:
            raise RuntimeError('No built wheel for ' + name)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                        '--force-reinstall', str(wheels[-1])], env=build_environment, check=True)
    # The CoreX export path uses CPU xatlas and the verified UV raster kernel.
    # General perspective nvdiffrast, NVIDIA fused kernels and CUDA graphs are
    # not prerequisites for either service operation on this backend.
    os.environ.update(build_environment)
    from torch.utils.cpp_extension import load
    destination = root / 'fasttrellis2/build'
    objects = destination / 'objects_corex_xatlas'
    objects.mkdir(parents=True, exist_ok=True)
    native = root / 'fasttrellis2/native'
    module = load(name='trellis_xatlas_bounded_whole',
                  sources=[str(native / 'binding_bounded_groups.cpp'),
                           str(native / 'xatlas_boundary_fused_costs.cpp')],
                  build_directory=str(objects),
                  extra_cflags=['-O3', '-DNDEBUG', '-std=c++17', '-ffp-contract=off', '-march=native', '-fopenmp'],
                  extra_ldflags=['-fopenmp'], verbose=True)
    target = Path(sysconfig.get_paths()['purelib']) / Path(module.__file__).name
    shutil.copy2(module.__file__, target)
    print('installed', target, flush=True)

    import cumesh._cubvh
    bvh_objects = destination / 'objects_corex_bvh'
    bvh_objects.mkdir(parents=True, exist_ok=True)
    bvh = load(name='trellis_bvh_async', sources=[str(native / 'bvh_async_binding.cpp')],
               build_directory=str(bvh_objects),
               extra_include_paths=[str(sources['cubvh'] / 'third_party/eigen')],
               extra_cflags=['-O2', '-DNDEBUG', '-std=c++17'],
               extra_ldflags=[cumesh._cubvh.__file__], verbose=True)
    target = Path(sysconfig.get_paths()['purelib']) / Path(bvh.__file__).name
    shutil.copy2(bvh.__file__, target)
    print('installed', target, flush=True)


def build_setup_package(source, wrapper, build_environment):
        subprocess.run([sys.executable, str(wrapper), str(source / 'setup.py'), 'build_ext', '--inplace'],
                       cwd=source, env=build_environment, check=True)
        subprocess.run([sys.executable, str(wrapper), str(source / 'setup.py'), 'build_py'],
                       cwd=source, env=build_environment, check=True)
        subprocess.run([sys.executable, str(wrapper), str(source / 'setup.py'), 'bdist_wheel', '--skip-build'],
                       cwd=source, env=build_environment, check=True)


if __name__ == '__main__':
    main()
