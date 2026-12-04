"""Full TRELLIS.2 inference on CoreX with reference attention and FP32 VAEs."""
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import time

import torch


@contextmanager
def checkpoint_parameters_only():
    # Fixed develop checkpoint coverage has been verified for every parameter.
    # Initial random values are immediately replaced by those checkpoints.
    names = ('uniform_', 'normal_', 'trunc_normal_', 'kaiming_uniform_',
             'kaiming_normal_', 'xavier_uniform_', 'xavier_normal_')
    saved = {name: getattr(torch.nn.init, name) for name in names}
    for name in names:
        setattr(torch.nn.init, name, lambda tensor, *args, **kwargs: tensor)
    try:
        yield
    finally:
        for name, function in saved.items():
            setattr(torch.nn.init, name, function)


def configure_pipeline(pipeline):
    from flex_gemm.ops import spconv
    if __package__:
        from .corex_sparse import install
    else:
        from corex_sparse import install
    install()
    # SparseConv3d reapplies its own config on every call. Setting only the
    # FlexGEMM global is undone by the first model convolution.
    from trellis2.modules.sparse.conv import config as sparse_config
    sparse_config.FLEX_GEMM_ALGO = spconv.Algorithm.EXPLICIT_GEMM
    spconv.set_algorithm(spconv.Algorithm.EXPLICIT_GEMM)
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in ('shape_slat_encoder', 'shape_slat_decoder', 'tex_slat_decoder'):
        if name not in pipeline.models:
            continue
        decoder = pipeline.models[name]
        decoder.float()
        decoder.convert_to_fp32()
        decoder.dtype = torch.float32


class CorexNative512Runtime:
    """Use original 512/1024/1536 pipelines with all configured sampling steps."""
    export_profile = 'fasttrellis2-v1'

    def __init__(self, model):
        self.model = model
        self.pipeline = model.pipeline
        self.active = False
        self.mesh = None
        self.timing = {}
        self.diagnostic_dir = None
        self.atlas_module = 'trellis_xatlas_bounded_whole'
        os.environ.update(TRELLIS_XATLAS_THREADS='16', TRELLIS_XATLAS_RNG_MODE='1',
                          TRELLIS_BOUNDED_XATLAS_MODULE=self.atlas_module,
                          TRELLIS_XATLAS_PRE_GROUP_CAP='4096')
        importlib.import_module(self.atlas_module).prepare_rng()
        from trellis_glb_direct import export_glb_direct
        self.export_glb = export_glb_direct

    def begin(self, diagnostic_dir=None, uv_capture_dir=None, uv_capture_slow_seconds=0.):
        if self.active:
            raise RuntimeError('A CoreX generation is already active')
        if uv_capture_dir is not None:
            raise ValueError('Slow NVIDIA UV optimization capture is unavailable on CoreX')
        self.active = True
        self.mesh = None
        self.timing = {}
        self.diagnostic_dir = Path(diagnostic_dir) if diagnostic_dir is not None else None

    def generate(self, image, seed, check):
        if not self.active:
            raise RuntimeError('Generation requires an active native512 request')
        check()
        started = time.perf_counter()
        request = self.model.current.request
        pipeline_type = request.get('pipeline_type', self.model.config.get('default_pipeline_type', '512'))
        requested_resolution = {'512': 512, '1024': 1024,
                                '1024_cascade': 1024, '1536_cascade': 1536}[pipeline_type]
        self.mesh = self.pipeline.run(image, pipeline_type=pipeline_type, seed=seed,
                                     max_num_tokens=self.model.config.get('max_num_tokens', 131072))[0]
        torch.cuda.synchronize()
        check()
        actual_resolution = round(1 / float(self.mesh.voxel_size))
        if actual_resolution != requested_resolution:
            raise RuntimeError(f'Requested {requested_resolution} but upstream cascade returned '
                               f'{actual_resolution}; increase max_num_tokens')
        self.timing = dict(eager_pipeline_seconds=time.perf_counter()-started,
                           pipeline=pipeline_type, resolution=actual_resolution,
                           dense_vertices=len(self.mesh.vertices), dense_faces=len(self.mesh.faces))
        if self.diagnostic_dir is not None:
            self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
            torch.save(dict(vertices=self.mesh.vertices.cpu(), faces=self.mesh.faces.cpu(),
                            attrs=self.mesh.attrs.cpu(), coords=self.mesh.coords.cpu()),
                       self.diagnostic_dir / 'decoded_source.pt')
        return self.mesh, dict(self.timing)

    def postprocess_arguments(self):
        if self.mesh is None:
            raise RuntimeError('Generation must precede material export')
        return dict(attr_volume=self.mesh.attrs, coords=self.mesh.coords,
                    attr_layout=self.mesh.layout, voxel_size=self.mesh.voxel_size)

    def details(self):
        return dict(runtime_backend='corex_eager',
                    actual_resolution=self.timing.get('resolution'),
                    dense_source_vertices=self.timing.get('dense_vertices'),
                    dense_source_triangles=self.timing.get('dense_faces'),
                    inference_execution=dict(dense_cfg_parallel=False,
                                             cuda_graphs=False, nvidia_fused_blocks=False),
                    arithmetic=dict(flow='original_bfloat16', vae='float32',
                                    attention_scores=('corex_fused_bfloat16_inputs_with_fp32_reference_fallback'
                                        if os.environ.get('TRELLIS_COREX_FUSED_ATTENTION', '1') == '1'
                                        and 'TG-V200' in torch.cuda.get_device_name() else 'float32'),
                                    quantization=False),
                    latent_reuse=False, xatlas_implementation=self.atlas_module,
                    uv_strategy='whole_bounded', uv_group_face_cap=4096,
                    single_object_pipeline=dict(self.timing))

    def end(self):
        self.mesh = None
        self.active = False
        self.diagnostic_dir = None
