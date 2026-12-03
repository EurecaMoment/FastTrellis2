"""Mesh-conditioned PBR texturing sharing the resident TRELLIS.2 weights."""
from pathlib import Path
import json
import time

import numpy as np
import torch
import trimesh


class TexturingRuntime:
    def __init__(self, model):
        from corex_runtime import checkpoint_parameters_only, configure_pipeline
        from safetensors import safe_open
        from trellis2 import models
        from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline
        from trellis2.pipelines import samplers
        image_pipeline = model.pipeline
        options = json.loads((Path(model.config['model_dir'])/'texturing_pipeline.json').read_text())['args']
        sampler = getattr(samplers, options['tex_slat_sampler']['name'])(
            **options['tex_slat_sampler']['args'])
        self.steps = int(options['tex_slat_sampler']['params']['steps'])
        checkpoint = Path(model.config['model_dir']) / 'ckpts/shape_enc_next_dc_f16c32_fp16'
        with checkpoint_parameters_only():
            encoder = models.from_pretrained(str(checkpoint))
        with safe_open(str(checkpoint)+'.safetensors', framework='pt', device='cpu') as source:
            names = set(source.keys())
        missing = [name for name, _ in encoder.named_parameters() if name not in names]
        if missing:
            raise RuntimeError('Texturing encoder checkpoint misses parameters: '+str(missing))
        encoder.register_forward_pre_hook(model.check)

        class PreserveUVPipeline(Trellis2TexturingPipeline):
            def preprocess_mesh(self, mesh):
                result = super().preprocess_mesh(mesh)
                normals = np.array(mesh.vertex_normals, copy=True)
                old_y = normals[:, 1].copy()
                normals[:, 1] = -normals[:, 2]
                normals[:, 2] = old_y
                result.vertex_normals = normals
                if getattr(mesh.visual, 'uv', None) is not None:
                    result.visual = mesh.visual.copy()
                return result

        shared = {name: image_pipeline.models[name] for name in
                  ('tex_slat_decoder', 'tex_slat_flow_model_512', 'tex_slat_flow_model_1024')}
        shared['shape_slat_encoder'] = encoder
        self.pipeline = PreserveUVPipeline(
            models=shared, tex_slat_sampler=sampler,
            tex_slat_sampler_params=options['tex_slat_sampler']['params'],
            shape_slat_normalization=options['shape_slat_normalization'],
            tex_slat_normalization=options['tex_slat_normalization'],
            image_cond_model=image_pipeline.image_cond_model,
            rembg_model=image_pipeline.rembg_model, low_vram=True)
        configure_pipeline(self.pipeline)
        self.pipeline.cuda()
        self.model = model

    def run(self, path, image, seed, resolution, check):
        check()
        loaded = trimesh.load(path, force='scene', process=False)
        if isinstance(loaded, trimesh.Scene):
            meshes = []
            normals = []
            for node in loaded.graph.nodes_geometry:
                transform, geometry = loaded.graph[node]
                original = loaded.geometry[geometry]
                part = original.copy()
                part.vertex_normals = np.array(original.vertex_normals, copy=True)
                part.apply_transform(transform)
                normals.append(np.array(part.vertex_normals, copy=True))
                meshes.append(part)
            if not meshes:
                raise ValueError('Input GLB contains no triangle mesh')
            source = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
            source.vertex_normals = np.concatenate(normals)
            if len(meshes) > 1:
                # Independent meshes can use overlapping material UV domains.
                # Give the merged geometry one fresh atlas for the new PBR map.
                source.visual = trimesh.visual.ColorVisuals(mesh=source)
        else:
            source = loaded
        if not len(source.faces) or not np.isfinite(source.vertices).all():
            raise ValueError('Input GLB must contain finite triangle geometry')
        bounds = np.array(source.bounds, copy=True)
        center = bounds.mean(axis=0)
        extent = float(np.ptp(bounds, axis=0).max())
        if extent <= 1e-12:
            raise ValueError('Input mesh has zero extent')
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                working_mesh = source.copy()
                working_mesh.vertex_normals = np.array(source.vertex_normals, copy=True)
                result = self.pipeline.run(working_mesh, image, seed=seed,
                                           resolution=resolution, texture_size=4096)
            # Upstream normalizes and converts Y-up -> Z-up -> Y-up. Restore
            # the original translation and scale after material generation.
            result.apply_scale(extent / .99999)
            result.apply_translation(center)
            if source.units is not None:
                result.units = source.units
            check()
            bbox_error = float(np.abs(result.bounds-bounds).max())
            if bbox_error > max(1., extent)*1e-5:
                raise RuntimeError('Texturing changed the input geometry bounds')
            if len(result.faces) != len(source.faces):
                raise RuntimeError('Texturing changed the input triangle count')
            return result, dict(texture_pipeline_seconds=time.perf_counter()-started,
                                resolution=resolution, source_vertices=len(source.vertices),
                                source_triangles=len(source.faces), geometry_bounds_max_error=bbox_error)
        finally:
            if not self.model.pipeline.low_vram:
                self.model.pipeline.cuda()


def prepare(model, item):
    started = time.perf_counter()
    model.current = item
    try:
        return _prepare(model, item, started)
    finally:
        model.current = None


def _prepare(model, item, started):
    from PIL import Image
    from trellis_service import resolve_profile
    request = item.request
    model.memory_monitor.admit(torch.cuda.memory_reserved(),
                               model.config['memory_budget_gib']*1024**3)
    _, pipeline_type = resolve_profile(request, model.config)
    resolution = {'512': 512, '1024': 1024, '1024_cascade': 1024,
                  '1536_cascade': 1536}[pipeline_type]
    if not hasattr(model, 'texturing_runtime'):
        model.texturing_runtime = TexturingRuntime(model)
    output = Path(request['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    prepared = []
    torch.cuda.reset_peak_memory_stats()
    model.current = item
    try:
        for index, row in enumerate(request['objects']):
            item.check()
            object_started = time.perf_counter()
            with Image.open(row['image']) as source:
                image = source.convert('RGBA' if row.get('mask') else 'RGB')
            if row.get('mask'):
                with Image.open(row['mask']) as source:
                    mask = source.convert('L')
                if mask.size != image.size or mask.getextrema()[1] < 128:
                    raise ValueError('Mask must match the source image and contain foreground')
                image.putalpha(mask)
            seed = int(row.get('seed', request.get('seed', 42)+index))
            mesh_path = Path(row['mesh'])
            glb, generation_timing = model.texturing_runtime.run(
                mesh_path, image, seed, resolution, item.check)
            glb.visual.material.alphaMode = request.get('alpha_mode', 'OPAQUE')
            destination = output / (row['object_id']+'.glb')
            material = glb.visual.material
            asset = dict(object_id=row['object_id'], asset=destination.name,
                         model='microsoft/TRELLIS.2-4B', source_frame='y_up',
                         representation='mesh_pbr', metric_reconstruction=False,
                         alpha_mode=material.alphaMode,
                         camera_pose_estimated=False, seed=seed, pipeline='texturing',
                         profile='texturing'+str(resolution), actual_resolution=resolution,
                         sampling_steps={'texture': model.texturing_runtime.steps}, geometry_preserved=True,
                         vertices=len(glb.vertices), triangles=len(glb.faces),
                         base_color_texture_size=list(material.baseColorTexture.size),
                         metallic_roughness_texture_size=list(material.metallicRoughnessTexture.size),
                         inputs={'image': {'path': row['image']},
                                 'mesh': {'path': str(mesh_path), 'bytes': mesh_path.stat().st_size}},
                         generation_seconds=time.perf_counter()-object_started,
                         generation_timing=generation_timing, export_timing={}, outer_timing={},
                         runtime_backend='corex_eager', latent_reuse=False,
                         geometry_from_input=True, quantization=False)
            prepared.append((glb, destination, asset, object_started, time.perf_counter()))
        result = dict(status='ok', provider='trellis2', model='microsoft/TRELLIS.2-4B',
                      assets=[], cache_hit=False, asset_cache_hit=False,
                      representations=['mesh_pbr'], mode='texturing',
                      timing={'queue_seconds': started-item.arrived,
                              'gpu_stage_seconds': time.perf_counter()-started},
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
                      memory_budget_gib=model.config['memory_budget_gib'],
                      process_memory_limit_bytes=50_000_000_000, gpu_headroom_gib=2)
        return prepared, result, started
    finally:
        model.current = None
