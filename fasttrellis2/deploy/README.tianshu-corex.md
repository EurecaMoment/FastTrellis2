# 天数 CoreX 部署与完整 PBR 接口

此配置用于 tianshu243 的 TG-V200 64 GiB、CoreX 1.2.0、驱动 4.3、Hygon AVX2 主机。共享源码位于 `/shared/242/hujianwei/BenchForge-develop-tianshu/third_party/FastTrellis2`，环境前缀为 `/shared/242/hujianwei/benchforge-third-party/conda/envs/fasttrellis2`。其他机器读取相同共享盘；设备编号和 SDK 由部署配置决定。

默认生成采用微软 TRELLIS.2 的 **1536³ 级联、原始全部采样步数、4K PBR**：稀疏结构 12 步、512 形状 12 步、1536 形状细化 12 步、材质 12 步。512、1024 级联、1024 直接生成也可由请求选择。模型使用原始 BF16 flow 权重；原始 FP16 VAE 检查点在运行时提升为 FP32，注意力分数与 softmax 使用 FP32，无权重量化。分块卷积和分块注意力限制中间显存，不省略体素或采样步。

模型完整件包含五个 flow、四个形状/材质/稀疏结构编解码器、原版 DINOv3、原版 RMBG-2.0，共 11 个当前功能所需的权重文件，合计 17,773,486,206 字节。它们均在共享盘本地加载。1536 级联复用 1024 细化模型，没有单独的 1536 检查点。早期下载的通用 BiRefNet 保留在磁盘，但当前正式配置使用原版 RMBG-2.0。

当前共享盘的模型配置已经完成。新部署在权重下载后运行 `python fasttrellis2/configure_tianshu_models.py --model-dir /path/to/trellis2`，即可用仓库中的两个模板生成完整离线配置；增加 `--check` 只检查所需文件，不写入配置。该工具保留原有配置的一份备份。

## 启动正式服务

```bash
root=/shared/242/hujianwei/benchforge-third-party
repo=/shared/242/hujianwei/BenchForge-develop-tianshu/third_party/FastTrellis2
source "$root/conda/etc/profile.d/conda.sh"
conda activate "$root/conda/envs/fasttrellis2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export FASTTRELLIS2_API_KEY="$(cat "$root/work/model-trellis/service-key")"
bash "$repo/fasttrellis2/start.sh" --config "$repo/fasttrellis2/deploy/config.tianshu-corex.json"
```

默认监听 `127.0.0.1:3956`，配置使用物理 GPU 15、44 GiB 框架显存预算和 low-VRAM 模型分阶段搬运。认证密钥通过环境变量传入，不写入仓库。`GET /ready` 返回实际分辨率配置、模型状态、GPU 执行数、CPU 导出数和队列长度；所有路由都要求 `Authorization: Bearer <key>`。如需其他 GPU、端口或输出位置，先修改对应部署 JSON。

服务允许 64 个已接收请求、GPU 推理单队列、2 个 CPU 导出工作线程，流水深度为 3。排队容量不等于同时进行 64 路 GPU 推理。耗时包含队列等待，最大请求期限为 3600 秒；客户端应保存返回的任务 ID 后轮询。

## 第二台实例 tianshu242

两台机器均运行同一共享源码和完整权重，默认能力均为 1536 级联＋4K PBR。242 使用 `config.tianshu242-corex.json`，作业与文件根目录为 `work/model-trellis/service-api-242`，运行缓存为 `cache/trellis2/host242`。243 原有实例保留自己的目录，242 的启动不会恢复或重写 243 的任务状态。

在 242 上执行 `bash fasttrellis2/start.tianshu242.sh` 即可按独立配置启动。该脚本激活共享 Conda 环境，设置本机独立的 Hugging Face、Triton、FlexGEMM、CUDA 缓存，并沿用同一认证密钥；密钥仍从私有文件或既有环境变量读取。242 本机同样监听 `127.0.0.1:3956`，使用物理 GPU 15。

调用方应保存任务所属实例，并向该实例轮询和下载，因为两台服务的任务记录独立。242 另以显式 `resolution:512` 完整执行了原始 RGB、原版去背景、36 步及 4K PBR 验收；这不会改变其 1536 默认配置。输出 893,264 顶点、1,419,168 面、两张 4K 贴图，GLB 163,103,456 字节；计算与导出 183.18 秒，下载重解析完成共 201.99 秒。实测报告见 `acceptance/tianshu242-native512.json`。

## 图片生成 3D

`POST /v1/objects/generations` 接收下列 JSON。`image` 使用 PNG/JPEG 数据 URI；直接传原始图片尺寸即可。透明背景图片使用真实 alpha，不透明 RGB 图片使用原版 RMBG-2.0 去背景；也可单独传与原图尺寸一致的 `mask` 数据 URI。

```json
{
  "model": "fasttrellis2",
  "image": "data:image/png;base64,...",
  "resolution": 1536,
  "cascade": true,
  "max_triangles": 16777216,
  "alpha_mode": "OPAQUE",
  "seed": 42,
  "wait": false,
  "timeout_seconds": 3600
}
```

`resolution` 可选 512、1024、1536；1024 可设置 `cascade:false` 使用直接模型。1536 保持级联。默认 `max_triangles` 为 16,777,216，保留高分辨率几何；清理过程仍会删除重复或退化面。需要更小的交付文件时可明确设置更低的面数目标。`alpha_mode` 可选 OPAQUE、MASK、BLEND，PBR 贴图保留原模型输出的颜色、透明度、粗糙度、金属度。纹理固定为 4096×4096。

通过 `GET /v1/objects/generations/{id}` 轮询。完成后 `data[0]` 返回实际 `resolution`、`pipeline`、`sampling_steps`、顶点/面数及 `file_id`；`GET /v1/files/{file_id}/content` 下载 GLB。若上游因 token 预算试图降低分辨率，此后端报错而不把降级结果标为 1536。

## 独立网格贴图

`POST /v1/objects/texturings` 对已有 GLB 网格运行原版形状编码器和纹理 flow，支持 512、1024、1536 纹理体素分辨率与 4K PBR。单个已有 UV 的网格保持顶点、面索引、UV、法线以及物体的尺度和平移；没有 UV 或含多个独立网格的输入先经 CPU xatlas 形成统一图集，因此会按 UV 接缝复制顶点，三角形几何保持。

先上传二进制 GLB：

```bash
curl --fail -X POST http://127.0.0.1:3956/v1/files \
  -H "Authorization: Bearer $FASTTRELLIS2_API_KEY" \
  -H 'Content-Type: model/gltf-binary' -H 'X-Filename: mesh.glb' \
  --data-binary @mesh.glb
```

返回的 `file_...` 作为 `mesh_file_id`；也可以直接引用本服务此前已完成生成任务的 `file_id`。上传采用流式读取，接受自包含 GLB 2.0，最大 2 GiB。贴图请求：

```json
{
  "model": "fasttrellis2",
  "mesh_file_id": "file_...",
  "image": "data:image/png;base64,...",
  "resolution": 1536,
  "alpha_mode": "BLEND",
  "seed": 42,
  "wait": false,
  "timeout_seconds": 3600
}
```

通过 `GET /v1/objects/texturings/{id}` 轮询并通过相同文件路由下载。贴图接口不接收 `cascade` 或 `max_triangles`，因为输入的网格就是待保留的几何。任务取消采用 `POST /v1/objects/texturings/{id}/cancel`；生成接口对应相同的 `/cancel` 形式。完整字段定义见同目录上一级的 `openapi.json`。

## 重建算子

编译器使用系统 GCC/G++ 11 和 `/usr/local/corex/bin/nvcc`；不能换成 Conda GCC 14，否则生成的库可能要求宿主机没有的 CXXABI。GPU PyTorch/torchvision/Triton 来自共享的 CoreX 1.2.0 厂商包目录，环境通过 `.pth` 引用这些实际包；CPU Python 依赖安装在独立环境中。

`corex-dependencies.json` 记录固定的 FlexGEMM、CuMesh、嵌套 cubvh、utils3d 提交；`corex-patches/` 保留已用于实际推理的源码移植。仓库自带 O-Voxel 源码也已移植。当前共享盘的三份外部依赖及其递归子模块，均已从现有 Git 检出完整复制到本仓库的 `third_party/`，保留独立 Git 元数据、上游源地址和本机适配。原生依赖沿用原仓库的忽略规则；重建版本及补丁由部署目录记录。使用：

```bash
python fasttrellis2/build_corex.py --source-root third_party --check
python fasttrellis2/build_corex.py --source-root third_party --apply-patches
```

构建器保留现有 CoreX PyTorch，编译 FlexGEMM、CuMesh、O-Voxel、CoreX UV raster 扩展以及 AVX2 兼容的 CPU xatlas，不下载 NVIDIA PyTorch。`--apply-patches` 可识别已应用补丁。SDK 1.2.0 的编译规则由 `corex_setup.py` 处理。CoreX UV 核心不依赖 32-lane warp 假设；已按 CPU 覆盖率和插值结果对照，并在真实 4K 材质烘焙中使用。

当前适配覆盖上述图片生成与网格贴图两条正式接口。上游通用 nvdiffrast 透视渲染、训练反向传播以及 NVIDIA 专属融合/CUDA Graph 不在本机已验证范围内；本服务通过已验证的 UV raster、原版稀疏采样和 CPU xatlas 完成 GLB 生成。

## 实际验收证据

1536 alpha 输入：原始 1800×1200 皮卡 RGB，加真实 SAM3 前景掩码，所有 48 步实际运行，不复用 latent。输出 10,035,078 个 UV 顶点、12,796,404 个面、两张 4096×4096 PBR 贴图，GLB 592,168,348 字节；重新解析检查有限几何、UV、索引和贴图尺寸通过。服务计算与导出 1080.41 秒，框架峰值 allocated 10.55 GiB、reserved 16.14 GiB。这是本机实测，不能套用上游 H100 的延迟。

原始 RGB 输入另行通过原版 RMBG-2.0 自动去背景，完整 1536 生成输出 10,253,854 个顶点、12,927,690 个面、两张 4K 贴图，GLB 600,744,616 字节。服务计算与导出 967.41 秒，另有排队等待 427.70 秒；峰值 allocated 10.58 GiB、reserved 16.20 GiB。

独立贴图通过真实 GLB 上传、原版形状编码器、1536 纹理体素、全部 12 步及 4K 双贴图验收。输入是此前模型真实生成的 610,515 顶点、967,328 面汽车网格；输出 GLB 148,633,516 字节，BLEND 透明材质。顶点和 UV 最大差异均为 0、面索引完全一致、法线最大差异为 5.96×10⁻⁸；服务计算与导出 368.60 秒，峰值 allocated 10.62 GiB。该测试使用最终源码重启的正式服务，不是模拟接口或复用材质。

详细 JSON 位于共享盘 `work/model-trellis/highest-alpha/`、`highest-rgb/` 与 `highest-texturing/`，副本随源码保存在 `fasttrellis2/deploy/acceptance/`。

参考：[微软 TRELLIS.2 原项目](https://github.com/microsoft/TRELLIS.2)、[原版 RMBG-2.0 ModelScope](https://modelscope.cn/models/briaai/RMBG-2.0)。

### TG-V200 高分辨率注意力

TG-V200 上的 BF16 推理在查询长度达到 10000、键长度达到 256 的无掩码 128 维注意力中使用 CoreX 自带的融合 SDPA。粗形采样、短序列、有掩码注意力和 FP32 VAE 继续走原计算路径。融合核保留所有 token 和采样步数；浮点归约顺序会影响相同种子的几何与材质细节。需要按原计算路径复现时，在启动服务前设置 `TRELLIS_COREX_FUSED_ATTENTION=0`。
