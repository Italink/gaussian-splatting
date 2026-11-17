# Gosmos Trainer Adapter

## Actor Scene Capture Training

`gosmos-scene-capture/v2` 配套使用 `gosmos-capture-supervision/v2` 与 `gosmos-capture-density/v2`。三者通过 capabilities、request、Dataset hash 与 checkpoint compatibility 显式绑定。加载时需传入 `load_dataset(path, expected_schema="gosmos-scene-capture/v2")`；默认加载仍严格使用 Static Mesh exact-geometry contract。

Scene Dataset 保留原有 camera、PNG16 moments、HDR decode、transform、material metadata 与 Initial Points 格式，但不包含 `surface.ply`，`surface` 与 `surface_query` 均为 `None`。Coverage 来自选中 Primitive 的 foreground；缺失 depth/normal 以零 moment 表示，相应 loss 只消费有效 channel，不能执行 source-triangle Surface Shell 或 Surface Anchor queries。

UE 按每个 camera 的实际 foreground pixels 分配 seeds：有 depth 时 back-project；无 depth 时使用 selection bounds center 所在 camera-depth plane。Trainer 的初始化上限由 scene policy 冻结，并同时受 target/peak 约束。`capture_initialization` 可从已有有效 depth/normal 融合有至少两个不同 pose 支持的 bounded candidates，或按同一监督色彩空间重取 seed color；同pose的尺寸副本不能冒充 multi-view。无有效 depth 的原 seeds 保留明确 uncertainty，不造 source surface。

Trainer 优化 XYZ、scale、rotation、opacity 与 SH DC；保留 RGB、Coverage、SSIM 和有效 geometry moments。Depth moment error 以 conditional inverse depth 归一化，避免除以很小的 Coverage；second-moment concentration 只用于稳定 core depth，不强制压平 AA/depth discontinuity。初始 local-Z 对齐可用 normal，normal scale 更薄；XYZ 仍自由优化，不执行每步投影、Surface Shell 或 Surface Anchor queries。

`capture_density` 将带 multi-pose support 的 Coverage/detail demand 与 joint optimization pressure 分开，使用实际 contribution、depth/normal consistency、grace 和 stable IDs 形成 split/prune plan。Behind-surface occlusion 不作 free-space contradiction；单 view、大 radius、黑色或低 opacity 均不能独立触发删除。Children 沿受支持的 tangent 放置。Allocation 饱和时回收 persistent conflict donor 后重分配，否则记录 unmet demand；Refinement 继续 prune persistent conflict，但不再创建 children，保证已有点的优化时间。cycle-end target 与 transient peak 在 apply 前验证。Scene peak 的硬上限为5M，不能隐式扩到5.5M。

Bootstrap 收集 geometry evidence，Allocation 允许有支持的 growth 与 budget-neutral reallocation，Refinement 只保留 persistent-conflict prune。Camera sampling 先覆盖全部 observations，再将同pose低分辨率副本的末段 updates 交给 detail view。后半程使用75% uniform /25% geometry-error replay 的概率 mixture；不宣称有限窗口的严格配额。最终必须核对所有原 camera 的实际 usage。

每次 actual update 都记录 evidence。实际 forward free-space contribution 使用独立的 spill observation/pose channel；即使 projected center 被前景遮挡，仍记录可见 wings 的真实 spill。Depth conflict 与 geometry support 继续使用非 occluded 的有效 depth/normal，spill 不会单独授权 topology mutation。

Scene checkpoint payload 使用独立 `gosmos-capture-checkpoint-payload/v3`，保存模型、Adam、global/sampler RNG、geometry EMA、camera usage、stable IDs/lineage、evidence、grace、peak、loss EMA 与 mutation diagnostics。周期性 checkpoint 原子落盘；取消/失败不发布成功 result。不同 Dataset、Trainer、supervision/density、seed、updates 或 budget 明确拒绝 resume；旧 scene v2 与 exact payload 不混用。Metadata dtype、finite/range 与 pose/update bounds 必须有效。输出继续使用 standard Graphdeco PLY。

## Capture 与 PLY Color

离线已验收的 CitySample viewer 映射通过显式 scene-only request extension 选择：`"extensions": {"capture_color_adapter": "gosmos-offline-viewer-adapter/v1"}`。该版本固定为既有 `-6 EV / extended-sRGB-straight-then-premultiply / direct-display-DC`，不提供新的曝光调参。Capabilities 的 features 声明此 ID，schema/validator 拒绝其他版本及 Static Mesh exact input。

原生 `gosmos_trainer.py run --request ...` 局部选择 target cache 与 PLY writer，adapter ID 纳入 supervision/checkpoint identity；跨颜色模式 resume 明确拒绝。省略 extension 时继续使用原生 linear HDR supervision 和既有 PLY 编码。验证 runner 仅生成请求、调用原生 CLI、归档原始 stdout/diagnostics 与评估，不再修改 Trainer globals。

Static Mesh 与 Actor 的 Include Lighting 均保存未经过 exposure / tonemapping / color grading 的 linear scene radiance；关闭时保存 linear BaseColor。Capture 与 Conversion Source preview 关闭 Reflection Environment、SSR、Lumen Reflections、Fog / Volumetric Fog、Bloom，以及 Atmosphere / Cloud 合成。Actor 保留冻结的 Source World 灯光；独立 Static Mesh Asset 使用 Capture lighting settings。Preview Exposure 只影响显示，不烘焙进训练颜色。

训练、loss 与 checkpoint 中的 SH DC 均表达 linear RGB。`gosmos-standard-3dgs-ply/v1` 的交换边界按 UE importer 的既有规则使用 extended sRGB OETF 编码后再写入 `f_dc_*`，importer 执行对应 EOTF，恢复 canonical linear RGB。负值沿 linear segment 延伸，HDR 不 clamp；geometry、opacity 与训练模型本身不变。不能把训练空间的 SH DC 原样写入 standard PLY，否则 UE 会再次执行 EOTF，使中间色变暗并改变色彩比例。

`tests/fixtures/trainer_linear_color.ply` 同时由 Python export regression 与 UE `Gosmos.Ply.TrainerLinearColorExchange` 验证。直接使用 native Gaussian renderer 重放 standard PLY 时，应先将 sRGB SH DC 解码回 linear；旧版 Trainer 生成的 raw-linear PLY 需要显式使用 legacy linear 模式。

## Training 进度

`metric` event 在原有字段之外允许成对携带 `peak_gaussians` 与 `losses`。前者为本次 Trainer 执行中观测到的 Gaussian allocation peak，包含 split 的 transient points；后者为本次 update 实际参与优化的加权 loss contributions。Scene Capture 包含 RGB、SSIM、Coverage，以及有有效监督时的 Depth / Normal；缺失几何监督时省略对应项。所有 contributions 之和对应 Total Loss，不改变 loss weights 或 optimization。Exact-geometry path 使用已有 diagnostics；fast path 未计算明细时明确报告合计的 Supervision。

Scene Capture 在首个、phase 变化、最终 update 和约每0.5秒发送 metrics。新增成组的 `camera_index`、`loss_ema`、`ema_old_weight`；UE 将 raw Total Loss 与明确标注 old weight 的 EMA 分开显示。Density event 记录 mutation reason/count、saturation/unmet demand、plan identity 与时长。进度条、actual updates、component losses 和 resource snapshots 保持独立；旧基础 metric shape 继续支持。

`Scripts/Training/ValidateCapture245.py` 绑定指定 Trainer source、复核单一 Dataset hash、冻结 request/provenance，沿用已验收 batch-local color adapter，并独立评估全部217 cameras。`CompareCapture245.py` 使用原 RGB/Coverage/background/depth/normal 定义逐项判定，不用 training loss 或 composite score 代替质量门槛。现有 Dataset、已验收 PLY 和旧研究 outputs 不覆盖。UE production process smoke 使用 `GOSMOS_TEST_PYTHON` 与 `GOSMOS_TEST_CAPTURE_TRAINER_REQUEST`，直接消费冻结的 existing-Dataset request，不进行 Plan/Capture。

## Native Raster Geometry Moments

Trainer capability 现在声明 `rasterizers = ["gosmos-raster-moments/v1"]`。preflight 会读取 native extension 的 `rasterizer_contract()`；Python/native ABI 不匹配时 `ready=false`，geometry path 也会 fail closed。

`gaussian_renderer.render(..., geometry_moments=True)` 返回 `render`、`alpha`、`inverse_depth_moment`、`normal_moment`、`inverse_depth_second_moment` 与 `attribution`。所有 moments 来自同一个 raster pass：

- `attribution.visibility`：per-Gaussian visible flag。
- `attribution.contribution`：per-Gaussian accumulated compositing weight。
- `attribution.projected_footprint`：由 native radius 得到的 pixel footprint。
- `attribution.means2D.grad`：backward 后的 screen-space optimization pressure。
- 指定 `attribution_mask=(target.coverage == 0).float()` 时，额外返回 `free_space_contribution` 与 `free_space_fraction`，在相同 forward/early-out 路径按实际 `T×alpha` 累计。画外 projected center 的实际 contributors 也能获得 evidence；不以 opacity Alpha sensitivity 代替 contribution。

Core `gosmos-raster-moments/v1` 与无mask调用保持兼容；新增 `gosmos-raster-masked-contribution/v1` capability 必须由实际加载的 native binary 声明。旧 binary 即使能输出 geometry moments，也不能通过新 Trainer preflight。需要重编译 bundled rasterizer；本次 Windows evidence 使用 conda CUDA12.8、MSVC14.44、`DISTUTILS_USE_SDK=1` 与显式 conda `Library/lib` linker path，实际 binary SHA 和 build log 一并归档。

`gosmos-exact-geometry/draft-1` 使用这些 outputs 形成 differentiable loss、typed diagnostics 与 `Density Evidence`。`gosmos-source-aware-density/draft-1` 再消费 immutable snapshot/evidence/surface/phase/budget，返回 declarative `Mutation Plan`；三个层次不能直接修改彼此 state。

## Source-Aware Density Policy

`gosmos_trainer.density` 提供 geometry-aware initialization 与 deterministic allocation：

- Initial Gaussians 从 `CandidatePool` 在 target budget 内按 source priority 与 stable source ID admission；position 保持在 source surface，local-Z 对齐 normal，tangent 缺失时使用 deterministic orthonormal fallback。
- Tangential/normal scale 分离，SH DC 来自 source BaseColor，higher-order SH 为零，opacity 使用 profile-owned neutral value。Priority 不进入 loss、opacity 或 scale。
- Multi-view evidence 按 RGB、Coverage、depth、normal、shell、free-space 与 optimization pressure 分别累计 support；不足三个 views 或两个 strata 时不执行 ordinary mutation。
- Policy 只产生 keep/clone/split/reseed/prune plan。Invalid 与 persistent hard-shell state 先处理；随后 donor-first 满足 persistent `Surface Demand`，最后才按 priority 与 stable ID tie-break。
- `BudgetEnvelope` 同时验证 cycle-end target 与 atomic-apply peak；没有 donor/capacity 时输出 saturation 与 unmet demand，不 silent growth。
- Checkpoint 保存 stable IDs、lineage、anchors、priority、cooldown/grace、evidence window、budget、environment fingerprint 与 RNG state；相同输入可重放 byte-equivalent ordered plan。
- `apply_mutation_plan` 先验证纯 NumPy candidate state；`density_torch.apply_plan_to_gaussian_model` 再原子替换真实 `GaussianModel` parameter groups 并迁移 Adam state。失败完整 rollback。内部 metadata 与 optimizer evidence 不进入 standard Graphdeco PLY。

`gosmos_trainer.dataset` 是 `gosmos-model-to-gs/v2` 的唯一 Trainer-side Dataset authority。它不调用 Graphdeco COLMAP/Blender reader，也不估计 camera、depth、Coverage 或 material semantics。旧 v1 Dataset 明确拒绝，不迁移或回退。

## Loading contract

```python
from gosmos_trainer.dataset import load_dataset

dataset = load_dataset(dataset_path)
targets = dataset.load_view(camera_index)
nearest = dataset.surface_query.nearest(points_training_meters[0])
```

`load_dataset` 在返回前执行以下 fail-fast validation：

- `manifest.json` 是 `complete` commit marker，schema 与 field set 精确匹配 v2。
- 所有 artifact path 保持在 Dataset root 内，size、SHA-256 与 `dataset_sha256` 全部重算。
- `camera_index`、view paths、`inverse_depth_scale` 与必需的 `color_decode_scale` 参与 metadata hash，不允许静默重映射。
- PNG 必须是 non-interlaced raw linear 16-bit grayscale/RGBA；CRC、critical chunks、gamma、dimensions 与 channels 均验证。
- `Q/C/D/N` 满足 scaled premultiplied bounds、`C=0` exact free-space 与 foreground positive inverse-Z。`color_decode_scale >= 1` 是 per-view linear RGB scale；RGB16 解码后乘此 scale，Coverage 不缩放，保留包含光照的 HDR radiance。
- camera rotation、center、translation、pixel convention 与 UE cm ↔ training meter transform 通过 round-trip invariant。
- `surface.ply` 与 `initial_points.ply` 只接受精确的 versioned ASCII properties；invalid index、material reference、non-finite/degenerate geometry 被拒绝。

所有 validation failure 使用 `ContractError.code`；COLMAP-only directory 返回 `dataset_missing`，不会 fallback。

## Typed data

- `ViewTargets`：linear premultiplied color `Q`、Coverage `C`、premultiplied inverse-Z `D`、camera-facing normal moment `N`。
- `Camera`：exact PINHOLE intrinsics/extrinsics，以及 `ray`、`project`、positive-depth utilities。
- `CandidatePool`：ordered position、normal、float32 linear RGB、material index 与 neutral priority extension。RGB 有限且非负，可以大于 1；Initial Points PLY 的 uint8 RGB 只在加载边界归一化一次。
- `SurfaceQuery`：unsigned meter point-to-triangle distance、nearest triangle、barycentric、reference normal 与 material index。

`SurfaceQuery` 使用 deterministic median BVH；相同距离按最低 triangle index tie-break，并提供 `nearest_brute_force` 作为 CPU reference。

## Resource Collector

`process_resource_collector_v2` 在 structured `resource` events 与 final Trainer result 中显式区分以下口径：

- PyTorch process allocator 的 current/peak allocated 与 reserved bytes。
- CUDA device-global snapshot 的 baseline、sampled peak 与 delta；这些字段不表示 process attribution。
- NVML process memory；WDDM 或 runtime 无法提供时写入 `null`，并通过 `process_gpu_memory_source` 给出原因，不进行 silent fallback。
- 当前/peak process RAM 与 trainer wall time。

Collector 失败会产生 `resource_collection_failed`，不会缺字段降级继续。

## Bounded Training Hot Path

`bounded_training_hot_path_v1` 将 decoded Target 按显存预算放入 GPU cache，超限时使用 pinned CPU cache；Surface anchors 只在 Density mutation 后重建。普通 update 不构造 Python `GaussianObservation`，仅在每个 Density cycle 的最后一个 train-view window 保存 GPU evidence，并通过 `prepared_density_evidence_v1` 压缩为 per-Gaussian aggregate。未发生 mutation 时 retention 是 implicit operation，Torch parameters 与 Adam state 不会被重复重建。

## View split

Split 是 adapter contract 的 deterministic derivation，不修改 exported camera order：

- 少于 8 个 views：全部为 `train`。
- 其余 Dataset：`index % 8 == 0` 为 `acceptance`，`index % 8 == 4` 为 `calibration`，其余为 `train`。

## Canonical fixtures

- `tests/fixtures/gosmos_model_to_gs_v2`：由 UE `FGosmosDatasetWriter` 实际发布的完整 2×2 Dataset，包含 color decode scale 与对应 metadata hash。
- `tests/fixtures/png_moments_v1`：包含 subpixel Coverage、normal bias、inverse-Z 与 exact `C=0` free-space 的 raw PNG16 moments。

这些 fixtures 是后续 Rasterizer、Supervision Profile、Density Policy 与 Benchmark conformance tests 的共享输入。

## 2026-10-02 正确性修复

- RGB 与 Geometry Moments 两条 render path 均保留 linear HDR，不再 upper clamp 到 1；Surface Demand 的 color averaging 同样保留 HDR。
- Surface Shell 在每次 Exact evaluation 使用当前 XYZ 到 continuous triangle 的 unsigned nearest distance；前一次 triangle 仅作为 BVH search seed，仍验证完整 hierarchy。XYZ 可独立优化，切向移动不会被固定 anchor point 牵制。
- Packed host cache 保留 PNG16 normal 的全部 uint16 precision，strategy 为 `cpu_packed`。64 个 1024² view 的 resident host storage 从 832 MiB 增至 1 GiB。
- Compact Density 保留 hard-shell eligibility、invalid、free-space evidence 与 persistence counters；Bootstrap 和 Refinement 同样执行 safety cycle，net growth 仍只允许 Joint Allocation。Grace/cooldown、mandatory prune、donor-first RESEED 与 target/peak budget 都参与 plan。
- Per-Gaussian free-space evidence 从 exact `C=0` pixel 的 alpha 对 opacity logit 的 derivative 得到，按 opacity 与 compositing contribution 归一化；不会把全图平均 residual 分配给所有 Gaussian。Policy 要求 normalized evidence 至少 0.05、连续两个 cycle，并遵守 grace/cooldown。
- 新生成的 child 执行 source surface projection，更新 anchor；保留的 Gaussian 参数与 Adam moments 不被该操作重置。最终 checkpoint/PLY 导出前检查 finite parameters 与 hard Surface Shell，违规状态不发布成功结果。
- Training checkpoint payload 为 `gosmos-training-checkpoint-payload/v2`，保存 pending evidence window、Density persistence 与 Surface Demand history。旧 payload 明确拒绝，需重新训练。

Native extension 新增 `query_surface`，以 float64 geometry 执行 BVH nearest query，并保留最低 triangle ID 的 deterministic tie-break。需要重新 build bundled `diff-gaussian-rasterization` 才能使用 CUDA query；缺少该入口时使用 exact CPU query，结果语义相同但开销较大。2026-10-02 已在本机 Python 3.10 / PyTorch 2.7.1+cu128 / RTX 5090 D 环境完成 build 与 CUDA regression tests。

131 项 Gosmos tests 通过，包括 HDR render/backward、packed normal、CPU/CUDA nearest-query differential、Density safety、Adam migration、checkpoint/resume 与 standard PLY smoke。历史 v1 geometry workload 的局部 query timing 不代表 current v2 的 7000-update quality/performance acceptance。
