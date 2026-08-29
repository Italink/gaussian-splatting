# Exact Geometry Supervision Prototype

这是一个 disposable prototype，用来回答一个窄问题：在黑色、弱纹理、透明背景和薄片边缘场景中，Italink fork 当前的 differentiable rasterizer 能否提供可解释的 `Coverage Alpha`、`inverse-Z` 与 `Normal` 梯度，并补足 `RGB-only` supervision 的盲区。

它不是 Trainer、Dataset adapter 或生产实现。数值权重只用于验证 gradient availability，不代表最终 loss 配方。

## 运行

在本 worktree 根目录执行：

```powershell
& 'C:\ProgramData\miniforge3\envs\gaussian_splatting\python.exe' `
  prototypes\geometry_supervision\probe.py `
  --gosmos-root 'E:\UnrealProjects\Cosmos\Plugins\Gosmos'
```

输出：

- `prototype.html`：self-contained、可交互的 HITL review artifact。
- `run-summary.json`：machine-readable 的 loss、gradient 与 baseline metadata。

## 验证边界

- Synthetic scenes 使用当前安装的 `diff_gaussian_rasterization` CUDA extension 做真实 forward/backward。
- `Coverage Alpha` 通过全白 `colors_precomp` 的额外 raster pass 得到。
- `Normal` 通过 quaternion 派生 per-Gaussian normal，再用额外 raster pass 得到 premultiplied normal moment。
- `inverse-Z` 使用 rasterizer 已有的 native differentiable depth output。
- Vintage Camera 只用于验证真实 baseline 是否覆盖黑色/弱纹理和透明背景条件；本 prototype 不把其 transmission lens 当作 opaque pass/fail 样本。
- 额外 attribute pass 的 `means2D` gradient 属于不同 screen-space tensor。artifact 会明确展示这一限制；production 是否合并为 single-pass native outputs 留给后续实现决策。
- CUDA atomic reduction 的末位可能变化；连续两次 probe 的 observed maximum loss delta 为约 `1.4e-8`，images 与 capability verdict 保持一致。
