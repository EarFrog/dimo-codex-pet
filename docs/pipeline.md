# 动画制作工程

仓库中的安装包可以直接使用；本页面向需要审阅或继续制作动画的人。v1 正式版源码位于 `scripts/v1/`，v2 beta 源码位于 `dev/dimo_2.0.0` 分支的 `scripts/v2/`。

## 环境准备

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pnpm install
```

没有 pnpm 时也可运行 `npm install`；仓库中的 `pnpm-lock.yaml` 用于复现已验证的 Node 依赖解析结果。

部分阶段还需要 Swift/macOS 图像框架、Google Chrome、`jq` 和 RIFE ncnn Vulkan。具体说明见 [`dependencies.md`](dependencies.md)。第三方参考视频和 RIFE 二进制不随仓库分发。

## v1 阶段

v1 的目录按实际制作顺序保存：

1. `dimo-video-continuous-run-20260727`：按参考视频节奏抽样、去色键并构建连续动画。
2. `dimo-mouth-clarity-run`：口部清晰度候选与对照。
3. `dimo-head-repair-run-20260728`：头部细节检查和 APNG 重编码。
4. `dimo-frame-review-20260728`：逐帧裁切、透明洞和边缘伪影扫描。
5. `dimo-complete-frame-repair-run-20260728`：修复帧重建与完整验证。
6. `dimo-high-frame-repair-run-20260802`：高帧率插值、定点转场修复和 RIFE 审计。
7. `dimo-jitter-stabilization-run-20260803`：抖动稳定化。
8. `dimo-frame-by-frame-run-20260803`：逐帧审计、关键帧结点平滑并生成最终 APNG。

这些脚本保留了原制作阶段的输入/输出约定。先从各文件顶部的常量和命令行参数确认输入，再按阶段运行；生成的 `frames/`、`work/`、`cells-*` 和截图目录不会提交到 Git。

## v2 beta 阶段

`dev/dimo_2.0.0` 的 `dimo-video-faithful-run-20260803` 以参考视频的每一帧为权威输入：先解码中心区域和前景实例，再跟踪紧裁切、净化背景与统一角色尺度，最后审计 745 个单元格、封装 APNG，并用 Chromium 验证播放和内存表现。逐步入口是同目录中的 `decode_*`、`extract_*`、`make_*`、`refine_*`、`normalize_*`、`audit_*`、`build_*` 和 `verify_*` 文件。

## 常用环境变量

- `DIMO_RUN_DIR`：覆盖 Chromium QA 脚本的阶段目录。
- `CHROME_PATH`：覆盖 Google Chrome 可执行文件路径。
- `DIMO_PROFILE_DIR`：覆盖 Chromium 内存测试的临时用户目录。
- `RIFE_HOME`：指向包含 `rife-ncnn-vulkan` 和 `rife-v4.6` 的目录。
- `DIMO_INSTALLED_APNG`：覆盖裁切审计所比较的已安装 APNG。
- `DIMO_SOURCE_VIDEO`：v2 报告中记录的可选视频标识或本地路径；脚本实际读取已解码的 `--source-dir`。

最终产物必须与分支 README 中记录的尺寸、帧数和 SHA-256 一致。精选构建报告和时间线接触表见 [`qa/README.md`](qa/README.md)。
