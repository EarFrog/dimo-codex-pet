# 精选 QA 资料

这里仅提交能够说明最终质量和构建参数的小型报告，以及一张代表性的时间线接触表。数十万张中间帧、浏览器逐帧截图、候选图和重复导出物均未上传，因为它们可由 `scripts/` 重新生成。

JSON 报告中的 `${DIMO_WORKSPACE}` 是制作工作区占位符，不是必需的固定路径。

- `v1/complete-row-build.json`：完整行封装结果。
- `v1/final-frame-audit.json`：九个状态的逐帧最终审计。
- `v1/frame-stable-build-report.json`：稳定版时间线和帧分配。
- `v1/stability-before-after.json`：稳定化前后指标。
- `v1/chromium-render-report.json`：浏览器端播放验证。
- `v1/frame-stable-timeline-contact.png`：最终时间线接触表。

`dev/dimo_2.0.0` 分支另含 `docs/qa/v2/`：最终 APNG 构建报告、745 帧单元格审计、Chromium 播放验证和 v3 接触表。完整的逐帧预览和密集序列图仍按可再生中间产物处理，不提交到 Git。
