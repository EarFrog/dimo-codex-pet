# 迪莫 v1 正式版 — Windows

这是推荐日常使用的迪莫正式版，也是上一版稳定动画。它已经完成逐帧修复、关键接缝去抖、30 FPS 节奏校正和独立视觉检查。

- 发布版本：v1.0.0（正式版）
- 宠物 ID：`dimo-retina-sharp`
- 名称：迪莫 v1 正式版
- 备注：稳定流畅的迪莫正式版
- 动画尺寸：1536 × 1872
- 动画帧数：459 个编码帧（456 个动作帧；114 个关键接缝重建，342 个稳定帧保持不变）
- 动作帧率：30 FPS（33/33/34ms，与 60Hz 显示节奏匹配）
- 动画时长：约 24.8 秒

## 自动安装

1. 先把 ZIP 完整解压到一个普通文件夹，不要直接在压缩包预览窗口里运行。
2. 双击 `install.cmd`。
3. 安装完成后打开 Codex，进入“设置 > 宠物”，点击“刷新”。
4. 选择“迪莫 v1 正式版”。如果宠物没有显示，可在任务中输入 `/pet` 唤醒。

安装位置：

`%USERPROFILE%\.codex\pets\dimo-retina-sharp`

安装器会先校验动画文件。如果目标位置已经有同名迪莫，会在覆盖前创建带时间戳的备份文件夹。

## 手动安装

如果脚本无法运行，把下面这个完整文件夹：

`pet\dimo-retina-sharp`

复制到：

`%USERPROFILE%\.codex\pets\`

最终应存在：

`%USERPROFILE%\.codex\pets\dimo-retina-sharp\pet.json`

`%USERPROFILE%\.codex\pets\dimo-retina-sharp\spritesheet-complete-row.png`

然后回到 Codex 的“设置 > 宠物”，点击“刷新”并选择“迪莫 v1 正式版”。

## 与 v2 Beta 共存

v2 Beta 使用不同宠物 ID：`dimo-retina-sharp-v2-beta`。两版可以同时安装和选择。

## 注意

- Windows Codex 使用 Windows 用户目录中的 `.codex`。即使 Codex 的代理运行在 WSL 中，也应安装到上面的 Windows 路径。
- 如果 Windows 或 Codex 开启了“减少动态效果”，宠物可能只显示为静态图。
- 请保留文件夹名 `dimo-retina-sharp`，不要只复制单个 PNG。
