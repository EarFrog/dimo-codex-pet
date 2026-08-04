# 迪莫 v2 Beta — Windows

这是按资源视频逐帧还原的实验版本。它保留用于继续比较和改进，但不替代推荐使用的 v1 正式版。

- 发布版本：v2.0.0-beta
- 宠物 ID：`dimo-retina-sharp-v2-beta`
- 名称：迪莫 v2 Beta
- 备注：按视频素材逐帧还原的实验版本
- 动画尺寸：1536 × 1872
- 动画帧数：745 帧
- 动画帧率：30 FPS
- 动画时长：24.834 秒
- 特点：视频动作顺序、冲刺、蓄力、释放和吟唱逐帧还原
- 状态：Beta，可能在视觉观感上不如 v1 稳定自然

## 自动安装

1. 先把 ZIP 完整解压到一个普通文件夹，不要直接在压缩包预览窗口里运行。
2. 双击 `install.cmd`。
3. 安装完成后打开 Codex，进入“设置 > 宠物”，点击“刷新”。
4. 选择“迪莫 v2 Beta”。如果宠物没有显示，可在任务中输入 `/pet` 唤醒。

安装位置：

`%USERPROFILE%\.codex\pets\dimo-retina-sharp-v2-beta`

安装器会先校验动画文件。如果目标位置已经有同名迪莫，会在覆盖前创建带时间戳的备份文件夹。

## 手动安装

如果脚本无法运行，把下面这个完整文件夹：

`pet\dimo-retina-sharp-v2-beta`

复制到：

`%USERPROFILE%\.codex\pets\`

最终应存在：

`%USERPROFILE%\.codex\pets\dimo-retina-sharp-v2-beta\pet.json`

`%USERPROFILE%\.codex\pets\dimo-retina-sharp-v2-beta\spritesheet-complete-row.png`

然后回到 Codex 的“设置 > 宠物”，点击“刷新”并选择“迪莫 v2 Beta”。

## 与 v2 Beta 共存

v1 正式版使用宠物 ID：`dimo-retina-sharp`。两版可以同时安装和选择。

## 注意

- Windows Codex 使用 Windows 用户目录中的 `.codex`。即使 Codex 的代理运行在 WSL 中，也应安装到上面的 Windows 路径。
- 如果 Windows 或 Codex 开启了“减少动态效果”，宠物可能只显示为静态图。
- 请保留文件夹名 `dimo-retina-sharp-v2-beta`，不要只复制单个 PNG。
