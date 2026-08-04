# Dimo v2 Beta for Codex / Codex 迪莫 v2 测试版

<p align="center">
  <img src="pet/dimo-retina-sharp-v2-beta/spritesheet-complete-row.png" alt="Dimo v2 Beta animated pet" width="192">
</p>

这是按资源视频逐帧还原的迪莫 v2 Beta。它保留视频动作顺序、冲刺、蓄力、释放和吟唱细节，用于继续比较和改进，不替代 `main` 分支上的 v1 正式版。

> 这是非官方粉丝项目，与腾讯或《洛克王国》无关联，也未获得其背书。角色相关权利归其各自权利人所有。详情见 [NOTICE.md](NOTICE.md)。

## 安装

### macOS / Linux

```bash
chmod +x install.sh
./install.sh
```

安装完成后，在 Codex 中打开“设置 > 宠物”，点击“刷新”，然后选择“迪莫 v2 Beta”。如果宠物没有显示，可在任务中输入 `/pet`。

### Windows

下载并解压仓库，双击 `install.cmd`。更详细的说明见 [README-Windows.md](README-Windows.md)。

### 手动安装

将整个 `pet/dimo-retina-sharp-v2-beta` 文件夹复制到：

- macOS / Linux：`~/.codex/pets/`
- Windows：`%USERPROFILE%\.codex\pets\`

最终目录内应同时存在 `pet.json` 和 `spritesheet-complete-row.png`。

## v2 Beta 资源规格

- 发布版本：v2.0.0-beta
- Codex 精灵图协议：v1（9 行）
- 尺寸：1536 × 1872
- 单元格：192 × 208
- 动画帧：745 帧
- 动作帧率：30 FPS
- 总时长：约 24.834 秒
- 格式：带透明通道的 APNG
- SHA-256：`da6a8fe34a3dea6324014fd03db608f3d3a5f45e416e487f169ff3a739e0a450`

## 测试说明

- v2 Beta 使用独立宠物 ID `dimo-retina-sharp-v2-beta`，可以与 v1 正式版同时安装。
- 该版本更贴近视频素材，但视觉稳定性和自然度可能不如 v1，测试反馈请注明使用的是 `dev/dimo_2.0.0` 分支。

## 开源与贡献

安装脚本和文档按 [MIT License](LICENSE) 开放。角色图像是基于第三方角色制作的粉丝衍生素材，不包含在 MIT 许可中；下载和使用者应自行确保其用途符合适用的权利与平台规则。

欢迎提交 Issue 或 Pull Request 来改进安装器、兼容性和文档。

---

An experimental Dimo v2 Beta for the Codex app, reconstructed frame by frame from the reference video and packaged as a legacy nine-row Codex v1 atlas.

Install with `./install.sh` on macOS/Linux or `install.cmd` on Windows, then refresh the pet list in Codex Settings. The installer code and documentation are MIT-licensed. Character artwork is fan-made derivative material and is excluded from the MIT license; see [NOTICE.md](NOTICE.md).
