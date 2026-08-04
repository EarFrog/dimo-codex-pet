# Dimo v1 Official for Codex / Codex 迪莫 v1 正式版

<p align="center">
  <img src="pet/dimo-retina-sharp/spritesheet-complete-row.png" alt="Dimo animated pet" width="192">
</p>

这是推荐日常使用的迪莫 v1 正式版。它包含 9 组状态动画，可直接安装到 Codex 的自定义宠物目录。

> 这是非官方粉丝项目，与腾讯或《洛克王国》无关联，也未获得其背书。角色相关权利归其各自权利人所有。详情见 [NOTICE.md](NOTICE.md)。

## 安装

### macOS / Linux

```bash
chmod +x install.sh
./install.sh
```

安装完成后，在 Codex 中打开“设置 > 宠物”，点击“刷新”，然后选择“迪莫 v1 正式版”。如果宠物没有显示，可在任务中输入 `/pet`。

### Windows

下载并解压仓库，双击 `install.cmd`。更详细的说明见 [README-Windows.md](README-Windows.md)。

### 手动安装

将整个 `pet/dimo-retina-sharp` 文件夹复制到：

- macOS / Linux：`~/.codex/pets/`
- Windows：`%USERPROFILE%\.codex\pets\`

最终目录内应同时存在 `pet.json` 和 `spritesheet-complete-row.png`。

## v1 正式版资源规格

- 发布版本：v1.0.0（正式版）
- Codex 精灵图协议：v1（9 行）
- 尺寸：1536 × 1872
- 单元格：192 × 208
- 动画帧：459 个编码帧（456 个动作帧）
- 动作帧率：30 FPS（33/33/34ms）
- 总时长：约 24.834 秒
- 格式：带透明通道的 APNG
- SHA-256：`a11cfe952b4292ed27270e0f1108dbd9a75ff12357575c1850b7d9557cbdb49f`

## 开源与贡献

安装脚本和文档按 [MIT License](LICENSE) 开放。角色图像是基于第三方角色制作的粉丝衍生素材，不包含在 MIT 许可中；下载和使用者应自行确保其用途符合适用的权利与平台规则。

欢迎提交 Issue 或 Pull Request 来改进安装器、兼容性和文档。

---

The official Dimo v1 release for the Codex app, with nine state rows packaged as a legacy Codex v1 atlas.

Install with `./install.sh` on macOS/Linux or `install.cmd` on Windows, then refresh the pet list in Codex Settings. The installer code and documentation are MIT-licensed. Character artwork is fan-made derivative material and is excluded from the MIT license; see [NOTICE.md](NOTICE.md).
