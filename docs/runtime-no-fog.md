# macOS 运行时透明材质兼容

`scripts/runtime/codex-pet-composition.sh` 是一个可选的 macOS 本地辅助脚本，用于检查、应用或恢复 Codex 宠物容器的透明材质设置。它只修改目标配置项，应用前会创建备份。

优先使用 Codex 内置入口：`Help > Internal Debug > Pet > Force CSS pet material`。只有在该入口不可用且确认当前 Codex 版本兼容时，才运行辅助脚本。

```bash
zsh scripts/runtime/codex-pet-composition.sh status
zsh scripts/runtime/codex-pet-composition.sh apply
zsh scripts/runtime/codex-pet-composition.sh restore
```

这是 macOS 专用的本地修复，不是 Windows 安装包的组成部分。Codex 更新后应先运行 `status`，不要盲目重复应用旧补丁。
