# 制作依赖

## Python

Python 3.10 或更高版本，依赖见根目录 `requirements.txt`：Pillow、NumPy、SciPy 和 PyAV。依赖未锁定到原制作机的补丁版本，建议在独立虚拟环境中安装并保存自己的锁文件。

## Node.js 与浏览器

Chromium 截图和内存验证脚本使用 Node.js 18+、`playwright-core` 1.62.0 和本机 Google Chrome。因为使用 `playwright-core`，`npm install` 不会额外下载浏览器；非 macOS 环境请设置 `CHROME_PATH`。

## 可选原生工具

- Swift 5.9+ 与 macOS 系统图像/视频框架：用于 `.swift` 抽帧和插值工具。
- RIFE ncnn Vulkan：用于关键帧结点平滑；设置 `RIFE_HOME`。二进制和模型遵循其自身许可，不包含在本仓库。
- `jq`：用于安装和运行时辅助脚本中的 JSON 处理。
- `ffmpeg`：少数插值实验脚本会调用系统命令；PyAV 阶段不要求单独的 ffmpeg CLI。

Windows 安装最终宠物不需要上述制作依赖，只需运行 `install.cmd`。
