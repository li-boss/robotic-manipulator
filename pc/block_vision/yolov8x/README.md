# 四色积木识别服务 · YOLOv8x

本目录包含 2026 年 12 月 15 日批次的续训权重、顶面定位算法和 `jjt-detect/1` 服务。模型按 ID 0～3 识别蓝、绿、红、黄积木。服务返回原图像素坐标，不下发动作。原有的 `pc/block_vision` 入口和局域网配置保持不变。

## 下载和启动

安装 Git LFS 后，从仓库根目录运行以下 PowerShell 命令。已验证的环境为 Windows、Python 3.10.11 和 PyTorch 2.7.1 + CUDA 12.8。推理也支持 CPU。

```powershell
git lfs pull --include="pc/block_vision/yolov8x/data/a_blocks/weights/best.pt"
Set-Location pc/block_vision/yolov8x
Get-FileHash data/a_blocks/weights/best.pt -Algorithm SHA256
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

[best.pt](data/a_blocks/weights/best.pt) 应为 136714362 字节，SHA-256 为 `57b6b600b1691a2181d007ab8e811e5699a20a4aea6a0dcdac36c66cffa4072b`。如果只下载到几行文字，请检查 Git LFS 后重新拉取。若设置了 `BLOCK_VISION_WEIGHTS`，它会覆盖默认路径，显式指定 `--weights` 可优先选择权重。

将一张 640×480 的本地 JPEG 路径填入 `--source`，从本目录启动服务。按 Ctrl+C 停止。

```powershell
.\.venv\Scripts\python.exe -m camera_service.service --mode image --source 'C:\images\blocks.jpg' --top-face --port 8100 --no-jjt-log
```

另开终端运行 `Invoke-RestMethod http://127.0.0.1:8100/health`，检查 `ready` 和 `model_sha256`。默认自动选择 GPU 或 CPU，也可加 `--device cpu`。若要给局域网控制端提供服务，加 `--host` 并指定识别电脑的内网 IPv4 地址。

## 接口和验证

- `POST /detect` 使用请求体中的原始 JPEG，独立于启动图片。请求头需包括 `Content-Type: image/jpeg`、`Content-Length`、`X-Frame-Id`（32 位小写十六进制）、`X-Image-Width` 和 `X-Image-Height`。请求体最大 16 MiB。
- 模型检测阈值为 0.25，NMS IoU 为 0.50。`/detect` 仅返回分数至少 0.50 且顶面定位合格的目标。结果含中心点以及四角或旋转矩形信息。未使用 `--no-jjt-log` 时会在本机保存请求图片和诊断记录。
- 单元测试可在本目录运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests`。

## 训练记录

本次以 103 张图片训练，另取 25 张内部验证，32 张测试图片单独留出。共训练 77 轮，训练摘要记录的最佳轮次为第 57 轮。见[续训脚本](data/a_blocks/blocks_20261215_01/train_v8x_finetune.py)和[验证指标](data/a_blocks/blocks_20261215_01/train_result.json)。

`waste_vision/blocks_20261215_build.py` 和 `waste_vision/evaluate_batch_test.py` 分别用于整理和评估该批次。原图、人工标注、训练视图和上一批次初始权重未随附。推理只需本目录的最佳权重，复现原训练还需要这些本地材料。
