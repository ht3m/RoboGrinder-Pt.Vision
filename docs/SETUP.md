# 安装与配置

返回 [README](../README.md) · 下一步 [操作手册](USAGE.md)

## 1. Python 与基础依赖

独立分享查看器直接在支持 DecompressionStream（deflate-raw）的新版 Edge 或 Chrome 中打开。完整点云使用 WebGL，查看器运行所需代码均内嵌在 HTML 文件中。

本项目使用 Python 3.10+ 的语法，当前验证环境为 **Windows + 64 位 Python 3.11**。
Mech-Eye SDK 的兼容范围还应按所安装的 SDK 版本确认，不把 SDK 支持旧 Python 理解为本项目也支持。
首次克隆后进入包含 `lab_app.py` 的项目根目录：

```powershell
conda create -n mecheye python=3.11
conda activate mecheye
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

已有 `mecheye` 环境时跳过创建步骤。`requirement.txt` 转引同一个依赖清单，不用重复安装。
GUI 的 SAM2 路径记忆存于项目 `.lab_settings.ini`（Git 忽略），删除此文件可清除记忆；不包含密钥。
清单提供基础依赖范围，不包含 PyTorch、SAM2 源码或任何模型权重，也不是精确版本锁文件。
仅启动离线平台不会加载 SAM2，也不会连接相机。仓库不携带实验图片；首次使用可采集一组数据，
或把已有完整采集目录复制到 `captures/`，格式见 [数据契约](DATA_FORMAT.md)。
也可在平台导入手机/普通图片到 `images_2d/`，测试不依赖深度的路线；无需相机 SDK 标定数据。
照片读取新增 Pillow 依赖，用于 EXIF 方向校正；旧环境缺少时重新运行上述 requirements 安装命令。

## 2. 相机与网络（仅采集、相机参数 GUI 需要）

安装与相机固件适配的 [Mech-Eye SDK / Viewer](https://downloads.mech-mind.com/)，
Python 包为 `MechEyeAPI`；本机已使用 API 2.6.0 验证。
相机需要供电、网线，并与电脑相机网卡位于可通信的网段；先在 Viewer 中确认可以连接。
IP 应按实际网络设置，不能照抄某台实验相机的地址。

关闭 Viewer 或其他占用相机的程序后，再启动本项目：

```powershell
python parameter_app.py   # 搜索相机，或手动输入相机 IP
python camera_app.py      # 按发现列表选择相机，默认编号 0
```

这两个窗口应按需分别使用，避免同时连接同一台相机。相机预览 CLI 使用发现编号 `--camera`，
没有 `--ip` 参数；直接 IP 连接在参数管理 GUI 中。离线算法平台无需配置相机 IP。

## 3. 本地 SAM2（人工分割、VLM 后续分割需要）

先按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 为实际系统/GPU 安装
匹配的 `torch` 和 `torchvision`，再安装 [官方 SAM2 仓库](https://github.com/facebookresearch/sam2#installation)。
官方当前要求 Python >=3.10、torch >=2.5.1、torchvision >=0.20.1；Windows 官方推荐 WSL，
本项目已有原生 Windows 环境的 tiny 推理记录，不代表所有 Windows 组合都已验证。

如果已经下载仓库和权重，在 **同一个 mecheye 环境**中安装源码，例如：

```powershell
python -m pip install -e "..\AiModels\sam2"
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

GUI 要选择的是仓库文件夹，结构应类似：

```text
sam2/
├── checkpoints/
│   ├── sam2.1_hiera_tiny.pt
│   └── sam2.1_hiera_small.pt
└── sam2/configs/sam2.1/
    ├── sam2.1_hiera_t.yaml
    └── sam2.1_hiera_s.yaml
```

权重从官方来源单独下载，配置文件与权重版本要一致。扫描函数按名称配对 checkpoint/config；
只有一个 `.pt` 文件或选到 `checkpoints/` 子目录都不够。

```powershell
python lab_app.py --sam2-dir "..\AiModels\sam2"
```

代码在 CUDA 可用时选 CUDA，否则使用 CPU。首次运行要加载模型；GUI 后续复用同一个模型实例，
切换模型时重新加载。SAM2 官方可选 CUDA 扩展的安装问题见其
[INSTALL.md](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md)。

## 4. 在线 VLM（无需本地 VLM 权重）

首次配置时复制模板；已有 `.env` 时直接编辑，不覆盖：

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

根目录 `.env` 的内容格式：

```dotenv
PARATERA_API_KEY=填写你的密钥
VL_API_URL=https://llmapi.paratera.com/v1
VL_MODEL_NAME=Qwen3-VL-30B-A3B-Instruct
```

使用普通 `KEY=value` 行，可包一层引号，注释放在独立的 `#` 行；当前读取器不支持变量展开或复杂 dotenv 语法。
优先级为 **进程环境变量 > .env > 默认值**；GUI 输入框可对本次运行临时覆盖。
改 `.env` 后重启平台，程序不会把 GUI 中的 key 或配置写回文件。

发送请求会把当前对齐彩色图以 JPEG 发送到填写的 URL。每次请求独立，不携带聊天历史。
URL 可用服务根地址、`/v1` 或完整 `/chat/completions`；服务需支持兼容的多模态接口。
本地 VLM 权重直载尚未实现；如果本地服务提供同样的 HTTP API，可填写其 URL。

## 5. VS Code

打开项目根目录，选择 `mecheye` 解释器。`.vscode/launch.json` 提供四个 F5 入口。
`.vscode/settings.json` 的 `E:\Anaconda\envs\mecheye\python.exe` 是当前开发机路径，
换机器时需选择自己的解释器。离线平台 F5 配置默认找相邻的 `AiModels/sam2`，
不同布局请改 `--sam2-dir` 或在 GUI 中浏览。使用终端启动不依赖 VS Code 配置。

## 6. 常见问题

| 现象 | 检查方法 |
|---|---|
| `No module named ...` | 用 `python -c "import sys; print(sys.executable)"` 确认环境，使用同一解释器执行 pip |
| 平台没有样本 | 新克隆不会带 captures；检查完整 v1 文件集、metadata 和 `INCOMPLETE` 标记 |
| 找不到 SAM 模型 | 选择仓库根目录，检查 checkpoints 与 configs 是否存在且配对 |
| API key 已写仍未生效 | 重启 GUI，检查是否有同名进程环境变量覆盖 .env；不要打印 key 排查 |
| HTTP 401/403 | 检查 key、账号权限和模型访问权限；界面隐藏服务响应正文 |
| API 超时/连接失败 | 检查 URL、网络/代理，按需调整超时；默认 120 秒 |
| VLM JSON 解析失败 | 原始回复仍在“VLM 回复”页；修改解析区，确认坐标系后重新解析 |
| VLM 定位错误 | 检查框/点再运行 SAM，修改目标描述或坐标；合法 JSON 不代表识别准确 |
| 界面不出现 | 如果刚跑过 GUI 测试，清除 `QT_QPA_PLATFORM=offscreen` 环境变量 |
| 平面种子没有深度/法线不稳定 | 在有有效深度的平面内部重选，避开边缘和孔洞，再调整邻域/阈值 |

已验证环境与功能边界见 [当前状态](STATUS.md)。

## EFORT 独立只读诊断

`tools/efort_tcp.py` 使用 Windows 64 位 Python 和厂商 SDK V2.8 的
`test/PySamples`、`libs/x64`，通过 `--sdk-dir` 指定下载目录，不复制 DLL 到仓库，
无需新增 pip 依赖。只在显式运行命令时加载 SDK、访问控制器。
电脑有线 IP 必须能路由到控制器，脚本先检查 SDK 端口 8100，再连接读取。
EFORT SDK 自身可能在 Python 可执行文件目录创建 `log4cpp.conf` 和日志。
本机 SDK 280 与实机 OB 274 版本检查及 TCP 读取已通过，详见 STATUS.md。
此次控制器 ETH3 为 `192.168.6.12/24`，电脑有线网卡添加临时地址 `192.168.6.100/24`
（ActiveStore，重启后需重新确认），保留原地址且未添加网关。其他设备应按实际地址配置。

`hand_eye_app.py` 复用上述 EFORT SDK 及已有 MechEyeAPI、PySide6、NumPy、OpenCV，无新增依赖。
需同时保证相机与机器人网络可达，并断开占用相机的 Viewer/其他采集程序。
默认 SDK 路径由 `project_paths.EFORT_SDK` 定位，可在界面或 `--sdk-dir` 中覆盖。
此界面仅在“开始连续采集”后加载并连接 SDK；不会自动修改网卡、更新控制器或使能机械臂。

## 离线手眼计算界面

`hand_eye_calibration_app.py` 使用 NumPy、SciPy、PySide6 与 Matplotlib（已加入 requirements.txt）。
计算和绘图无需 Mech-Eye/EFORT 连接，不调用在线服务。Matplotlib 缺失时，在同一环境执行
`python -m pip install "matplotlib>=3.7,<4"`。默认单位与 ABC 约定及其限制见 USAGE.md。

## 完整采集 GUI

`camera_app.py` 默认使用已有 PySide6/PyVista/PyVistaQt，未增加依赖。三维渲染组件在首次打开三维页签时加载。
选择手眼结果并启用机器人快照后，点击开始才加载 EFORT SDK。相机/机器人 SDK 全生命周期在同一工作线程。
相机参数沿用当前组，程序只明确设置点云输出 mm；参数管理仍使用 parameter_app.py。
原命令行调参/按键预览增加 `--legacy`，如 `python camera_app.py --legacy --list-groups --no-preview`。
