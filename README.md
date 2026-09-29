# CameraTest：采集与离线算法实验

用于 Mech-Eye PRO M 的采集/参数管理，以及基于已保存 RGB-D 数据的算法试验。
支持人工点/框 + SAM2、种子平面生长、VLM 问答/定位 + SAM2 三条路线。
这是可持续修改的实验代码；当前不包含机械臂控制、实时采集推理或模型训练。

## 首次使用

```powershell
git clone git@github.com:ht3m/RoboGrinder-Pt.Vision.git
cd RoboGrinder-Pt.Vision
conda create -n mecheye python=3.11
conda activate mecheye
python -m pip install -r requirements.txt
```

仓库只含代码、文档和合成输入的测试。相机 SDK、SAM2/PyTorch、模型权重与实验图片需另行准备。
完整步骤见 [安装与配置](docs/SETUP.md)，首次使用前可先跑本文下方的离线测试。

## 日常启动

在项目根目录启动，使用已有 `mecheye` 环境。常用入口仍保持原来的名字：

```powershell
conda activate mecheye
python lab_app.py --sam2-dir "..\AiModels\sam2"   # 离线测试平台
python camera_app.py                            # 相机采集，Enter 保存
python parameter_app.py                         # 相机参数组管理
```

SAM2 文件夹也可在 GUI 中选择。VLM 单独测试无需加载 SAM，密钥仍填写根目录 `.env` 的
`PARATERA_API_KEY`；URL 和模型名的默认值与 RoboVision 相同。参数说明、三条路线的操作步骤见
[使用说明](docs/USAGE.md)。现有模型、采集数据、实验输出和 `.env` 均保留原位置。
新克隆请按安装文档创建 `.env` 并填写自己的密钥，准备完整的 `captures/<sample_id>/` 样本。

## 目录怎么找

```text
CameraTest/
├── lab_app.py / camera_app.py / parameter_app.py   # 薄启动入口
├── compare_results.py                            # 两份 mask 结果对比
├── project_paths.py                              # 项目根路径，统一定位数据和 .env
├── camera/                                       # 相机 SDK 与采集
│   ├── capture.py                                # 拍照、标定、参数快照、保存
│   ├── parameters.py                             # 参数组读写与保护
│   └── preview.py                                # 采集窗口/快捷键
├── pipelines/                                    # 改算法主要看这里
│   ├── sam2.py                                   # 本地模型扫描与点/框分割
│   ├── plane.py                                  # 种子平面生长
│   └── vlm.py                                    # VLM 请求、Prompt 模板、框/点解析
├── data_io/
│   ├── samples.py                                # 读取/校验样本、mask 对应三维点
│   └── results.py                                # 保存实验、比较 mask
├── ui/
│   ├── lab.py                                    # 测试平台、路线接入
│   ├── vlm_panel.py                              # VLM 控件与交互
│   ├── parameters.py / parameter_labels.py        # 相机参数 GUI、中英文说明
│   └── views.py / controls.py                    # 图像/点云显示、滚轮保护
├── captures/                                     # 原始实验输入
├── results/                                      # 每次实验结果，按样本和时间保存
├── reports/                                      # 调查记录（如参数组对比）
├── tests/
│   ├── unit/                                     # 离线单元测试
│   ├── gui/                                      # GUI 流程测试
│   └── live/                                     # 显式运行的真实 API 联调
└── docs/                                         # 使用说明、开发指南、数据格式
```

## 测试与调试

```powershell
python -m unittest discover -s tests -v

# 两个模拟 GUI 测试：不会连接相机或调用在线模型
$env:QT_QPA_PLATFORM = "offscreen"
python tests/gui/smoke_vlm_gui.py
python tests/gui/smoke_parameter_gui.py
Remove-Item Env:QT_QPA_PLATFORM
```

`tests/gui/smoke_lab_gui.py` 和 `smoke_plane_gui.py` 使用本地已保存样本；
`tests/live/live_vlm_sam2.py` 会调用真实 VLM API 并加载本地 SAM2，需手动运行，
不包含在上面的单元测试中。各测试的输入与命令见 [开发指南](docs/DEVELOPMENT.md)。

VS Code 可在“运行和调试”中选择 **离线算法平台 / 相机采集 / 相机参数管理 / 离线单元测试** 后按 F5。
配置沿用当前 `E:\Anaconda\envs\mecheye\python.exe`；换环境时调整解释器配置即可。

## 后续怎么加算法

先在 `pipelines/` 写独立函数，用 `data_io.samples.load_sample()` 读样本，
用 `data_io.results.save_result()` 保存输出；算法可用后再接入 `ui/lab.py`。
不需要注册插件或实现统一基类。

- [开发指南：最小实验示例、接入位置、旧文件迁移表](docs/DEVELOPMENT.md)
- [数据契约：BGR/RGB、mm、像素与点云对应关系](docs/DATA_FORMAT.md)
- [当前状态：已验证功能、已知限制、后续交接](docs/STATUS.md)
- [Agent 开发约定](AGENTS.md)

首次安装依赖使用 `python -m pip install -r requirements.txt`；
`requirement.txt` 保留为兼容入口，SAM2/PyTorch 安装说明见 [安装与配置](docs/SETUP.md)。

## 提交内容

`.env`、权重、`captures/`、`results/`、设备调查 JSON 和缓存被 `.gitignore` 排除。
提交代码时同步相关文档；算法结果留在本地，按需单独分享。
第三方 SDK、SAM2 代码和权重遵循各自许可，本仓库不重新分发它们。
