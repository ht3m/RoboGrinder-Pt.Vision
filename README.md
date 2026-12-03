# CameraTest：采集、标定与离线视觉实验

用于 Mech-Eye PRO M 的采集、参数管理、两点测距、眼在手上配对与离线标定，以及基于已保存 RGB-D / 纯 2D 数据的算法试验。
离线平台支持人工点/框/多边形 + SAM2、种子平面生长、VLM 问答/框/点/四点 + SAM2，以及针对固定 D 形样件的局部点云–CAD 配准诊断。
支持导入手机等纯 2D 照片，测试人工 SAM2、VLM 和 VLM → SAM2；无深度时禁用平面生长。
这是可持续修改的实验代码；当前不包含机械臂自动运动控制、打磨路径规划、实时采集推理或模型训练。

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
python camera_app.py                            # 按钮式完整采集：图像/法线/MRAW/可选 TCP 与手眼矩阵
python parameter_app.py                         # 相机参数组管理
python measurement_app.py                       # 两点测距、批次采集保存与离线读取
python hand_eye_app.py                          # 标定板识别 + 机器人 TCP 配对采集
python hand_eye_calibration_app.py              # 手眼矩阵计算、随机拆分与独立验证
```

SAM2 文件夹也可在 GUI 中选择，扫描成功后会记住路径，下次启动自动恢复。VLM 单独测试无需加载 SAM，密钥仍填写根目录 `.env` 的
`PARATERA_API_KEY`；URL 和模型名的默认值与 RoboVision 相同。参数说明、三条路线的操作步骤见
[使用说明](docs/USAGE.md)。现有模型、采集数据、实验输出和 `.env` 均保留原位置。
新克隆请按安装文档创建 `.env` 并填写自己的密钥，准备完整的 `captures/<sample_id>/` 样本。
也可直接使用左侧“导入 2D 图片（可多选）”/“导入图片文件夹”，照片复制到本地 `images_2d/`。
“输入来源”可切换相机样本与纯 2D 图像，原来的启动命令不变。
左上角“语言 / Language”可即时切换中文和 English，下次启动会记住选择。
For English users: run `python lab_app.py`, then select **English** under **语言 / Language** (top left).

## 目录怎么找

```text
CameraTest/
├── lab_app.py / camera_app.py / parameter_app.py   # 离线实验、主采集、参数管理薄入口
├── measurement_app.py / board_test.py              # 两点测距与独立标定板识别薄入口
├── hand_eye_app.py / hand_eye_calibration_app.py   # 手眼配对采集与离线求解薄入口
├── compare_results.py                            # 两份 mask 结果对比
├── project_paths.py                              # 项目根路径，统一定位数据和 .env
├── camera/                                       # 相机 SDK 与采集
│   ├── capture.py / collection.py                # 拍照、标定、法线/MRAW、设备线程缓存
│   ├── parameters.py / preview.py                # 参数组读写保护、--legacy 旧预览
│   └── board_test.py / hand_eye.py / measurement.py
├── robot/ / tools/                               # EFORT 只读 TCP 访问与诊断 CLI
│   ├── robot/efort.py
│   └── tools/efort_tcp.py
├── pipelines/                                    # 改算法主要看这里
│   ├── sam2.py / polygon_prompt.py               # 本地模型扫描、点/框/多边形提示与分割
│   ├── plane.py / point_distance.py              # 种子平面生长、原始点三维距离
│   ├── vlm.py                                    # VLM 请求、Prompt 模板、框/点/四点解析
│   ├── bevel_model.py / cad_registration.py      # 固定 D 形样件解析几何与局部配准诊断
│   └── hand_eye_calibration.py                   # 眼在手上固定点求解与独立验证
├── data_io/
│   ├── samples.py / images.py / results.py       # 相机样本 v1、纯 2D、实验结果 v1/v2
│   ├── hand_eye.py / hand_eye_calibration.py     # 手眼配对与求解报告读写
│   └── measurement.py / robot_context.py         # 精度测距批次与曝光机器人快照校验
├── ui/
│   ├── lab.py / cad_panel.py / cad_views.py      # 离线平台、CAD 配准诊断界面与视图
│   ├── vlm_panel.py / language.py / lab_strings.py
│   ├── collection.py / parameters.py / parameter_labels.py
│   ├── measurement.py / hand_eye.py / hand_eye_calibration.py
│   └── views.py / controls.py                    # 图像/点云显示、滚轮保护
├── captures/                                     # 原始实验输入
├── images_2d/                                    # 导入的手机/普通图片，保留原文件
├── results/                                      # 每次实验结果，按样本和时间保存
├── reports/                                      # 调查记录与样件面标签配置
├── tests/
│   ├── unit/                                     # 离线单元测试
│   ├── gui/                                      # GUI 流程测试
│   └── live/                                     # 显式运行的真实 API 联调
└── docs/                                         # 使用说明、开发指南、数据格式、状态台账
```

## 测试与调试

```powershell
python -m unittest discover -s tests -v

# 模拟 GUI 测试：不会连接相机或调用在线模型
$env:QT_QPA_PLATFORM = "offscreen"
python tests/gui/smoke_vlm_gui.py
python tests/gui/smoke_parameter_gui.py
python tests/gui/smoke_image_gui.py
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

`.env`、权重、`captures/`、`images_2d/`、`results/`、设备调查 JSON 和缓存被 `.gitignore` 排除。
提交代码时同步相关文档；算法结果留在本地，按需单独分享。
第三方 SDK、SAM2 代码和权重遵循各自许可，本仓库不重新分发它们。