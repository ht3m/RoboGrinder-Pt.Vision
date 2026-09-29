# CameraTest 开发约定

这是可反复修改算法的实验代码，不是最终产品。优先短小、直接、可独立调用的函数，
避免提前搭建插件框架、通用工作流引擎或重复的配置层。

## 接手顺序

1. 先读本文件和 `docs/STATUS.md`，明确已实现/未实现的边界；不依赖聊天记录推断完成状态。
2. 按任务只读相关模块。界面接入看 `docs/DEVELOPMENT.md`，数据问题看 `docs/DATA_FORMAT.md`，环境问题看 `docs/SETUP.md`。
3. 修改前检查工作区差异；保留用户未提交修改。完成后说明改动、验证方式和仍未验证的部分。

## 代码导航与约束

- 根目录 `camera_app.py` / `parameter_app.py` / `lab_app.py` 是薄入口，不在入口堆实现。
- `camera/capture.py` 采集与保存；`camera/preview.py` 采集窗口；`camera/parameters.py` SDK 参数读写。保护 default、calib，写入后回读并保存。
- `pipelines/` 放独立算法函数（sam2 / plane / vlm），不依赖 GUI 控件、不自动连接设备。
- `data_io/samples.py` 读样本；`data_io/results.py` 保存/比较结果。数据契约见 `docs/DATA_FORMAT.md`。
- `ui/lab.py` 接入样本/算法/可视化；`ui/vlm_panel.py` VLM 控件；`ui/parameters.py` 相机参数 GUI；`ui/views.py` 是不依赖 Qt 的数组显示辅助。
- VLM 密钥用根目录 `.env` 的 `PARATERA_API_KEY`，不写入结果。模板/协议在 `pipelines/vlm.py`。
- 项目默认路径从 `project_paths.py` 导入，避免文件移动后误读子目录 `.env` 或误存 captures/results。
- `captures/`：原始实验输入，不修改/覆盖；pipeline 输出另存。
- 新 pipeline 独立模块，复用数据读取和可视化；参数通过函数参数/配置传入，不散落在 GUI 回调。接入位置/示例见 `docs/DEVELOPMENT.md`。
- RGB/BGR、mm/m、像素坐标系必须显式。SAM mask 首选配套 aligned_bgr + xyz_aligned_mm。
- 修改数据契约时同步 `docs/DATA_FORMAT.md`，不兼容修改升 schema_version。
- 不把密钥、模型权重、采集数据写入代码；不在测试中自动连接机械臂。
- 当前环境：`E:\Anaconda\envs\mecheye\python.exe`。
- 离线检查：`python -m unittest discover -s tests -v`，单元测试在 `tests/unit/`。
- GUI 模拟：设置 `QT_QPA_PLATFORM=offscreen` 后运行 `tests/gui/smoke_vlm_gui.py` / `smoke_parameter_gui.py`。
- `tests/live/` 需显式启动，会调用在线 API；结构整理无需运行。实机验证另行进行，退出时 disconnect。

## 实验与文档同步

- API/模型只在执行对应操作时加载；不要在 import 或离线测试中自动下载权重、访问网络、连接相机。
- GUI worker 内只做数据/算法工作；开始计算前抓取参数快照，保存使用同一快照。换样本/提示后清理旧结果，失败不复用旧框或 mask。
- 2D mask 与 3D 高亮共用 `_selected_mask`；显示抽样不能改变计算结果或原始像素索引。
- 新 pipeline 先实现独立函数和必要的合成输入测试，再接 GUI；无需统一基类/注册表。
- 功能/按钮变更更新 `docs/USAGE.md`；依赖/环境变更更新 `docs/SETUP.md`；输入输出变更更新数据契约；接入方式变更更新开发指南；验证范围更新 `docs/STATUS.md`。
- README 负责启动与导航，详细规则放专题文档；避免同一长段说明重复多份。
- 相机参数 GUI/adapter 保护 default、calib；采集 CLI 的旧 `--set-param` 路径尚未复用这些校验，不把它作为安全调参入口。
- 推送只包含代码、测试、文档和无密钥示例配置。检查 staged 文件，排除 `.env`、权重、采集/结果、设备调查 JSON；不要打印 key 或鉴权 header。
- 不为普通文档修改重复在线/实机测试；检查文档链接与命令路径即可。验证结论区分模拟、真实离线样本、在线 API、实机。
