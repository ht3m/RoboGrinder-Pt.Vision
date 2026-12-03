# 开发和实验导航

所有命令从项目根目录执行。根目录三个 `*_app.py` 只启动程序，实际代码在包目录。
改算法读 `pipelines/`，改交互读 `ui/`，改数据读写读 `data_io/`，改 SDK 行为读 `camera/`。
包内模块使用 `from pipelines.sam2 import ...` 等绝对导入，不额外改 `sys.path`。

独立标定板识别入口为 `board_test.py`，实现位于 `camera/board_test.py`。
`recognize` 接受 SDK 对象与图像/点工厂，可用模拟对象离线测试；SDK 仅在 main 执行时导入。
不接入机器人、不计算完整手眼变换，使用说明见 USAGE。测试：
`python -m unittest tests.unit.test_board_test -v`。

手眼配对采集由薄入口 `hand_eye_app.py` 启动 `ui/hand_eye.py`。
`camera/hand_eye.py` 的 `capture_pair(recognize_board, read_tcp, config)` 独立配对快照及检查前后变化，
`HandEyeDevices` 显式连接/关闭相机和 EFORT，并复用板测试的 `recognize`。
`robot/efort.py` 负责 EFORT 的显式连接生命周期与只读 TCP；`tools/efort_tcp.py` 继续作为单次 CLI。
`data_io/hand_eye.py` 负责批次创建、UUID 防重和完整保存计数；数据格式见 DATA_FORMAT。
GUI 用一个带命令队列的 QThread 创建和持有 SDK 对象，所有连接/读取/断开调用保持同一线程，
控件仅由主线程更新。`create_window(backend_factory=..., output_root=..., save_func=...)` 支持模拟注入；
打开界面不连接设备。回归：`tests/unit/test_hand_eye.py` 和 `tests/gui/smoke_hand_eye_gui.py`。
脚本路径形式的测试只在开头加入项目根目录，以便不依赖 pip editable 安装。

## 测试平台中英文界面

CAD 实验从 SAM 候选进入。样件解析几何和面号在 `pipelines/bevel_model.py`，
粗配准、稳健精配准及分面在 `pipelines/cad_registration.py`。局部坐标列为 CAD X、Z、Y−50；
Pose.camera/local 在此坐标与相机毫米坐标间转换。register 返回 Trace，stage 是最后成功阶段。
`ui/cad_views.py` 生成像素层、CAD 投影、截面及交点，`ui/cad_panel.py` 管理交互。
精配准使用平衡深度分组的点到有界面距离，粗配准用高程分带的平面投票并保留多解。
GUI 回归：`python tests/gui/smoke_cad_gui.py <capture> <mask.png>`（使用同帧已对齐的二值 mask）。

法线显示使用 `ui.views.normals_rgb`，只读取保存的法线，不在浏览时重新计算。
点云 Jet 在完整对齐网格计算颜色，再按 `cloud_ids` 采样；仍复用 `_selected_mask` 高亮。
回归：`python tests/gui/smoke_normals_gui.py`（合成输入，检查视角、索引、双语、旧样本及纯 2D 切换）。

`ui/language.py` 提供仅供 lab 使用的文字控件，保留中文源串并在切换时重绘文字，不重建控件。
新界面文字使用该模块的 QLabel/QPushButton/QComboBox 等（仅替换显示文字，不修改 itemData）。
`ui/lab_strings.py` 的 `EN` 集中存中英对照；动态消息用 `{0}`、`{1}` 按源串格式化值的顺序匹配，
多行逐行翻译。新增错误提示也在此补译文，不让 pipelines 依赖 Qt。
编辑框只翻译 placeholder；不得翻译用户文本、JSON、路径、模型回复或协议字段。
新增 VLM 模式的英文默认模板放 `EN_PROMPT_TEMPLATES`，中文默认仍在 `pipelines/vlm.py`。
切语言不能触发路线/目标切换回调或清空结果；修改后跑 `tests/gui/smoke_language_gui.py`，
它使用临时设置和合成图片检查状态保留、默认/自定义模板、动态提示和独立进程重启记忆。

## 最小独立实验

下面代码可在根目录的临时 Python 脚本或交互环境运行，无需 GUI、相机或在线模型。
示例种子坐标对应现有样本附近的纸箱区域，换图时需要重选。

```python
from project_paths import CAPTURES, RESULTS
from data_io.samples import load_sample, masked_aligned_points
from data_io.results import save_result
from pipelines.plane import grow_plane

sample = load_sample(CAPTURES / "20260922_180745")
params = dict(seed_radius=8, normal_radius=2, angle_deg=25.0,
              distance_mm=2.0, max_step_mm=5.0)
seed_uv = (1000, 600)
result = grow_plane(sample.xyz_aligned_mm, sample.valid_aligned, seed_uv, **params)
points_mm, pixel_ids = masked_aligned_points(sample, result.mask)
folder = save_result(
    RESULTS, sample, "plane_baseline", result.mask,
    parameters={"seed_uv": seed_uv, **params},
    metrics={"plane_rms_mm": float(result.rms_mm)},
    aligned_bgr=sample.aligned_bgr,
)
print(folder, len(points_mm))
```

新算法可采用 `run_xxx(aligned_bgr, xyz_mm, valid, **params)`，按需要接收输入，
返回原图尺寸的 bool mask 和自己的指标；不必为了统一接口接收不用的数据。
已有函数分别是 `pipelines.sam2.run_sam2`、`pipelines.plane.grow_plane`、
`pipelines.vlm.request_vlm` / `parse_targets`。函数内不读 GUI、不连接设备。

`pipelines.polygon_prompt.polygon_prompt(vertices, image_shape, negative_count=..., margin_px=..., positive_points=...)`
为人工 SAM2 生成外接框和负点（后 3 个参数须按关键字传入），不加载模型。候选最多 65×65 个规则网格位置，
先筛除多边形内部/边界及避让范围，再确定性最远点采样；细小外部区域可能被网格漏过。
GUI 在 `_recompute_polygon` 缓存生成提示，在 `_prompt_parts` 与手动点合并；只在编辑提示或调参时重新生成。
顶点和闭合操作保存在 prompts 历史中，撤销可退回闭合状态；保存从 sam_run_context 读取运行快照。

纯 2D 用 `data_io.images.load_image(path)`；需要导入时调用 `import_images(paths, destination)`。
`ImageSample` 与相机 `Sample` 共用 path、sample_id、aligned_bgr、has_depth。
访问深度/XYZ、调用 `masked_aligned_points` 前检查 has_depth；不要为照片补零数组假装 RGB-D。
SAM/VLM 只接收图像，因此核心算法无需区分来源；`save_result` / `save_vlm_result` 自动选择结果 v1/v2。

## 接入 GUI 时改哪里

`ui/lab.py` 的 `LabWindow` 仍在 `main()` 内，维持现有简单结构。
当前路线顺序是 0 人工 SAM、1 平面生长、2 VLM/SAM。增加路线时检查这些明确的接入点：

| 位置 | 负责什么 |
|---|---|
| `__init__`、`_route_changed` | 路线下拉框、参数面板的显示/隐藏 |
| `_add_prompt`、`_update_prompt_view` | 接收点/框并画出提示 |
| `_read`、完成回调 | 后台计算，返回结果；不要从 worker 访问控件 |
| `_selected_mask` | 返回当前路线 mask，二维和点云共用 |
| `_save_current_result` | 保存此次实际使用的参数/提示/模型信息 |
| `_sample_ready` | 换样本时清除旧提示、旧结果 |
| `_clear_sample`、`_set_depth_available` | 清理旧图/点云/提示、按是否有深度隐藏页签和禁用路线 |
| `source_kind`、`refresh_samples`、`_import_files` / `_import_folder` | 两种输入列表、系统多选/文件夹导入 |

参数在启动计算前从控件取出并组成一次运行的快照；保存结果用这个快照，
不能用运行后又被修改的控件值。VLM 控件独立在 `ui/vlm_panel.py`，
模板和坐标解析在 `pipelines/vlm.py`。右侧滚轮防误调由 `ui/controls.py` 负责。
VLM 四点模式名/kind 为 `quad`，原始 JSON 的 quad 是 4×2 坐标；解析为原图像素后通过 polygon_prompt
校验。`VlmPanel._refresh_quad_hint` 复用多边形提示生成，`prompt_parts` 输出外接框/负点，
`ui/lab.py` 在 `_update_prompt_view` 绘制四点。四点坐标在 8 个控件中编辑，不走普通单点点击逻辑。
`ui/views.py` 是不依赖 Qt 的图像/点云数组处理函数，可供脚本复用。

## 路径与数据规则

- 默认 `captures/`、`images_2d/`、`results/`、`.env` 通过 `project_paths.py` 定位；从其他工作目录启动也指向本项目。
- 显式传入的相对路径（如 `--captures`、`--sam2-dir`）仍相对于启动命令的工作目录。
- 不修改 `captures/`。实验输出另存 `results/<sample>/<时间>_<route>/`，重复保存自动加序号。
- 模型权重留在外部 `AiModels/sam2`；密钥留在根目录 `.env`，不打印、不存进实验记录。
- 图像是 BGR uint8；SAM 输入时转换 RGB。深度/XYZ 单位 mm，点 `(u,v)` 对应数组 `[v,u]`。
- mask 必须与 `aligned_bgr` / `xyz_aligned_mm` 对齐，不能直接套用独立 `2d.png` 的坐标。
- 文件重排没有改变数据 schema；完整格式见 [DATA_FORMAT.md](DATA_FORMAT.md)。

## 运行测试

```powershell
# 单元测试：无网络，不连接相机
python -m unittest discover -s tests -v

# 模拟 VLM + SAM 和相机参数界面
$env:QT_QPA_PLATFORM = "offscreen"
python tests/gui/smoke_vlm_gui.py
python tests/gui/smoke_parameter_gui.py
python tests/gui/smoke_image_gui.py  # 合成图片导入、来源切换、SAM/VLM、保存和加载失败清理
python tests/gui/smoke_polygon_gui.py  # 真实鼠标事件、闭合/撤销、自动负点、保存；模拟 SAM

# 读取项目 captures 中的真实样本，仍然不连接相机/在线服务
python tests/gui/smoke_lab_gui.py
python tests/gui/smoke_plane_gui.py
Remove-Item Env:QT_QPA_PLATFORM

# 显式在线联调：同一图片发起三次 API 请求，再运行本地 SAM2 tiny
python tests/live/live_vlm_sam2.py captures/20260922_180745 --sam2-dir "..\AiModels\sam2" --target "右侧向外翻开的纸箱盖板"

# 对比同一个样本的两次分割（将占位目录替换为实际结果路径）
python compare_results.py "results/<sample>/<run_a>" "results/<sample>/<run_b>"
```

只整理代码结构时不必重复在线调用，单元测试和模拟 GUI 能验证导入、交互和数据传递。
`reports/parameter_group_comparison.json` 是之前相机参数组调查的静态记录，不是运行配置。

## 旧模块迁移表

三个 GUI/采集启动命令与 `compare_results.py` 不变。旧的内部模块导入改为下表；
不保留一套重复的兼容模块，避免后续改错文件。

| 原文件 | 当前实现 |
|---|---|
| `camera_app.py` | `camera/preview.py`，根目录只保留启动入口 |
| `parameter_app.py` | `ui/parameters.py`，根目录只保留启动入口 |
| `lab_app.py` | `ui/lab.py`，根目录只保留启动入口 |
| `capture_io.py` / `parameter_io.py` | `camera/capture.py` / `camera/parameters.py` |
| `sam2_pipeline.py` / `plane_pipeline.py` / `vlm_pipeline.py` | `pipelines/sam2.py` / `pipelines/plane.py` / `pipelines/vlm.py` |
| `sample_io.py` / `result_io.py` | `data_io/samples.py` / `data_io/results.py` |
| `lab_views.py` / `qt_controls.py` | `ui/views.py` / `ui/controls.py` |
| `vlm_panel.py` / `parameter_labels.py` | `ui/vlm_panel.py` / `ui/parameter_labels.py` |
| `tests/test_*.py` | `tests/unit/test_*.py` |
| `tests/smoke_*.py` / `tests/live_vlm_sam2.py` | `tests/gui/smoke_*.py` / `tests/live/live_vlm_sam2.py` |
| `DATA_FORMAT.md` | `docs/DATA_FORMAT.md` |
## 独立两点测量窗口

`measurement_app.py` 是薄入口；`ui/measurement.py` 的 `create_window(camera_index=0, acquire=None)`
创建窗口，支持注入模拟采集函数。`camera/measurement.py` 仅在点击拍摄后加载 SDK，
每次连接/采集后 finally 断开，不改相机参数组，不依赖法线/MRAW 导出。
轻量帧通过 `data_io/measurement.py` 保存为独立 accuracy_capture v1；原完整采集契约不变。
`pipelines/point_distance.py` 按原始 organized XYZ 的逐行扁平索引计算毫米距离；
GUI 将 VTK point ID 映射回原始索引，不使用鼠标射线插值坐标，也不抽样显示点。
采集、保存和读取在 QThread 中运行，GUI 更新留在主线程；重拍/失败清理状态，关闭等待 worker 完成。
模拟回归：`python tests/gui/smoke_measurement_gui.py`（设置 `QT_QPA_PLATFORM=offscreen`）；
单元测试：`python -m unittest tests.unit.test_point_distance -v`。

## 离线手眼固定点求解

`hand_eye_calibration_app.py` 薄入口 → `ui/hand_eye_calibration.py`；
`data_io/hand_eye_calibration.py` 校验批次、读取按 index 排序的帧、保存报告；
`pipelines/hand_eye_calibration.py` 提供 `split_indices`、`fit_fixed_point`、
`calibrate_and_validate`，不依赖 Qt，不自动加载 SDK 或连接设备。
固定点眼在手上模型最小化三维残差：中心化相机点，对每个旋转候选用线性最小二乘消去平移与固定点，
再进行 SO(3) 多初值优化。初值和选择只依据计算集，验证集仅用于最后的残差评估。
检测观测点不变/共线、机器人单轴旋转及局部 Jacobian 退化。

GUI 在开始任务前抓取路径/数组/分组/参数快照，QThread 只做 IO 与算法；绘图和控件更新在主线程。
改参数清空分组和结果，失败不复用旧结果，保存同一报告快照，关闭等待当前任务结束。
`python -m unittest tests.unit.test_hand_eye_calibration -v` 验证已知真值、米/毫米、退化、验证无泄漏及 IO；
设置 `QT_QPA_PLATFORM=offscreen` 后运行 `python tests/gui/smoke_hand_eye_calibration_gui.py`，
覆盖合成批次读取→拆分→计算→导出、参数失效、读取失败和计算中关闭。均不连接设备。

## 完整采集 GUI 与机器人配对

`camera_app.py` → `ui/collection.py` 默认按钮式窗口；`--legacy` 显式转交 `camera/preview.py`。
`camera/collection.py.CollectionDevices` 持有连接、当前 Capture 及 MRAW 缓存，所有 SDK 操作（含 PLY 保存、断开）
都由 GUI 同一队列 QThread 执行。GUI 仅接收数组预览和普通字典，不持有 SDK 对象；重拍先释放旧缓存。
`camera.capture.capture` 的可选 before_capture / after_capture 回调紧贴 `capture_2d_and_3d` 前后，
后回调在法线提取、MRAW 导出之前运行。机器人快照在拍摄时冻结，保存不重新采样。
`capture(..., export_mraw=True)` 默认保持旧行为；GUI 的“保存 MRAW”在开始时快照进设备配置，
为 false 时跳过导出和缓存建立，metadata 记录同一选择，关闭/失败清理兼容无缓存帧。
`data_io/robot_context.py` 加载/校验标定来源，校验工具和运动阈值，并组合毫米变换；新字段保持采集 v1 兼容。
显示复用 Qt-free `ui.views`，三维页签按需加载 PyVistaQt；不自动重算原始法线。

单元测试 `tests/unit/test_collection.py` 覆盖真实 capture 函数的模拟 SDK 调用顺序、组合方向、快照独立性、
工具/控制器/运动拒绝、旧标定工具恢复、完整 IO 及失败重试。`tests/gui/smoke_collection_gui.py` 为合成输入 GUI 回归，
覆盖法线与三维页签、单帧防重、两次计数、保存/拍摄失败、离线读取和拍摄中关闭，检查设备操作线程一致。
这些测试均不连接硬件。新版入口不提供调参，仍用 parameter_app.py。
