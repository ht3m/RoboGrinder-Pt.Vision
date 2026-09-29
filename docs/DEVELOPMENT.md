# 开发和实验导航

所有命令从项目根目录执行。根目录三个 `*_app.py` 只启动程序，实际代码在包目录。
改算法读 `pipelines/`，改交互读 `ui/`，改数据读写读 `data_io/`，改 SDK 行为读 `camera/`。
包内模块使用 `from pipelines.sam2 import ...` 等绝对导入，不额外改 `sys.path`。
脚本路径形式的测试只在开头加入项目根目录，以便不依赖 pip editable 安装。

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

参数在启动计算前从控件取出并组成一次运行的快照；保存结果用这个快照，
不能用运行后又被修改的控件值。VLM 控件独立在 `ui/vlm_panel.py`，
模板和坐标解析在 `pipelines/vlm.py`。右侧滚轮防误调由 `ui/controls.py` 负责。
`ui/views.py` 是不依赖 Qt 的图像/点云数组处理函数，可供脚本复用。

## 路径与数据规则

- 默认 `captures/`、`results/`、`.env` 通过 `project_paths.py` 定位；从其他工作目录启动也指向本项目。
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
