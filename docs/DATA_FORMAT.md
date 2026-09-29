# 离线采集数据 v1

返回 [README](../README.md) · [开发指南](DEVELOPMENT.md)

采集入口：`camera.capture.capture(camera) -> Capture`。
保存入口：`camera.capture.save_capture(shot, output, previews=None) -> Path`。
`camera/preview.py` 负责预览与快捷键；算法不要依赖它。

## 编号与完整性

文件夹按**采集开始时间**编号 `YYYYMMDD_HHMMSS`，精确到秒。
同秒采集/重复保存加 `_01`、`_02`，绝不覆盖已有目录。
metadata 中的采集时间与保存时间分开记录，包含本地 UTC 偏移。
这些时间来自电脑时钟，不是相机硬件时间戳。

保存过程中存在 `INCOMPLETE` 文件，全部完成才移除。
读取器须拒绝存在该标记或缺少 metadata 的目录。失败文件保留供排查。
`schema_version` 为 1；将来不兼容的字段/单位/坐标含义变更须升版本。
旧采集目录没有 schema_version，不能当 v1 数据直接使用。

## 文件

| 文件 | 内容 |
|---|---|
| `2d.png` | SDK 原始 2D 图，无损、未缩放；OpenCV 读取为 BGR 或灰度 |
| `depth_mm.tiff` | SDK 原始 float32 深度，单位 mm，无效值保持原样 |
| `aligned_bgr.png` | SDK 纹理点云的 colors()，与 xyz_aligned_mm 逐像素对应 |
| `geometry.npz` | 下面四个无 pickle 的 NumPy 数组 |
| `calibration.json` | 深度/纹理相机内参、畸变及 depth_to_texture 旋转与毫米平移 |
| `parameters.json` | 拍照前读取的当前参数组名及所有可用参数的实时值、类型、枚举标签 |
| `metadata.json` | schema、编号、时间、耗时、设备/固件/API 版本、单位、尺寸、文件清单 |
| `cloud.ply`、`cloud_textured.ply` | 方便外部软件查看的 SDK 点云，单位 mm；不要假设其点序等于像素索引 |
| `depth_jet.png` | GUI 保存时附加的深度预览，仅用于看图，不用于计算 |

geometry.npz 的字段：

- `xyz_depth_mm`: float32 `[Hd, Wd, 3]`，XYZ 顺序；对应原始深度栅格。
- `valid_depth`: bool `[Hd, Wd]`，XYZ 全部有限且 Z > 0。
- `xyz_aligned_mm`: float32 `[Ha, Wa, 3]`，SDK 纹理点云的 vertices()。
- `valid_aligned`: bool `[Ha, Wa]`，同上有效性规则。

两个 XYZ 数组都是 SDK 相机坐标系中的坐标。图像索引用 `[v, u]`，
扁平索引按行优先 `v * width + u`。不要删除无效像素后再保存 organized 数组。
深度无效值和 XYZ 无效值不强制改写；计算时始终应用 valid 掩码。

## SAM / VLM / 平面算法如何读

离线 pipeline 直接用 `data_io.samples.load_sample(path)` 读取并校验完整的 v1 样本，
`data_io.samples.list_samples("captures")` 按编号列出有效样本。
对齐图上的 bool mask 使用 `data_io.samples.masked_aligned_points(sample, mask)`，
同时得到毫米 XYZ 和原始逐行扁平像素索引；无效 XYZ 会自动排除。
列举时会逐个校验数据，样本很多时首次扫描可能耗时。

首选在 `aligned_bgr.png` 上选点、画框和做分割，mask 可以直接索引 xyz_aligned_mm。
这张图是 SDK 对齐纹理，不保证每个像素都有有效三维数据；应显示有效深度覆盖率。
`2d.png` 是独立保留的原始彩色图，**即使尺寸相同也不要默认与深度/对齐点阵同坐标**。
若算法必须在原始彩色图操作，应另行实现并验证标定映射与遮挡处理。

```python
import json
from pathlib import Path
import cv2
import numpy as np

sample = Path("captures/20260922_180000")
assert not (sample / "INCOMPLETE").exists()
meta = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
assert meta["schema_version"] == 1
bgr = cv2.imdecode(np.fromfile(sample / "aligned_bgr.png", np.uint8), cv2.IMREAD_COLOR)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # SAM2 输入 RGB
with np.load(sample / "geometry.npz", allow_pickle=False) as data:
    xyz = data["xyz_aligned_mm"]
    valid = data["valid_aligned"]
# mask 是针对 rgb 生成的 bool [H,W] 数组
# points_mm = xyz[mask & valid]
# pixel_ids = np.flatnonzero(mask & valid)  # 后续降采样/滤波仍保留来源索引
```

## 采集参数与范围

采集明确设置 SDK 点云单位为毫米；参数和标定在采集时读取，Enter 不再重新读取相机。
不可读/新类型参数在 parameters.json 中明确标记 unavailable，不静默省略。
参数快照包含未持久化的实时设置，但不是 SDK 可直接导入的参数组备份。
“原始”指 SDK 返回、未经本程序后处理的数据，可能已经过相机内部平滑/滤波。
不保存派生法线、SAM mask 等算法结果，它们应随 pipeline 实验单独保存。
目前不保存 MRAW，也没有相机内部后处理的离线重放入口。

## 分割实验输出 v1

`save_result(...)` 写入 `results/<sample_id>/<YYYYMMDD_HHMMSS>_<route>/`，同秒重名加序号。
输入 mask 必须是 bool `[H,W]`，与 sample.valid_aligned 同尺寸；route 只允许字母、数字、下划线和连字符。

| 文件 | 内容 |
|---|---|
| `mask.png` | 原图大小单通道 uint8，0 背景、255 前景 |
| `overlay.png` | 可选，传入 aligned_bgr 时生成，仅用于预览 |
| `metadata.json` | 结果 schema_version=1，样本、路线、参数、模型、指标 |

metadata 字段：`schema_version`、`created_at`（本机带时区时间）、`sample_id`、`route`、
`mask_shape`、`coordinate_system`、`coordinate_unit`、`parameters`、`prompt`、`models`、`metrics`、`files`。
`coordinate_unit="mm"` 描述引用的三维数据，mask/提示坐标仍是像素。
`files` 列出 mask 与可选 overlay；结果不复制源图片/XYZ，复现仍需原采集目录。

通用 metrics 为 `mask_pixels`、`valid_3d_points`、`valid_depth_coverage`。
有效覆盖率为 `count(mask & valid_aligned) / count(mask)`，空 mask 记 0；
它衡量深度可用比例，不代表分割准确率。
平面路线额外写入 `plane_rms_mm`、`valid_point_fraction`、`plane_normal`、`plane_center_mm`。
SAM 路线在 parameters 中记录提示、候选编号和 `sam_score`。

`load_result(path)` 校验结果版本及 mask 尺寸；`compare_results(a,b)` 要求相同 sample_id 和尺寸，
返回像素 IoU、交集/并集像素数及有效三维点数差。两个空 mask 的 IoU 约定为 1。
这些是实验间一致性指标，没有标注真值时不能当作精度评估。
分割结果写入目前没有采集目录的 `INCOMPLETE` 标记，保存报错后应检查目录，不视为成功结果。

## VLM 实验输出（独立于采集数据）

`results/<sample_id>/<YYYYMMDD_HHMMSS>_vlm/` 保存独立 VLM 实验，同秒重名添加序号。
`reply.txt` 是原始文本回复；`vlm.json` 为 VLM 结果 schema_version 1，包含 sample_id、
created_at 和 experiment。experiment 包含 request（实际 prompt、模板、目标描述、
mode、endpoint、model、图像尺寸、temperature、max_tokens、timeout）、response
（原始 text、finish_reason、usage）、edited_response、default_coordinates、
targets_pixel 及 selected_target。密钥和请求 Authorization 不保存。

targets_pixel 的每个对象包含 label、kind（box 或 point）、coordinates。
box 为 `(x0,y0,x1,y1)`，point 为 `(u,v)`，均是 aligned_bgr 网格的整数像素，
不是原始 2d.png 坐标。0–1000 坐标按 `u=x/1000*(W-1)`、`v=y/1000*(H-1)`
换算后四舍五入；原始模型坐标可在 response.text 中追溯。

VLM + SAM2 的 metadata.json 在 prompt 中记录同一 experiment 快照；parameters
记录实际使用的 box_xyxy、positive_points_uv、negative_points_uv 和候选编号。
mask 仍与 aligned_bgr / xyz_aligned_mm 对齐。纯 VLM 输出不含 mask，
不适用于 mask IoU 比较。采集 schema_version 保持 1。
