# 离线采集数据 v1

返回 [README](../README.md) · [开发指南](DEVELOPMENT.md)

采集入口：`camera.capture.capture(camera) -> Capture`。
保存入口：`camera.capture.save_capture(shot, output, previews=None) -> Path`。
`ui/collection.py` 负责主采集 GUI；`camera/preview.py` 保留 --legacy 预览与快捷键；算法不要依赖它们。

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
| `geometry.npz` | 四个基础数组，加新版法线/曲率/有效法线掩码；无 pickle |
| `calibration.json` | 深度/纹理相机内参、畸变及 depth_to_texture 旋转与毫米平移 |
| `parameters.json` | 拍照前读取的当前参数组名及所有可用参数的实时值、类型、枚举标签 |
| `metadata.json` | schema、编号、时间、耗时、设备/固件/API 版本、单位、尺寸、文件清单 |
| `cloud.ply`、`cloud_textured.ply` | 方便外部软件查看的 SDK 点云，单位 mm；不要假设其点序等于像素索引 |
| `depth_jet.png` | GUI 保存时附加的深度预览，仅用于看图，不用于计算 |
| `capture.mraw` | SDK 虚拟设备文件，拍摄后立即暂存，保存时复制到样本目录 |
| `normals_rgb.png` | 新采集 GUI 保存的法线方向 RGB 预览，仅看图，不替代原始法线 |
| `robot_context.json` | 启用机器人时新增，含拍摄前后 TCP、手眼结果完整快照和组合变换；旧样本不要求 |

geometry.npz 的字段：

- `xyz_depth_mm`: float32 `[Hd, Wd, 3]`，XYZ 顺序；对应原始深度栅格。
- `valid_depth`: bool `[Hd, Wd]`，XYZ 全部有限且 Z > 0。
- `xyz_aligned_mm`: float32 `[Ha, Wa, 3]`，SDK 纹理点云的 vertices()。
- `valid_aligned`: bool `[Ha, Wa]`，同上有效性规则。

2026-10-29 起新增兼容字段（仍为 v1，旧样本不要求存在）：

- `normals_aligned`: float32 `[Ha, Wa, 3]`，SDK 返回的 nx/ny/nz，无量纲；与 `xyz_aligned_mm` 同网格、同坐标系，不重新定向或归一化。
- `curvature_aligned`: float32 `[Ha, Wa]`，SDK normals() 第四通道 curvature，原值保留。
- `valid_normals_aligned`: bool `[Ha, Wa]`，XYZ 有效、法线有限且非零；法线可能在有效三维点处仍无效。

当前调用 `capture_2d_and_3d` 后用 SDK `get_textured_point_cloud_with_normals` 计算法线，
不声明为相机侧计算，也不替换现有 pipeline 的法线算法。两份 PLY 保持原格式，不重复添加法线。
`load_sample` 暴露上述三个属性；旧样本均为 None。
新样本 metadata 的 `capture_extras` 声明 mraw/normals_aligned，缺失时读取/保存报错。
启用 MRAW 时使用当前帧的临时文件，重复 Enter 复制同一份；重新拍摄后释放旧缓存，退出正常清理。
主采集 GUI 可关闭 MRAW；metadata 新增可选 `capture_options.export_mraw` 布尔快照。
为 false 时不调用 SDK 导出、不建 MRAW 缓存、不保存 capture.mraw，capture_extras 和 files 也不声明 MRAW。
读取仍兼容没有 capture_options 的旧 v1 样本；法线及其他数据不受此开关影响。
MRAW 失败则本次采集失败；保存失败保留 INCOMPLETE，不伪装成完整样本。
Viewer 可用 MRAW 加载虚拟设备，但本测试平台尚不支持 MRAW 重放或内部后处理调参。

两个 XYZ 数组都是 SDK 相机坐标系中的坐标。图像索引用 `[v, u]`，
扁平索引按行优先 `v * width + u`。不要删除无效像素后再保存 organized 数组。
深度无效值和 XYZ 无效值不强制改写；计算时始终应用 valid 掩码。

## SAM / VLM / 平面算法如何读

离线 pipeline 直接用 `data_io.samples.load_sample(path)` 读取并校验完整的 v1 样本，
`data_io.samples.list_samples("captures")` 按编号列出有效样本，也可传入一个完整单帧目录进行相同的清单筛选。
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
保存 SDK 法线作为采集附加数据；pipeline 自行计算的法线、SAM mask 等仍随实验结果保存。
保存 MRAW，但没有相机内部后处理的离线重放入口。

## 纯 2D 输入（独立于相机采集 v1）

`images_2d/` 存放导入的原文件，不需要相机的深度、标定、点云或 metadata.json。
`data_io.images.load_image(path)` 返回 `ImageSample`，包含 path、aligned_bgr、metadata，
`has_depth=False`，sample_id 为 `image2d_<完整文件名含扩展名>`。
`Sample.has_depth=True` 仍表示原有相机 RGB-D 样本，不改变其文件契约。

照片导入按字节复制，文件名冲突加序号；读取时先应用 EXIF 方向，再转换为 uint8 BGR `[H,W,3]`。
复用 aligned_bgr 字段表示算法使用的统一图像网格，不为照片创建伪造 XYZ/深度数组。
mask、提示、输出叠加图均基于 EXIF 校正后的原图分辨率，不能直接套用未校正的文件像素坐标。
内存 metadata 记录 source_type、source_file、原文件 sha256、exif_orientation_applied、image_shape。
保留导入原文件以复现实验；`images_2d/` 不提交 Git。

## 分割实验输出 v1 / v2

`save_result(...)` 写入 `results/<sample_id>/<YYYYMMDD_HHMMSS>_<route>/`，同秒重名加序号。
输入 mask 必须是 bool `[H,W]`，与相机 sample.valid_aligned 或纯 2D sample.aligned_bgr 的像素尺寸一致；route 只允许字母、数字、下划线和连字符。

| 文件 | 内容 |
|---|---|
| `mask.png` | 原图大小单通道 uint8，0 背景、255 前景 |
| `overlay.png` | 可选，传入 aligned_bgr 时生成，仅用于预览 |
| `metadata.json` | 结果 schema_version=1，样本、路线、参数、模型、指标 |

相机样本继续写入 v1；纯 2D 结果使用 **v2**：`coordinate_unit="pixel"`，coordinate_system
明确为 EXIF-oriented image pixel grid，新增 source（type=image2d、file、sha256、exif_orientation_applied）。
`valid_3d_points` 和 `valid_depth_coverage` 为 JSON null，表示不适用，不是 0 个有效点。
mask_pixels、模型参数、提示、mask.png/overlay.png 的语义保持相同。

metadata 字段：`schema_version`、`created_at`（本机带时区时间）、`sample_id`、`route`、
`mask_shape`、`coordinate_system`、`coordinate_unit`、`parameters`、`prompt`、`models`、`metrics`、`files`。
`coordinate_unit="mm"` 描述引用的三维数据，mask/提示坐标仍是像素。
`files` 列出 mask 与可选 overlay；结果不复制源图片/XYZ，复现仍需原采集目录。

通用 metrics 为 `mask_pixels`、`valid_3d_points`、`valid_depth_coverage`。
有效覆盖率为 `count(mask & valid_aligned) / count(mask)`，空 mask 记 0；
它衡量深度可用比例，不代表分割准确率。
平面路线额外写入 `plane_rms_mm`、`valid_point_fraction`、`plane_normal`、`plane_center_mm`。
SAM 路线在 parameters 中记录提示、候选编号和 `sam_score`。

人工多边形提示仍属于 `manual_sam2`，prompt.type 为 `manual_polygon_box_and_points`。
parameters 新增可选 polygon：vertices_uv（依序整数顶点，不重复首点）、auto_negative_enabled、
negative_count_limit、margin_px（原图像素）、generated_negative_points_uv（实际自动负点）、
sampling（当前为 grid65_farthest_v1）。negative_points_uv 是合并去重后的手动和自动负点，
positive_points_uv 只含手动正点，box_xyxy 是水平外接框；均记录本次推理快照。
mask 不按多边形裁剪，仍是原图大小。字段为兼容的可选扩展，相机结果 v1 / 纯 2D 结果 v2 不变。

`load_result(path)` 支持 v1/v2，校验结果版本及 mask 尺寸；`compare_results(a,b)` 要求相同 sample_id 和尺寸，
返回像素 IoU、交集/并集像素数及有效三维点数差。两个空 mask 的 IoU 约定为 1。
这些是实验间一致性指标，没有标注真值时不能当作精度评估。
纯 2D 比较额外核对 source（含文件 sha256），防止同名文件被外部替换后误比较；三维点数差为 null。
分割结果写入目前没有采集目录的 `INCOMPLETE` 标记，保存报错后应检查目录，不视为成功结果。

## VLM 实验输出（独立于采集数据）

`results/<sample_id>/<YYYYMMDD_HHMMSS>_vlm/` 保存独立 VLM 实验，同秒重名添加序号。
`reply.txt` 是原始文本回复；`vlm.json` 为 VLM 结果 schema_version 1，包含 sample_id、
created_at 和 experiment。experiment 包含 request（实际 prompt、模板、目标描述、
mode、endpoint、model、图像尺寸、temperature、max_tokens、timeout）、response
（原始 text、finish_reason、usage）、edited_response、default_coordinates、
targets_pixel 及 selected_target。密钥和请求 Authorization 不保存。

targets_pixel 的每个对象包含 label、kind（box、point 或 quad）、coordinates。
box 为 `(x0,y0,x1,y1)`，point 为 `(u,v)`，均是 aligned_bgr 网格的整数像素，
不是原始 2d.png 坐标。0–1000 坐标按 `u=x/1000*(W-1)`、`v=y/1000*(H-1)`
换算后四舍五入；原始模型坐标可在 response.text 中追溯。

quad 的模型输出格式为 `quad: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]`，解析后的 coordinates
为四个依序整数像素点；保留顶点顺序，第 4 点连回第 1 点。与 box/point 互斥，支持相同的三种坐标系。
像素四点越界不裁剪；舍入后重复/自交/退化会报错。四点模式要求所有目标包含 quad，可返回空 objects。
四点结果在 experiment 中新增可选 quad_sam_prompt：box_xyxy、auto_negative_enabled、negative_count_limit、
margin_px、generated_negative_points_uv、sampling（grid65_farthest_v1）。selected_target 是修正后的四点，
response.text 仍保留 VLM 原文；SAM parameters 记录实际使用的外接框和负点，角点不作为 positive_points_uv。
这是新模式的可选字段扩展，已有 box/point 输出和相机 v1 / 纯 2D v2 结果格式保持兼容。

VLM + SAM2 的 metadata.json 在 prompt 中记录同一 experiment 快照；parameters
记录实际使用的 box_xyxy、positive_points_uv、negative_points_uv 和候选编号。
mask 仍与 aligned_bgr / xyz_aligned_mm 对齐。纯 VLM 输出不含 mask，
不适用于 mask IoU 比较。采集 schema_version 保持 1。

纯 2D 输入的 `vlm.json` 使用结果 schema_version=2，并记录上述 source 和 EXIF 校正后的像素坐标系；
experiment 结构不变。纯 2D 的 VLM + SAM2 mask 仅对应照片像素，无 XYZ 对应关系。


## 精度测试独立采集格式

`captures/精度测试_时间/名称_编号/` 是独立的 `accuracy_capture` 格式 v1，
并非现有相机完整样本 v1；由 `data_io/measurement.py` 保存/读取，Lab 原读取器不适用。
包含 `2d.png`（原始 BGR/灰度）、`depth_mm.tiff`（float32 毫米深度）、
`aligned_bgr.png`、`geometry.npz`（`xyz_aligned_mm`，H×W×3，保留无效值和原始像素索引）、
`cloud.ply`（二进制小端，全部有效对齐 XYZ 与 RGB，单位 mm）及 `metadata.json`。
原始 2D 和深度不一定与对齐 XYZ 同像素网格。离线选点使用 NPZ，不依赖 PLY 点序。
metadata 标识 format=accuracy_capture、schema_version=1、unit=mm、相机坐标系、
名称、编号、主机拍摄开始时间 captured_at 与保存时间 saved_at；旧模拟帧的拍摄时间可为 null。
不保存标定、参数快照、法线或 MRAW，不声称为未经过相机内部处理的传感器原始数据。
先建立 INCOMPLETE 标记，全部写完才移除；失败目录保留且不可加载，不覆盖旧文件。
编号按同名目录最大编号递增，失败目录也占号。此版本不保存点选坐标或测量结果。

## 手眼配对采集格式 v1

`captures/hand_eye/<时间_UUID>/` 为独立格式，与相机样本、accuracy_capture 均不同。
批次的 `session.json` 标识 `format=hand_eye_session`、`schema_version=1`，记录创建 UTC 时间和
固定 `config`（相机 IP/自动发现、机器人 IP、SDK 目录、板型号、安装方式及前后位姿变化阈值）。

每次成功拍摄产生新 UUID，保存目录为 `frame_<UUID>/`，包含：

- `recognition.png`：SDK 返回的识别结果图，完整分辨率，内存为 uint8 BGR；不是未标注原图。
- `metadata.json`：`format=hand_eye_capture`、`schema_version=1`、帧 UUID、保存序号 `index`，
  拍摄开始/完成/保存 UTC 时间、主机记录的调用时长、同次拍摄配置快照。
- `board`：`feature=first_detected_corner`，`xyz` 为 SDK 原始三分量；
  `coordinate_frame=sdk_raw_unverified`、`unit=null`。不能据此称为板中心、完整位姿或已确认的毫米相机坐标。
- `robot` / `robot_after`：识别前/后的 TCP 快照，包含读取 UTC 时间、控制器 IP、工具名、用户坐标系名、
  `coordinate_frame=robot_base`、位置单位 mm、角度单位 degree、EFORT 原生 A/B/C 和 XYZ。
  GUI 显示 `robot`（识别前快照）；保存时不重新采样，不平均前后位姿。
- `pair_delta`：前后平移距离 mm 及最大原生 ABC 周期差 degree；`synchronization` 明确四步顺序读取。

保存先写 `.pending_<帧UUID>_<尝试UUID>/INCOMPLETE`，图像/JSON 写完后移除标记、改名为最终目录。
失败的临时目录留作诊断、不计数；同帧可重试。最终帧目录已存在则拒绝重复保存和覆盖。
只统计完整 `frame_*` 目录，序号在写入时按成功保存数递增；UUID 目录名字不表示拍摄顺序。
没有原始 RGB-D、相机内参、板完整姿态、手眼外参或 EFORT ABC 旋转矩阵；后续求解前需核对板坐标定义
与机器人旋转约定，不能把该数据集当成已完成的完整位姿标定结果。

## 手眼固定点标定结果 v1

原采集格式不变。新结果为独立 `hand_eye_fixed_point_calibration`、`schema_version=1`，
位于 `results/hand_eye_calibration/<时间_UUID>/`：

- `result.json`：源批次绝对路径、session/metadata 的 SHA256、采集配置、按 index 排序的帧 UUID；
  split 保存计算比例、随机种子、拆分算法、计算/验证帧 UUID。fit 内的索引是该排序数组的零基索引。
- fit 包含 `T_tcp_from_camera`、逆变换 `T_camera_from_tcp`（4×4 行数组，右上列平移 mm），
  `fixed_point_base_mm`（只用计算集拟合）、每帧预测基坐标、基坐标 XYZ 残差及欧氏距离。
  `training_metrics` / `validation_metrics` 含 count、RMSE、均值、中位数、P95、最大误差、轴偏差和轴 RMSE，单位 mm。
- `camera_unit_assumption` 记录原始板单位选择；为 m 时先乘 1000 再计算。
  `robot_euler_order` 记录 SciPy 欧拉序列，大写为内旋，小写为外旋，输入为原生 A/B/C 度。
  `scaled_jacobian_condition` 和奇异值用于几何可观测性诊断，不是测量精度或参数置信区间。
- assumptions 明确模型前提以及尚未独立核对的单位/坐标系、控制器 ABC 映射；不修改原采集文件。
- `frame_errors.csv`：采集帧号、UUID、train/validation、dx/dy/dz/distance（mm）。
- GUI 保存 `errors.png`：同一次计算的误差图；独立保存函数可省略图像。

先写 INCOMPLETE，全部成功后移除；失败结果目录保留供诊断，不覆盖已有结果。
读取批次要求至少 9 帧，配置、工具及板坐标定义一致；忽略 `.pending_*`，但损坏的最终 frame 目录报错，
不静默筛掉失败数据。验证集不参与参数拟合，亦不按自己的中心重新居中计算残差。

## 完整采集的机器人快照扩展（相机 v1 兼容）

启用机器人采集时 metadata.capture_extras 新增 `robot_context`，文件清单含 `robot_context.json`。
文件为 `format=camera_robot_context`、`schema_version=1`、`position_unit=mm`：

- `robot_before` / `robot_after` 为 SDK 曝光前后读取的 TCP 完整快照；读取时间为 UTC 主机时钟，
  XYZ 为机器人基坐标 mm，ABC 为原生度数。用于组合矩阵的是 before，不平均，也不在保存时重读。
- `pair_limits` 与 `pair_delta` 保存前后位置及原生 ABC 周期变化阈值与实测差。
- `calibration` 内含标定结果路径、原文件 SHA256、工具名和完整 `report` 快照；后续读取无需外部标定文件。
  新计算报告直接记录 tool_name。旧报告缺少工具名时，首次加载核对原采集 metadata 的 SHA256 并解析唯一工具名，
  来源缺失或已改变则报错，不猜测 tool0。
- `T_tcp_from_camera`、`T_base_from_tcp`、`T_base_from_camera` 均为 4×4 齐次矩阵，平移 mm；
  组合关系为 `T_base_from_camera = T_base_from_tcp @ T_tcp_from_camera`。
  原始相机点已经是 mm，使用变换时不再根据标定的原始点单位重复缩放。
- `assumptions` 保留标定的未验证假设，`camera_frame_assumption` 标明 SDK XYZ 与板首点参考系需核对。
  保存和读取都校验刚体矩阵及组合关系。原始 geometry.npz 的 XYZ、法线坐标系不改变。

`Sample.robot_context` 为可选字典，旧样本为 None。新 GUI 还保存 normals_rgb.png 预览（RGB 对应 nx/ny/nz），
与 geometry.npz 原始法线独立。低层 save_capture 保持允许重复另存的既有行为，GUI/设备会话禁止同帧再次保存。
