# Mech-Eye PRO M 相机工具

返回 [README](../README.md) · [安装配置与排错](SETUP.md) · [已知限制](STATUS.md)

基于 Mech-Eye 面阵相机 Python API，已在本机 MechEyeAPI 2.6.0 验证采集保存。支持连接、读写参数、装载相机参数组、拍照预览、点云查看和 Enter 保存。

## 安装

相机操作需要适配的 [Mech-Eye SDK](https://downloads.mech-mind.com/) 和 Python API。
本项目使用 Python 3.10+ 语法，当前按 64 位 Python 3.11 环境验证；新环境配置：

```powershell
conda create -n mecheye python=3.11
conda activate mecheye
python -m pip install -r requirements.txt
```

## 使用

### 相机参数管理

相机参数组与参数管理 GUI：

```powershell
python parameter_app.py
```

点击“搜索相机”并选择设备，或输入相机 IP 后连接。选择参数组后点“装载所选组”；可新建组、删除选中的自定义组。`default` 和 `calib` 在界面和写入逻辑中均受保护，不可删除或修改；需要调参时先新建自定义组。此工具按相机实际返回的参数清单显示全部参数，支持搜索、查看 API 说明、当前值、单位、范围与可写状态。枚举/布尔使用下拉框，数字直接填写，数组、Range、ROI 使用右侧显示的 JSON 格式；无读取权限或当前 Python SDK 缺少 setter 的类型会明确列为不可读/只读。

“中文显示”切换参数名和解释，`Weak`、`Normal` 等选项保持英文，保留 API 标识供对照。
支持中英文搜索，切换语言不丢弃尚未写入的编辑值。未知参数回退到 SDK 原文。
新建组后装载并回读实际值，目前没有“从指定组克隆”选择器；不要假定新组复制了当前全部值。
参数可写性取决于相机当前模式，改变投影编码/曝光模式后刷新检查，不能仅按组名判断。

“写入并保存至当前组”会写入、回读实际值，并保存整组当前实时参数至相机，然后刷新参数依赖和可写状态。连接与读写在后台串行执行，退出时断开相机；启动不会自动写参数或拍照。不要让其他相机程序同时占用设备。新功能离线检查可运行 `python tests/gui/smoke_parameter_gui.py`（模拟相机，需设置 `QT_QPA_PLATFORM=offscreen`）；实机读写另行验证。

GUI 实现在 `ui/parameters.py`，启动入口为 `parameter_app.py`，SDK 读写和校验在 `camera/parameters.py`。依据：[官方参数组操作](https://docs.mech-mind.net/zh/eye-3d-camera/2.6.1/viewer/parameter-actions.html)、[UserSetManager API](https://docs.mech-mind.net/api-reference/eye-api-camera-cpp/2.6.0/classmmind_1_1eye_1_1_user_set_manager.html)。

### 离线平台与人工 SAM2

离线测试平台入口：

```powershell
python lab_app.py
python lab_app.py --captures "D:\other\captures" --max-points 150000
```

左侧选取完整样本；中间切换对齐纹理、Jet 深度与可旋转点云。预览图随窗口缩放且保持比例，3D 显示可抽样，原始样本和点索引不变。平台只读取 `captures/`，不连接相机；数据校验入口为 `data_io/samples.py`，图像/点云预处理在 `ui/views.py`。

右侧数值框、下拉框和滑块禁用滚轮调参（获得焦点时也一样），滚轮转为滚动外层面板；仍可键盘输入、点击箭头、展开选项或拖动滑块。“恢复默认调参值”恢复 VLM 的 0.1 / 4096 / 120 秒、平面生长默认值和 45% mask 透明度，下一次运行使用新参数。Prompt、模型路径和密钥保留；误调的 VLM 框/点可用“恢复 VLM 原始坐标”重新解析原始回复。

人工 SAM2 路线已可试用：在右侧输入本地 SAM2 仓库文件夹（含 `checkpoints/`、`sam2/configs/`），点“扫描模型”，从已配对的 checkpoint/config 列表选择模型；也可启动时传 `--sam2-dir "D:\path\to\sam2"`。在“对齐纹理 2D”页选择正点、负点或画框工具操作，点击“运行 SAM2”，切换候选 mask 并调整叠加透明度；二维叠加、三维高亮及有效深度覆盖率随之更新。撤销/清空会清除当前结果。SAM2 输入是 `aligned_bgr` 转成的 RGB，提示坐标为其 `(u,v)` 像素；不会假定 `2d.png` 与点云对齐。

框是定位提示，不是裁剪边界，mask 可以超出框。目前没有严格框内限制开关。
框选后可补正点/负点再运行，或切换候选 mask；SAM 评分是预测质量分数，不是实测准确率。

### VLM 单独测试与接续 SAM2

VLM / VLM + SAM2 路线使用与 [RoboVision 配置](https://github.com/ht3m/RoboVision/blob/main/config.py) 相同的 Paratera API：默认 URL 为 `https://llmapi.paratera.com/v1`，模型为 `Qwen3-VL-30B-A3B-Instruct`。在项目根目录 `.env` 中填写 `PARATERA_API_KEY=你的密钥`，然后启动或重启平台；首次配置也可复制 `.env.example` 为 `.env`。系统环境变量优先于文件，`VL_API_URL` / `VL_MODEL_NAME` 可覆盖默认值。URL、模型名、临时密钥、temperature、最大输出 tokens 和超时均可在 GUI 修改；`.env` 已被 git 忽略，程序不回写密钥，也不将密钥写入实验结果。仅测试 VLM 时无需安装或加载 SAM2。

1. 选择已保存样本，再选择“VLM + SAM2”路线。发送的是 `aligned_bgr` 对齐彩色图，每次是独立请求，不累积聊天历史。
2. 选择“自由问答 / 场景理解”，填写问题后点击“发送图像与 Prompt”。默认直接发送你的问题，回复显示在中间“VLM 回复”页，可复制、单独保存。
3. 或选择“目标识别 + 框 / 点”，填写目标描述。预置模板要求返回目标名和坐标；模板可直接修改，保留 `{target}` 占位符，模式切换会暂存各自的模板。默认要求 `{"coordinate_system":"normalized_1000","objects":[{"label":"名称","bbox":[x0,y0,x1,y1]}]}`，点模式用 `"point":[x,y]` 替代 `bbox`。找不到目标应返回 `objects: []`。
4. 程序将坐标换算为对齐图像的像素并显示所选目标的框/点；多个目标通过右侧下拉框逐个选择。可修改像素坐标、在图上重画框/重新点选，也可在“VLM 回复”页修正 JSON 并重新解析。原始回复始终单独保留。解析失败或空目标不会沿用旧提示。
5. 选择本地 SAM2 文件夹和模型，点击“运行 SAM2”：框作为 box 提示，点作为正样本点。每次分割所选的一个目标，结果可在 2D 和点云中查看，并复用候选 mask 选择、透明度与结果保存。

解析支持 `pixel`、`normalized`（0–1）、`normalized_1000`（0–1000）三种明确的坐标系；未声明时采用回复页选择的坐标系，默认 0–1000，不根据数值大小猜测。也接受 Qwen 风格的 `[{"label":"名称","bbox_2d":[...]}]` / `point_2d`。换算约定为 `u = x / 1000 * (W-1)`、`v = y / 1000 * (H-1)` 后四舍五入，点须位于图内；框按图像边界裁剪并拒绝零面积。SAM 的提示、mask、点云索引始终共用 `aligned_bgr` 像素网格。

“保存 VLM 回复与提示”无需先跑 SAM，会写入 `results/<sample_id>/<秒级时间>_vlm/` 的 `reply.txt` 和 `vlm.json`，记录实际发送的 Prompt、模板、URL/模型、推理参数、原始回复、修正文本和像素提示；同秒保存自动加序号。SAM 结果也记录此次 VLM 信息和所选目标。纯 VLM 输出没有 mask，不参与 `compare_results.py` 的 mask IoU 比较。

请求和解析函数在 `pipelines/vlm.py`（`request_vlm`、`parse_targets`、`PROMPT_TEMPLATES`），VLM 界面和交互在 `ui/vlm_panel.py`，`ui/lab.py` 负责接入样本、SAM2 和可视化。修改 prompt、接入服务或增加输出格式优先改这两个独立模块，不需要写插件。新增功能可用 `QT_QPA_PLATFORM=offscreen` 环境下的 `python tests/gui/smoke_vlm_gui.py` 验证：使用合成样本与模拟服务，不发起网络请求。

### 种子平面生长

种子点平面生长：选该路线，在对齐纹理的平面内部点击，调整参数后运行。`pipelines.plane.grow_plane(xyz_mm, valid, seed_uv, **params)` 可独立调用。种子邻域用迭代剔除离群点的 PCA 拟合固定平面；局部法线由横纵差分叉乘估计，比较法线夹角（忽略法线正负）。通过法线角度、到种子平面距离筛选后，只保留种子在四邻接像素图上的连通区域，每条边再检查三维距离，避免跨深度台阶及断开的平行面。固定参考平面避免渐进生长沿曲面漂移；它是可修改的基线算法，边缘和孔洞附近法线不稳定可能使结果收缩。默认种子半径 8 px、法线半径 2 px、夹角 25°、平面距离 2 mm、相邻点距离 5 mm；根据采样间距和噪声调节。显示原分辨率 mask、点云高亮、点数、占有效点比例及平面残差 RMS。参考 [PCL 法线区域生长](https://pcl.readthedocs.io/projects/tutorials/en/pcl-1.12.0/region_growing_segmentation.html) 的法线相容原则，当前并未完整复刻 PCL 的曲率排序；后续可加入 [Open3D RANSAC 平面分割](https://www.open3d.org/docs/release/tutorial/geometry/pointcloud.html#Plane-segmentation) 作为对照。

Mech-Eye 原生 `PointCloudSurfaceSmoothing` 是采集参数，无法对已保存数据离线重新运行 SDK 内部处理。当前样本信息显示保存时的平滑档位（未记录则显示“未记录”）；比较 Off/Weak/Normal/Strong 时，应在相同场景以不同档位重新采集，再分别运行同一组离线参数。这里不会用其他平滑滤波冒充相机原生算法。

### 保存与比较

每条路线产生有效 mask 后可点“保存本次结果”。结果写入 `results/<sample_id>/<时间>_<route>/`：保存原尺寸 `mask.png`、可读叠加 `overlay.png` 和 `metadata.json`（提示/参数、模型位置或名称、像素/有效 3D 点数、覆盖率，以及平面 RMS 等路线指标）。不会复制采集图片或 XYZ；API key 不写入结果，VLM endpoint 会剥离 userinfo、query 和 fragment。可用 `python compare_results.py <结果目录A> <结果目录B>` 对比同一样本的 mask IoU 和有效 3D 点数差。目录名精确到秒，同秒重复保存会自动加序号。纯读写/比较逻辑在 `data_io/results.py`，新 pipeline 保存时调用 `save_result(...)` 并传入对应指标即可。

保存的 overlay 是固定默认透明度的预览，不是完整 GUI 截图；定量比较使用 mask。
分割点云通过 mask 和原采集 XYZ 重建，当前结果保存不额外导出 mask 点云 PLY。

基础 GUI 依赖见 `requirements.txt`。SAM2 与 PyTorch 是可选推理依赖，按 [SAM2 官方安装说明](https://github.com/facebookresearch/sam2#installation) 安装到同一 Python 环境，并自行准备本地权重；本项目不下载模型，也不把权重放进 `captures/`。Windows 环境请留意官方关于 WSL 的提示。模型加载或推理失败会显示在右侧和状态栏。

运行 `python -m unittest discover -s tests -v` 可执行纯离线检查。GUI 需安装 `requirements.txt` 中的 PySide6、PyVista、PyVistaQt；缺少依赖时入口会提示安装命令。

### 相机采集 CLI 与快捷键

```powershell
python camera_app.py --camera 0
python camera_app.py --list-groups --no-preview
python camera_app.py --group MyGroup
python camera_app.py --get-param Scan2DExposureTime --param-type float --no-preview
```

调参优先用 `parameter_app.py`，它按实时元数据判断可写性并保护内置组。
采集 CLI 的 `--set-param` 是保留的底层 SDK 调用，没有复用 GUI 的完整权限/范围校验；
不要用它修改内置组。参数 API 名、类型、枚举类和可写性均以当前 SDK 为准，
旧示例中的 `Scanning...` 名称不能直接套到本机 2.6 参数表。

启动时列出发现的相机。预览窗口会按屏幕大小缩放，也可手动调整窗口尺寸。窗口内按 **C/空格** 重新拍照，**J** 显示 Jet 深度，**T** 显示 SDK 对齐纹理，**P** 打开可旋转的点云窗口，**Enter** 保存当前一帧，**Q/Esc** 退出。点云窗口关闭后可继续操作主窗口。按键需在主预览窗口有焦点时输入；操作失败时会在终端打印错误，窗口保持打开。

每次 Enter 保存当前帧到 `captures/YYYYMMDD_HHMMSS/`（采集时间，精确到秒），同秒重复加 `_01`，不会覆盖。
保存原始 2D/深度、SDK 对齐纹理、两组逐像素 XYZ 和有效掩码、PLY、标定、当前参数快照及设备/时间信息。
具体文件和读取示例见 [DATA_FORMAT.md](DATA_FORMAT.md)。后续算法首选 `aligned_bgr.png` 与 `geometry.npz`，无需连接相机。

保存逻辑在 `camera/capture.py`；界面入口仍为 `camera_app.py`。新 pipeline 可独立写模块，开发约定见 [AGENTS.md](../AGENTS.md)。

参数名称及类型以实际相机在 Mech-Eye Viewer / SDK 中提供的值为准。枚举值输入 SDK `Value_` 后面的部分，例如 `Timed`。`--save-group` 才会把写入的值持久保存到当前参数组。已实机验证新版数据保存；不同型号的可用参数以相机返回为准。

API 对照：[官方 Python 示例](https://github.com/MechMindRobotics/mecheye_python_samples/tree/master/area_scan_3d_camera)、[Windows 安装说明](https://docs.mech-mind.net/en/eye-3d-camera/2.5.0/api/python-windows.html)。

## GUI 默认值

| 控件 | 默认值 | 含义 |
|---|---|---|
| VLM temperature / 最大输出 / 超时 | 0.1 / 4096 / 120 秒 | 模型请求参数 |
| SAM mask 透明度 | 45% | 仅显示，不改变 mask |
| 平面种子邻域 / 法线半径 | 8 / 2 像素 | 拟合与差分邻域 |
| 法线夹角 | 25° | 与固定种子法线比较，忽略正负方向 |
| 平面距离 | 2 mm | 到固定种子平面的距离阈值 |
| 相邻点距离 | 5 mm | 四邻域连边的三维距离阈值 |
| 3D 最大显示点数 | 200000 | 用 `--max-points` 覆盖，不改变原数据 |

“恢复默认调参值”恢复 VLM、平面、透明度控件；3D 显示上限由启动参数设置。
目标坐标没有固定默认值；“恢复 VLM 原始坐标”会重新解析原始回复的全部目标，并选择第一项。
