# 当前状态与交接记录

更新日期：2026-09-29。记录已实现内容和验证范围，不将待办视为承诺。

## 已实现

| 功能 | 当前行为 | 主要代码 |
|---|---|---|
| Mech-Eye 采集 | 连接、单次采集、2D/Jet/纹理预览、点云窗口、Enter 保存完整样本 | `camera/` |
| 参数 GUI | 参数组增删/装载、读写后回读保存、default/calib 保护、中英文切换 | `ui/parameters.py`、`camera/parameters.py` |
| 离线查看 | 选择已保存样本，对齐纹理、深度 Jet、点云三个视图 | `ui/lab.py` |
| 人工 SAM2 | 正负点/框、模型选择、候选 mask、2D 叠加/3D 高亮 | `pipelines/sam2.py` |
| 种子平面生长 | 固定种子平面、局部法线、四邻域与三维距离约束 | `pipelines/plane.py` |
| VLM | 自由问答、可编辑框/点模板、原始回复、修正解析、多目标逐个选择 | `pipelines/vlm.py`、`ui/vlm_panel.py` |
| VLM → SAM2 | 框或正点提示，检查/修正后手动继续分割 | `ui/lab.py` |
| 实验输出 | mask/overlay/元数据、独立 VLM 文本/JSON、同一样本 mask IoU 对比 | `data_io/results.py` |
| 防误调 | 右侧控件滚轮转为滚动面板、恢复默认值、恢复 VLM 原始坐标 | `ui/controls.py` |

## 已做验证

- 相机采集保存和参数枚举曾在 Mech-Eye PRO M、MechEyeAPI 2.6.0 上验证。
- 2026-09-29：38 项离线单元测试通过。
- 结构整理后：模拟 VLM/SAM GUI、模拟参数 GUI、真实样本浏览、真实样本平面生长四项 GUI 检查通过。
- 根目录 CLI 从其他工作目录启动的 `--help` 检查、已有结果读取/比较、small/tiny 模型扫描通过。
- Paratera `Qwen3-VL-30B-A3B-Instruct` 的文本、框、点三次真实请求及 SAM2 tiny 分割已跑通。
  当次 API 单次约 1.4–1.6 秒；该速度仅为一次实验记录。
- 该次 VLM 将“左下方纸板”定位到右侧纸板，SAM 根据错误定位分割了右侧物体；说明接口可用不等于目标识别可靠。
- 当前机器安装快照：Python 3.11.16、MechEyeAPI 2.6.0、torch 2.14.0+cu126、
  torchvision 0.29.0+cu126、PySide6 6.11.2、numpy 2.4.6、scipy 1.17.1、
  OpenCV 4.14.0.94、PyVista 0.49.0、PyVistaQt 0.13.1。
  这是本机读取到的版本记录，不是要求所有机器照装的锁版本。

## 当前限制 / 尚未实现

- 只处理已保存图片，不边拍边计算，不连接 UR5 或其他机械臂。
- SAM 框是提示，mask 可以超出框；尚未添加严格框内裁剪开关。
- VLM 每次请求无历史；支持多个目标返回，但 SAM 每次分割当前选择的一个目标。
- 本地 VLM 模型目录直载未实现；本地 SAM2 支持仓库路径和 tiny/small 等配对选择。
- MRAW 保存/回放，以及在离线平台重新执行相机内部平滑、空缺填充等算法未实现。
- 保存的 SDK 深度/点云可能已经过相机内处理，不能当成传感器原始测量。
- 默认参数按钮不清除 Prompt、模型路径或密钥；GUI 配置和编辑模板目前仅在进程内保留。
- 平面算法是实验基线，不是完整 PCL RegionGrowing 实现；不填补无效深度，固定种子平面会拒绝曲面。
- 目前没有从 GUI 重新打开已保存实验运行的功能；可读 JSON、overlay，或使用结果比较 CLI。
- GUI 可视点云会抽样，mask 计算和有效点统计使用原始分辨率。

## 后续接手

先读根目录 [AGENTS.md](../AGENTS.md)，再按任务查 [开发指南](DEVELOPMENT.md) 和
[数据契约](DATA_FORMAT.md)。修改功能后更新本页相关结论，说明测试是模拟、真实离线样本还是在线/实机。
真实图片与运行记录仅在本地 `captures/`、`results/`；参数组调查 JSON 仅在本地 `reports/`。
仓库不含这些输入，因此新机器要自行准备数据，或先运行合成输入的测试。
