"""Display-only Chinese summaries of SDK descriptions; keys/options remain SDK names.

Add translations here when another camera advertises new parameters. Availability,
ranges and enum options always come from the live SDK, not this dictionary.
"""

ZH_PARAMETERS = {
    "AntiFlickerMode": ("抗频闪模式", "调整结构光投影频率，减轻环境灯光周期性闪烁造成的深度波动。编码模式为 Translucent 或 Reflective 时不可用。"),
    "CoordinateTransformation": ("坐标变换", "相机坐标系到自定义坐标系的变换矩阵，用于变换点云的 XYZ 坐标。"),
    "DepthRange": ("深度范围", "相机坐标系下的有效深度范围；范围外的点会从深度图和点云中去除。"),
    "DistortionCorrection": ("失真校正强度", "调节失真校正强度，过大可能产生负面效果；修改后重新采集检查深度图和点云。编码模式为 Translucent 或 Reflective 时不可用。"),
    "EdgeArtifactRemoval": ("边缘伪点去除", "控制边缘伪点去除。当前 SDK 未提供详细说明。"),
    "EnableDistortionCorrection": ("启用失真校正", "true 开启失真校正，会降低采集速度。编码模式为 Translucent 或 Reflective 时不可用。"),
    "FringeContrastThreshold": ("条纹对比度阈值", "离群点去除和噪点去除后仍有较多噪点时，可增大此阈值；但可能丢失深色物体上的有效点。"),
    "FringeMinThreshold": ("条纹最小信号阈值", "低于此信号强度的像素被忽略。增大可过滤噪点，但也可能丢失深色物体上的有效点。可用性受编码模式影响，以实时状态为准。"),
    "GroupDlpPowerLevel": ("当前曝光组投影亮度", "设置 GroupExposureSelector 所选曝光组的 DLP 投影亮度。"),
    "GroupExposureSelector": ("曝光组选择", "选择要调节的曝光组，用于设置 GroupScan3DExposureTime、GroupScan3DGain 和 GroupDlpPowerLevel。"),
    "GroupScan3DExposureTime": ("当前曝光组 3D 曝光时间", "设置 GroupExposureSelector 所选曝光组的 3D 曝光时间。"),
    "GroupScan3DGain": ("当前曝光组 3D 增益", "设置 GroupExposureSelector 所选曝光组的 3D 相机增益。"),
    "PointCloudEdgePreservation": ("点云边缘保留", "Sharp：保留锐利边缘，但减弱表面平滑效果；Normal：平衡边缘保留与平滑；Smooth：不保留边缘，表面更平滑但边缘可能失真。PRO S/M 在 Translucent 编码模式下不可用。"),
    "PointCloudGapFilling": ("空缺填充", "填补点云缺失区域，使表面更完整。仅适用于 Translucent 编码模式；强度越高，填补越多，但可能造成边缘失真。"),
    "PointCloudNoiseRemoval": ("噪点去除", "去除物体表面附近的散落噪点。强度越高，越可能丢失尖锐细节；需要保留细节时可降低强度，但会保留更多噪点。"),
    "PointCloudOutlierRemoval": ("离群点去除", "去除远离物体表面的成簇离群点。若物体本身存在深度相差较大的独立点簇，较强过滤也可能将其去除。"),
    "PointCloudSurfaceSmoothing": ("表面平滑", "减小点云表面的深度波动，使其更接近实际表面；强度越高，可能丢失的细节越多。"),
    "ProjectorFringeCodingMode": ("投影编码模式", "选择结构光编码模式：Fast（快速）、Accurate（精确）、Translucent（透明物体）、Reflective（反光物体）。此模式会影响抗频闪、失真校正、空缺填充等参数的可用性，具体以当前相机实时状态为准。"),
    "ProjectorPowerLevel": ("投影亮度", "调节投影器的亮度等级。"),
    "ProjectorProcessingMode": ("投影数据处理模式", "用于 Reflective 编码模式。Faster：速度更快，但深度可能有缺失，适合反光较简单的场景；More Complete：深度更完整，但速度较慢，适合料箱内壁相互反光等复杂场景。选项拼写以相机返回的列表为准。"),
    "Scan2DExpectedGrayValue": ("2D 自动曝光目标灰度", "控制自动曝光图像的亮度：图像偏暗时增大，偏亮时减小。仅在 2D 曝光模式为 Auto 时可用。"),
    "Scan2DExposureMode": ("2D 曝光模式", "Timed：手动单次曝光，适合光照稳定场景；Auto：自动曝光，适合光照变化场景；HDR：多次曝光合成，适合颜色和纹理差异较大的物体；Flash：投影补光，适合较暗场景。"),
    "Scan2DExposureTime": ("2D 曝光时间", "图像偏暗时延长曝光，偏亮时缩短曝光。仅在 2D 曝光模式为 Timed 时可用。"),
    "Scan2DFlashAcquisitionMode": ("2D 补光采集模式", "Fast：2D 图像随 3D 一同采集，适合 capture2DAnd3D()；若分开调用，必须先 capture3D() 再 capture2D()，场景变化可能导致图像不匹配。Responsive：独立采集 2D，适合分别拍摄，但一起采集时较慢。Fast 的亮度还受 3D 曝光与投影亮度影响；Responsive 的亮度也受投影亮度影响。"),
    "Scan2DFlashExposureTime": ("2D 补光曝光时间", "补光采集模式为 Responsive 时设置 2D 曝光时间；偏暗时延长，偏亮时缩短。DEEP/LSR 机型要求至少 8 ms 且为 4 的倍数，输入值会自动调整。"),
    "Scan2DGain": ("2D 相机增益", "放大 2D 图像信号，拍摄极暗物体时可提高增益。"),
    "Scan2DHDRExposureSequence": ("2D HDR 曝光序列", "设置多次曝光时间，合成保留更多亮部和暗部细节的 2D 图像。仅在曝光模式为 HDR 时可用。"),
    "Scan2DROI": ("2D 自动曝光感兴趣区域", "自动曝光依据此区域的光照和颜色调整，建议框选目标以排除无关物体影响。仅在曝光模式为 Auto 时可用。"),
    "Scan2DSharpenFactor": ("2D 锐化强度", "增强图像边缘；数值越大越锐利，也可能引入更多噪声。"),
    "Scan2DToneMappingEnable": ("2D 色调映射", "使图像观感更自然；图像与实物差异较大时可尝试开启。仅在曝光模式为 HDR 时可用。"),
    "Scan3DExposureCount": ("3D 曝光次数", "用于计算深度的曝光次数。大于 1 时需设置多次曝光时间，各次图像共同参与深度计算。"),
    "Scan3DExposureSequence": ("3D 曝光序列", "设置计算深度所用的曝光时间或倍率：深色物体适当延长，浅色物体适当缩短。多次曝光可改善深度完整性，但增加处理时间；Reflective 编码模式不支持多次曝光。"),
    "Scan3DGain": ("3D 相机增益", "放大 3D 采集信号，拍摄极暗物体时可提高增益。"),
    "Scan3DROI": ("3D 感兴趣区域", "限制深度图和点云的区域，区域外的点被去除。所有字段为 0 表示未设置。"),
}


def parameter_label(spec, chinese):
    if not chinese:
        return spec["name"], spec["description"]
    name, description = ZH_PARAMETERS.get(spec["name"],
        (spec["name"], "暂无中文说明，以下为 SDK 原文：\n" + spec["description"]))
    if spec["options"]:
        description += "\n\n当前 SDK 选项（保留英文）：" + "、".join(spec["options"])
    description += "\n\n可读/可写状态与数值范围以当前相机实时返回为准。"
    # Preserve adapter warnings appended to SDK descriptions.
    warning = "当前 Python SDK 未提供此类型的写入接口，仅显示。"
    if warning in spec["description"] and warning not in description:
        description += "\n" + warning
    return name, description
