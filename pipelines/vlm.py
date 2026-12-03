"""OpenAI-compatible VLM text/box/point/quad experiments on aligned BGR captures.

Parsed prompts use integer (u, v) coordinates in aligned_bgr.
Credentials are used only in the request header and never stored here.
"""

import base64
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np
from project_paths import ENV_FILE
from pipelines.polygon_prompt import polygon_prompt


DEFAULT_URL = "https://llmapi.paratera.com/v1"
DEFAULT_MODEL = "Qwen3-VL-30B-A3B-Instruct"
PROMPT_TEMPLATES = {
    "quad": '请识别图片中符合描述的坡口加工斜面：{target}。\n'
            '每个目标是一个独立的狭长平面，只定位坡口斜面本身，不要包含整块钢板的大平面、'
            '相邻侧面、其他板件、接缝或阴影。考虑透视与倾斜，用四个角点贴近并包围其完整可见范围。\n'
            '四点是同一个坡口面的四个轮廓角点，不是四个目标或四个内部点。'
            '从图像中最上方的角点开始（同高时先左侧），沿轮廓顺时针依次返回四点；'
            '相邻点连线以及第4点到第1点不能交叉，不重复首点。不要改成水平外接矩形的四角。\n'
            '只输出 JSON，不添加解释：'
            '{"coordinate_system":"normalized_1000","objects":'
            '[{"label":"坡口面名称","quad":[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]}]}。\n'
            '原点为图像左上角，横向 x、纵向 y 均归一化到 0–1000。'
            '每个目标必须恰好四个不同的点；无法确定可见轮廓或找不到目标时 objects 返回空数组，不要猜测。',
    "text": "{target}",
    "box": '请在图片中识别符合以下描述的所有目标：{target}。\n'
           '只输出 JSON，不添加解释：'
           '{"coordinate_system":"normalized_1000","objects":'
           '[{"label":"目标名称","bbox":[x0,y0,x1,y1]}]}。\n'
           '坐标原点为左上角，横向 x、纵向 y 均归一化到 0–1000。'
           'bbox 是包围目标的左上角和右下角。找不到时 objects 返回空数组，不要猜测。',
    "point": '请在图片中识别符合以下描述的所有目标：{target}。\n'
             '只输出 JSON，不添加解释：'
             '{"coordinate_system":"normalized_1000","objects":'
             '[{"label":"目标名称","point":[x,y]}]}。\n'
             '坐标原点为左上角，横向 x、纵向 y 均归一化到 0–1000。'
             '每个点必须位于对应目标内部，避开边缘、空洞、遮挡和背景，供 SAM 分割使用。'
             '找不到时 objects 返回空数组，不要猜测。',
}


def load_vlm_settings(env_path=None):
    """Same simple .env convention as RoboVision; existing process env wins."""
    path = Path(env_path) if env_path else ENV_FILE
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return {"url": os.environ.get("VL_API_URL", values.get("VL_API_URL", DEFAULT_URL)),
            "model": os.environ.get("VL_MODEL_NAME", values.get("VL_MODEL_NAME", DEFAULT_MODEL)),
            "api_key": os.environ.get("PARATERA_API_KEY", values.get("PARATERA_API_KEY", ""))}


def build_prompt(template, target):
    if not template.strip() or not target.strip():
        raise ValueError("请填写问题/目标描述和模板")
    if "{target}" not in template:
        raise ValueError("模板须保留 {target}，用于插入问题/目标描述")
    return template.replace("{target}", target.strip())


def parse_targets(content, width, height, *, default_coordinates="normalized_1000"):
    """Return named box/point/quad prompts in aligned_bgr pixel coordinates.

    Accept our objects envelope and Qwen label/bbox_2d/point_2d lists.
    Never infer 0–1000 vs pixel from magnitudes; use the explicit convention.
    """
    if width < 2 or height < 2:
        raise ValueError("图像尺寸过小")
    if isinstance(content, str):
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            content = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise ValueError("回复不是有效 JSON；可在解析区修正后重新解析") from exc
    system = default_coordinates
    if isinstance(content, dict):
        system = content.get("coordinate_system", system)
        items = content.get("objects", [content])
    else:
        items = content
    if not isinstance(items, list):
        raise ValueError("objects 必须为数组")
    targets = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"目标 {i + 1} 必须为对象")
        label = item.get("label", item.get("name", f"目标 {i + 1}"))
        if not isinstance(label, str):
            raise ValueError(f"目标 {i + 1} 名称必须为文本")
        box = item.get("bbox", item.get("bbox_2d", item.get("box")))
        point = item.get("point", item.get("point_2d"))
        quad = item.get("quad")
        if sum(value is not None for value in (box, point, quad)) != 1:
            raise ValueError(f"目标 {i + 1} 须且只能提供 bbox、point 或 quad")
        if quad is not None:
            if (not isinstance(quad, (list, tuple)) or len(quad) != 4
                    or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in quad)):
                raise ValueError(f"目标 {i + 1} quad 须为四个 [x,y] 角点")
            values = [v for p in quad for v in p]
        else:
            values = box if box is not None else point
        expected_count = 8 if quad is not None else 4 if box is not None else 2
        if not isinstance(values, (list, tuple)) or len(values) != expected_count:
            raise ValueError(f"目标 {i + 1} 坐标数量错误")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"目标 {i + 1} 坐标必须为有限数字")
        coord = str(item.get("coordinate_system", system)).lower()
        if coord in ("normalized_1000", "0-1000"):
            maximum = 1000
        elif coord in ("normalized", "0-1", "relative"):
            maximum = 1
        elif coord in ("pixel", "pixels"):
            maximum = None
        else:
            raise ValueError("coordinate_system 仅支持 pixel、normalized、normalized_1000")
        if maximum is not None:
            if any(v < 0 or v > maximum for v in values):
                raise ValueError(f"目标 {i + 1} 超出 {coord} 坐标范围")
            values = [v / maximum * ((width - 1) if j % 2 == 0 else (height - 1))
                      for j, v in enumerate(values)]
        if quad is not None:
            if any(not 0 <= value <= (width-1 if j % 2 == 0 else height-1) for j, value in enumerate(values)):
                raise ValueError(f"目标 {i + 1} 四点坐标在图像外")
            vertices = tuple((round(values[j]), round(values[j+1])) for j in range(0, 8, 2))
            polygon_prompt(vertices, (height, width), negative_count=0)
            targets.append({"label": label, "kind": "quad", "coordinates": vertices})
        elif box is not None:
            result = parse_bbox({"bbox": values, "coordinate_system": "pixel"}, width, height)
            targets.append({"label": label, "kind": "box", "coordinates": result})
        else:
            x, y = values
            if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
                raise ValueError(f"目标 {i + 1} 点坐标在图像外")
            targets.append({"label": label, "kind": "point", "coordinates": (round(x), round(y))})
    return targets


def chat_completions_url(value: str) -> str:
    """Accept a full endpoint, server origin, or /v1 base URL."""
    parsed = urlsplit(value.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("请输入 http(s) 服务地址或完整 /v1/chat/completions URL")
    if parsed.query or parsed.fragment:
        raise ValueError("服务 URL 不应含 query、fragment 或凭据")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1/chat/completions"
    elif path.endswith("/v1"):
        path += "/chat/completions"
    elif not path.endswith("/chat/completions"):
        raise ValueError("服务 URL 应为服务根地址、/v1 或完整 /chat/completions 端点")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def parse_bbox(content: str | dict, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse one pixel or normalized xyxy rectangle and clip to image bounds."""
    if width < 2 or height < 2:
        raise ValueError("图像尺寸过小")
    if isinstance(content, str):
        start = content.find("{")
        if start < 0:
            raise ValueError("VLM 未返回 JSON 矩形")
        try:
            content, _ = json.JSONDecoder().raw_decode(content[start:])
        except json.JSONDecodeError as exc:
            raise ValueError("VLM 返回的矩形 JSON 无效") from exc
    if not isinstance(content, dict):
        raise ValueError("VLM 必须返回 JSON 对象")
    values = content.get("bbox", content.get("box"))
    if isinstance(values, dict):
        values = [values.get(k) for k in ("x0", "y0", "x1", "y1")]
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("VLM JSON 需要 bbox: [x0, y0, x1, y1]")
    try:
        x0, y0, x1, y1 = (float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("VLM 矩形坐标不是数字") from exc
    if not all(map(math.isfinite, (x0, y0, x1, y1))):
        raise ValueError("VLM 矩形含非有限坐标")
    coordinate_system = str(content.get("coordinate_system", "")).lower()
    normalized = coordinate_system in ("normalized", "relative", "0-1")
    if coordinate_system and not normalized and coordinate_system not in ("pixel", "pixels"):
        raise ValueError("VLM coordinate_system 只支持 pixel 或 normalized")
    if normalized or (not coordinate_system and all(0 <= v <= 1 for v in (x0, y0, x1, y1))):
        x0, x1 = x0 * (width - 1), x1 * (width - 1)
        y0, y1 = y0 * (height - 1), y1 * (height - 1)
    if x0 >= x1 or y0 >= y1 or x1 < 0 or y1 < 0 or x0 >= width or y0 >= height:
        raise ValueError("VLM 矩形无面积或不与图像相交")
    box = (max(0, min(width - 1, round(x0))),
           max(0, min(height - 1, round(y0))),
           max(0, min(width - 1, round(x1))),
           max(0, min(height - 1, round(y1))))
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("VLM 矩形裁剪后面积为零")
    return box


def request_vlm(aligned_bgr: np.ndarray, prompt: str, url: str, model: str,
                api_key: str = "", *, timeout: float = 120, temperature: float = 0.1,
                max_tokens: int = 4096, system_prompt: str = "", transport=None) -> dict:
    """Send an aligned BGR image and return text, finish_reason and usage.

    transport(request, timeout) may be injected to test without network.
    """
    endpoint = chat_completions_url(url)
    if not prompt.strip() or not model.strip():
        raise ValueError("请填写目标描述和 VLM 模型名")
    if (aligned_bgr.dtype != np.uint8 or aligned_bgr.ndim != 3
            or aligned_bgr.shape[2] != 3):
        raise ValueError("VLM 输入须为 BGR uint8 图像")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("请求超时必须为正数")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2 or max_tokens < 1:
        raise ValueError("temperature 需在 0–2，max_tokens 需为正整数")
    ok, encoded = cv2.imencode(".jpg", aligned_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("无法编码对齐图像")
    image_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
    payload = {
        "model": model.strip(),
        "messages": [
            {"role": "system", "content": system_prompt or "请根据提供的图片和用户要求回答。"},
            {"role": "user", "content": [
                {"type": "text", "text": prompt.strip()},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                      headers=headers, method="POST")
    try:
        response = (transport or urlopen)(request, timeout=timeout)
        with response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"VLM 服务返回 HTTP {exc.code}（已隐藏响应正文）") from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"VLM 连接失败或超时（{type(exc).__name__}）") from None
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("VLM 服务返回的响应不是 JSON") from None
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("VLM 响应缺少 choices[0].message.content") from exc
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content
                            if isinstance(part, dict) and part.get("type") == "text")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("VLM 返回了空文本")
    return {"text": content, "finish_reason": result["choices"][0].get("finish_reason"),
            "usage": result.get("usage", {})}


def propose_box(aligned_bgr, prompt, url, model, api_key="", *, timeout=60, transport=None):
    """Legacy single-box entry point retained for scripts."""
    height, width = aligned_bgr.shape[:2]
    reply = request_vlm(aligned_bgr, prompt, url, model, api_key, timeout=timeout,
        max_tokens=160, temperature=0, transport=transport,
        system_prompt='Locate the requested object. Return only JSON: '
                      '{"bbox":[x0,y0,x1,y1],"coordinate_system":"pixel"}. '
                      f'Image width={width}, height={height}; origin top-left.')
    return parse_bbox(reply["text"], width, height)
