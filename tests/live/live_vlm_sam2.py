"""Opt-in live check: sends ONE saved image in three API calls, then runs SAM2.

Not included in unittest discovery. Needs project .env and local SAM2 weights.
Outputs are saved under results/; the source capture is never changed.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_io.results import save_result, save_vlm_result
from data_io.samples import load_sample
from project_paths import RESULTS
from pipelines.vlm import (PROMPT_TEMPLATES, build_prompt, chat_completions_url,
                          load_vlm_settings, parse_targets, request_vlm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--sam2-dir", required=True, type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    settings = load_vlm_settings()
    if not settings["api_key"].strip():
        raise SystemExit("未配置 PARATERA_API_KEY")
    sample = load_sample(args.sample)
    height, width = sample.aligned_bgr.shape[:2]
    print(f"Sample: {sample.sample_id}; image: {width}x{height}", flush=True)
    reports = []
    for mode in ("text", "box", "point"):
        target = "请用两三句中文描述这张图片中的主要物体与相对位置，不要猜测看不清的细节。" if mode == "text" else args.target
        prompt = build_prompt(PROMPT_TEMPLATES[mode], target)
        start = time.perf_counter()
        reply = request_vlm(sample.aligned_bgr, prompt, settings["url"], settings["model"],
                            settings["api_key"].strip(), max_tokens=1024)
        context = {"mode": mode, "target": target, "prompt": prompt,
                   "template": PROMPT_TEMPLATES[mode], "endpoint": chat_completions_url(settings["url"]),
                   "model": settings["model"], "image_size_wh": [width, height],
                   "temperature": 0.1, "max_tokens": 1024, "timeout": 120,
                   "default_coordinates": "normalized_1000"}
        report = {"request": context, "response": reply, "edited_response": "" if mode == "text" else reply["text"],
                  "default_coordinates": "normalized_1000", "targets_pixel": [], "selected_target": None}
        parse_error = None
        if mode != "text":
            try:
                report["targets_pixel"] = parse_targets(reply["text"], width, height)
                if report["targets_pixel"]:
                    report["selected_target"] = report["targets_pixel"][0]
            except ValueError as exc:
                parse_error = str(exc)
        folder = save_vlm_result(args.results, sample, report)
        print(f"VLM {mode}: {time.perf_counter() - start:.1f}s; finish={reply['finish_reason']}; saved={folder}", flush=True)
        print(reply["text"], flush=True)
        if parse_error:
            raise RuntimeError(parse_error)
        reports.append(report)

    from pipelines.sam2 import create_predictor, run_sam2, scan_sam2_models
    import torch
    models = scan_sam2_models(args.sam2_dir)
    model = next((model for model in models if "tiny" in model.name), None)
    if model is None:
        raise RuntimeError("未找到 tiny SAM2 checkpoint/config 配对")
    predictor = create_predictor(str(model.checkpoint), model.config)
    for report in reports[1:]:
        target = report["selected_target"]
        if target is None:
            raise RuntimeError(f"{report['request']['mode']} 模式没有识别到目标；VLM 原始回复已保存")
        box = target["coordinates"] if target["kind"] == "box" else None
        points = [target["coordinates"]] if target["kind"] == "point" else []
        start = time.perf_counter()
        with torch.inference_mode():
            result = run_sam2(sample.aligned_bgr, foreground=points, box=box, predictor=predictor)
        index = int(result.scores.argmax())
        mask = result.masks[index]
        if not mask.any():
            raise RuntimeError("SAM2 返回空 mask")
        folder = save_result(args.results, sample, "vlm_sam2", mask,
            parameters={"box_xyxy": box, "positive_points_uv": points, "negative_points_uv": [],
                        "candidate_index": index, "sam_score": float(result.scores[index])},
            prompt=report, models={"sam2": {"checkpoint": str(model.checkpoint), "config": model.config},
                                   "vlm": {"endpoint": report["request"]["endpoint"], "model": settings["model"]}},
            aligned_bgr=sample.aligned_bgr)
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        print(f"SAM {target['kind']}: {time.perf_counter()-start:.1f}s; {json.dumps(metadata['metrics'])}; saved={folder}", flush=True)
    print("Live VLM text/box/point + SAM2 checks passed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never dump locals, request headers or credentials on a failed live call.
        raise SystemExit(f"{type(exc).__name__}: {exc}") from None
