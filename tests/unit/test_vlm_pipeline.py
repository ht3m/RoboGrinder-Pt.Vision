"""VLM box adapter tests; no network or model access."""

import base64
from io import BytesIO
import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from pipelines.vlm import (chat_completions_url, parse_bbox, propose_box, parse_targets,
                          request_vlm, build_prompt, PROMPT_TEMPLATES, load_vlm_settings)


class VlmPipelineTests(unittest.TestCase):
    def test_named_boxes_points_and_explicit_coordinate_systems(self):
        result = parse_targets({"coordinate_system": "normalized_1000", "objects": [
            {"label": "盒子", "bbox": [100, 200, 900, 800]},
            {"label": "杯子", "point": [500, 500]}]}, 101, 51)
        self.assertEqual(result, [dict(label="盒子", kind="box", coordinates=(10, 10, 90, 40)),
                                  dict(label="杯子", kind="point", coordinates=(50, 25))])
        self.assertEqual(parse_targets('```json\n[{"label":"杯子","point_2d":[0,1000]}]\n```',
                                       101, 51)[0]["coordinates"], (0, 50))
        self.assertEqual(parse_targets({"point": [1, 1], "coordinate_system": "pixel"},
                                       101, 51)[0]["coordinates"], (1, 1))
        self.assertEqual(parse_targets({"point": [1, 1], "coordinate_system": "normalized"},
                                       101, 51)[0]["coordinates"], (100, 50))
        self.assertEqual(parse_targets({"objects": []}, 101, 51), [])
        for invalid in ({"point": [1001, 0]}, {"point": [True, 3]}, {"point": [float('inf'), 0]},
                        {"point": [1, 2], "bbox": [0, 0, 10, 10]}, {"objects": {}},
                        {"point": [101, 1], "coordinate_system": "pixel"},
                        {"bbox": [3, 3, 2, 4]}, {"point": [1, 2], "coordinate_system": "guess"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_targets(invalid, 101, 51)

    def test_free_text_and_truncated_reply_preserved(self):
        def transport(request, *, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["messages"][1]["content"][0]["text"], "描述场景")
            self.assertEqual(body["temperature"], 0.4)
            self.assertEqual(body["max_tokens"], 1024)
            return BytesIO(json.dumps({"choices": [{"message": {"content": [
                {"type": "text", "text": "桌面上有一个盒子"}]}, "finish_reason": "length"}],
                "usage": {"total_tokens": 20}}).encode())
        reply = request_vlm(np.zeros((10, 20, 3), np.uint8), "描述场景", "https://example.test", "vision",
                            temperature=0.4, max_tokens=1024, transport=transport)
        self.assertEqual(reply["text"], "桌面上有一个盒子")
        self.assertEqual(reply["finish_reason"], "length")
        self.assertEqual(reply["usage"]["total_tokens"], 20)

    def test_request_error_does_not_expose_auth_or_server_body(self):
        def transport(request, *, timeout):
            raise HTTPError(request.full_url, 401, "secret", {}, BytesIO(b"secret"))
        with self.assertRaises(RuntimeError) as caught:
            request_vlm(np.zeros((10, 20, 3), np.uint8), "prompt", "https://example.test", "vision",
                        api_key="secret", transport=transport)
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))

    def test_templates_and_project_env(self):
        self.assertEqual(build_prompt(PROMPT_TEMPLATES["text"], "描述场景"), "描述场景")
        self.assertIn('"objects"', build_prompt(PROMPT_TEMPLATES["box"], "盒子"))
        with self.assertRaises(ValueError):
            build_prompt("missing placeholder", "盒子")
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {}, clear=True):
            path = Path(folder) / ".env"
            path.write_text('# comment\nPARATERA_API_KEY="fake=key"\nVL_MODEL_NAME=test\n', encoding="utf-8-sig")
            settings = load_vlm_settings(path)
            self.assertEqual(settings["api_key"], "fake=key")
            self.assertEqual(settings["model"], "test")
            self.assertEqual(settings["url"], "https://llmapi.paratera.com/v1")
            with patch.dict("os.environ", {"PARATERA_API_KEY": "env-key"}):
                self.assertEqual(load_vlm_settings(path)["api_key"], "env-key")

    def test_url_forms_and_no_embedded_credentials(self):
        self.assertEqual(chat_completions_url("https://example.test"),
                         "https://example.test/v1/chat/completions")
        self.assertEqual(chat_completions_url("https://example.test/v1/"),
                         "https://example.test/v1/chat/completions")
        self.assertEqual(chat_completions_url("http://localhost:8000/v1/chat/completions"),
                         "http://localhost:8000/v1/chat/completions")
        for value in ("https://user:secret@example.test/v1", "https://example.test/v1?key=x",
                      "file:///tmp/server", "https://example.test/custom"):
            with self.assertRaises(ValueError):
                chat_completions_url(value)

    def test_parse_pixel_normalized_and_invalid_boxes(self):
        self.assertEqual(parse_bbox('```json\n{"bbox":[2,3,20,10]}\n```', 100, 50),
                         (2, 3, 20, 10))
        self.assertEqual(parse_bbox({"bbox": [0.1, 0.2, 0.9, 0.8],
                                     "coordinate_system": "normalized"}, 101, 51),
                         (10, 10, 90, 40))
        self.assertEqual(parse_bbox({"bbox": [-10, -5, 110, 60]}, 100, 50),
                         (0, 0, 99, 49))
        for value in ({"bbox": [5, 5, 5, 10]}, {"bbox": [101, 0, 120, 10]},
                      {"bbox": [0, 0, float("nan"), 10]}, {"bbox": [1, 2, 3]}):
            with self.assertRaises(ValueError):
                parse_bbox(value, 100, 50)

    def test_request_image_prompt_and_auth_header(self):
        bgr = np.zeros((20, 30, 3), dtype=np.uint8)
        bgr[:, :] = [20, 70, 180]
        seen = {}

        def transport(request, *, timeout):
            seen["url"] = request.full_url
            seen["timeout"] = timeout
            seen["authorization"] = request.get_header("Authorization")
            seen["body"] = json.loads(request.data)
            return BytesIO(json.dumps({"choices": [{"message": {
                "content": '{"bbox":[1,2,20,15],"coordinate_system":"pixel"}'
            }}]}).encode())

        box = propose_box(bgr, "红色物体", "https://example.test/v1", "vision", "private-key",
                          timeout=8, transport=transport)
        self.assertEqual(box, (1, 2, 20, 15))
        self.assertEqual(seen["url"], "https://example.test/v1/chat/completions")
        self.assertEqual(seen["authorization"], "Bearer private-key")
        self.assertEqual(seen["timeout"], 8)
        body = seen["body"]
        self.assertEqual(body["model"], "vision")
        self.assertEqual(body["messages"][1]["content"][0]["text"], "红色物体")
        image_url = body["messages"][1]["content"][1]["image_url"]["url"]
        encoded = base64.b64decode(image_url.split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, bgr.shape)
        np.testing.assert_allclose(decoded[0, 0], bgr[0, 0], atol=3)
        self.assertNotIn("private-key", json.dumps(body))


if __name__ == "__main__":
    unittest.main()
