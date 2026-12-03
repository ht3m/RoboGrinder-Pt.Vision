import unittest

from ui.language import language, tr
from ui.lab_strings import EN_PROMPT_TEMPLATES
from pipelines.vlm import build_prompt


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.previous = language.code
        language.set("en")

    def tearDown(self):
        language.set(self.previous)

    def test_multiline_and_dynamic_values(self):
        self.assertEqual(tr("种子：(5, 8)\n平面点：100\n到种子平面 RMS：0.1 mm"),
                         "Seed: (5, 8)\nPlane points: 100\nRMS distance to seed plane: 0.1 mm")
        self.assertEqual(tr("种子：(5, 8)；请运行平面生长"), "Seed: (5, 8); run plane growing")

    def test_nested_error(self):
        self.assertEqual(tr("VLM 失败：VLM 连接失败或超时（TimeoutError）"),
                         "VLM failed: VLM connection failed or timed out (TimeoutError)")

    def test_user_data_is_not_translated(self):
        self.assertEqual(tr("已选：未知， 共 1 个目标"), "已选：未知， 共 1 个目标")
        self.assertEqual(tr("已加载 D:/图片/未知.png"), "Loaded D:/图片/未知.png")
        self.assertEqual(tr("未知 · 框"), "未知 · Box")

    def test_back_to_chinese(self):
        language.set("zh")
        self.assertEqual(tr("运行 SAM2"), "运行 SAM2")

    def test_english_templates_keep_protocol(self):
        for mode, template in EN_PROMPT_TEMPLATES.items():
            prompt = build_prompt(template, "right bevel")
            self.assertIn("right bevel", prompt)
            if mode != "text":
                self.assertIn('"coordinate_system":"normalized_1000"', prompt)
                self.assertIn('"objects"', prompt)


if __name__ == "__main__":
    unittest.main()
