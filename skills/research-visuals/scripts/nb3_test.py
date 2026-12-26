# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for nb3.py: python3 skills/research-visuals/scripts/nb3_test.py"""

import base64
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nb3


class OutputFilesTest(unittest.TestCase):

  def run_cli(self, mode: str, out: str, images: list[tuple[str, bytes]]) -> dict[str, bytes]:
    """Runs nb3 against a canned response; returns the files it wrote, by name."""
    content = [
        {"type": "image", "mime_type": mime, "data": base64.b64encode(raw).decode("ascii")}
        for mime, raw in images
    ]
    body = json.dumps({"steps": [{"type": "model_output", "content": content}]}).encode("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
      argv = ["nb3.py", mode, "--prompt", "a cube", "--out", str(pathlib.Path(tmp) / out)]
      with mock.patch.object(sys, "argv", argv), \
          mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test"}), \
          mock.patch("urllib.request.urlopen", return_value=io.BytesIO(body)), \
          contextlib.redirect_stdout(io.StringIO()) as stdout:
        nb3.main()
      files = {path.name: path.read_bytes() for path in pathlib.Path(tmp).iterdir()}
      printed = [pathlib.Path(line).name for line in stdout.getvalue().splitlines()]
      self.assertCountEqual(printed, files)
      return files

  def test_svg_mode_keeps_every_image(self):
    files = self.run_cli("svg", "cube.svg", [
        ("image/png", b"preview"), ("image/svg+xml", b"<svg/>"), ("image/svg+xml", b"<svg>2</svg>")])
    self.assertEqual(
        files, {"cube.png": b"preview", "cube.svg": b"<svg/>", "cube_2.svg": b"<svg>2</svg>"})

  def test_generate_numbers_further_images(self):
    files = self.run_cli("generate", "cube.png", [("image/png", b"1"), ("image/png", b"2")])
    self.assertEqual(files, {"cube.png": b"1", "cube_2.png": b"2"})

  def test_svg_mode_fails_without_an_svg(self):
    with self.assertRaisesRegex(SystemExit, "No SVG returned"):
      self.run_cli("svg", "cube.svg", [("image/png", b"preview")])


if __name__ == "__main__":
  unittest.main()
