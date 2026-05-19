import os
import tempfile
from pathlib import Path

from speaker_enhancer import create_embedded_enhancer


def test_create_embedded_enhancer_returns_none_when_model_dir_missing():
    enhancer = create_embedded_enhancer("missing-model-dir")
    assert enhancer is None


def test_create_embedded_enhancer_returns_none_when_model_file_missing():
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text('{"max_length": 128}', encoding="utf-8")
        enhancer = create_embedded_enhancer(tmp)
    assert enhancer is None
