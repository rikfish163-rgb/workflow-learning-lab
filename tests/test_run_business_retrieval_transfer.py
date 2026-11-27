"""CPU checks for the independent transfer driver's input boundary."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_business_retrieval_transfer as transfer


def write_json(path, value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "ROOT", tmp_path)
    public = {
        "request_set_id": "synthetic-transfer-fixture", "gold_included": False,
        "requests": [{"request_id": "fixture-query", "query": "public reference"}],
    }
    gold = {
        "role": "evaluation_only", "request_set_id": public["request_set_id"],
        "gold": [{"request_id": "fixture-query", "answerable": True}],
    }
    frozen = {
        "status": "sealed_before_new_request_scoring", "seed": 53,
        "request_ids": ["fixture-query"], "request_count": 1,
    }
    for key, value in (("public_requests", public), ("private_gold", gold), ("corpus", {"documents": []})):
        path = tmp_path / f"{key}.json"
        frozen[f"{key}_path"] = path.name
        frozen[f"{key}_file_sha256"] = write_json(path, value)
    path = tmp_path / "freeze.json"
    write_json(path, frozen)
    return path, frozen, public, gold


def test_cli_help_keeps_optional_models_unloaded():
    result = subprocess.run(
        [sys.executable, "-c", "from scripts.run_business_retrieval_transfer import main\n"
         "import sys\nsys.argv=['transfer','--help']\n"
         "try:\n main()\nexcept SystemExit as error:\n assert error.code == 0\n"
         "assert 'torch' not in sys.modules\n"], capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[1], timeout=10,
    )
    assert result.returncode == 0
    assert "--freeze" in result.stdout and "--scorer" in result.stdout


def test_repetition_change_is_rejected_before_reading_data(tmp_path):
    with pytest.raises(ValueError, match="five alternating"):
        transfer.run(tmp_path / "absent", tmp_path / "absent", tmp_path / "run", repetitions=1)
    assert not (tmp_path / "run").exists()


def test_frozen_input_drift_is_rejected_before_setup(inputs, tmp_path):
    path, frozen, public, _ = inputs
    public["requests"][0]["query"] = "changed public text"
    write_json(tmp_path / frozen["public_requests_path"], public)
    with pytest.raises(ValueError, match="frozen transfer data changed"):
        transfer.run(path, tmp_path / "unused-scorer", tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_gold_cannot_enter_public_request_pack(inputs, tmp_path):
    path, frozen, public, _ = inputs
    public["gold_included"] = True
    frozen["public_requests_file_sha256"] = write_json(tmp_path / frozen["public_requests_path"], public)
    write_json(path, frozen)
    with pytest.raises(ValueError, match="private gold must be separate"):
        transfer.run(path, tmp_path / "unused-scorer", tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_private_labels_need_explicit_evaluation_role(inputs, tmp_path):
    path, frozen, _, gold = inputs
    gold["role"] = "training"
    frozen["private_gold_file_sha256"] = write_json(tmp_path / frozen["private_gold_path"], gold)
    write_json(path, frozen)
    with pytest.raises(ValueError, match="private gold must be separate"):
        transfer.run(path, tmp_path / "unused-scorer", tmp_path / "run")
    assert not (tmp_path / "run").exists()
