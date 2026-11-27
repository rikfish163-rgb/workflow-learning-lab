import json
import os
import struct

import pytest

from scripts.inspect_training_assets import file_identity, file_sha256, inspect_model, main


def cached_model(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    header = json.dumps({"weight": {
        "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
    }}).encode()
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
    (tmp_path / "weight-source.json").write_text(json.dumps({
        "hf_repo": "synthetic/model", "hf_revision": "registered-revision",
        "files": [{"name": shard.name, "size": shard.stat().st_size,
                   "sha256": file_sha256(shard)}],
    }))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"weight": shard.name},
    }))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "synthetic", "architectures": ["SyntheticModel"],
        "text_config": {"num_hidden_layers": 2, "layer_types": ["full_attention"]},
    }))
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (tmp_path / name).write_text("{}")
    return tmp_path


def test_verifies_recorded_shards_and_complete_tensor_coverage(tmp_path):
    directory = cached_model(tmp_path)
    report = inspect_model(directory, "registered-revision")
    assert report["tensor_count"] == 1
    assert report["revision"] == "registered-revision"
    assert report["layer_types"] == ["full_attention"]


def test_rejects_payload_tampering_with_unchanged_size(tmp_path):
    directory = cached_model(tmp_path)
    shard = directory / "model-00001-of-00001.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1] + b"\1")
    with pytest.raises(ValueError, match="hash differs"):
        inspect_model(directory, "registered-revision")


def test_rejects_incomplete_tensor_index(tmp_path):
    directory = cached_model(tmp_path)
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"weight": "model-00001-of-00001.safetensors",
                       "missing": "model-00001-of-00001.safetensors"},
    }))
    with pytest.raises(ValueError, match="complete tensor index"):
        inspect_model(directory, "registered-revision")


def test_rejects_revision_drift(tmp_path):
    with pytest.raises(ValueError, match="revision differs"):
        inspect_model(cached_model(tmp_path), "another-revision")


def test_missing_optional_runtime_files_preserve_legacy_receipt_schema(tmp_path):
    directory = cached_model(tmp_path)
    (directory / "cpu-preparation.json").write_text("{}")
    output = tmp_path / "receipt.json"
    main(["--model-dir", str(directory), "--revision", "registered-revision",
          "--output", str(output)])
    receipt = json.loads(output.read_text())
    assert receipt["schema_version"] == 1
    assert set(receipt) == {"schema_version", "model", "elapsed_seconds"}
    assert set(receipt["model"]["files"]) == {
        "model-00001-of-00001.safetensors", "config.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json",
        "weight-source.json",
    }
    assert all(set(metadata) == {"bytes", "mtime_ns", "inode", "ctime_ns", "sha256"}
               for metadata in receipt["model"]["files"].values())


@pytest.mark.parametrize("name", (
    "generation_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
    "added_tokens.json", "vocab.txt", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model", "chat_template.json", "processor_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
))
def test_receipt_binds_existing_optional_runtime_files(tmp_path, name):
    directory = cached_model(tmp_path)
    path = directory / name
    path.write_bytes(b"synthetic optional runtime metadata\n")
    output = tmp_path / "receipt.json"
    main(["--model-dir", str(directory), "--revision", "registered-revision",
          "--output", str(output)])
    receipt = json.loads(output.read_text())
    assert receipt["schema_version"] == 1
    assert receipt["model"]["files"][name] == {
        **file_identity(path), "sha256": file_sha256(path),
    }


@pytest.mark.parametrize("name", (
    "generation_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
    "added_tokens.json",
))
def test_rejects_optional_runtime_mutation_during_hashing(tmp_path, monkeypatch, name):
    directory = cached_model(tmp_path)
    optional = directory / name
    optional.write_bytes(b"original")
    before = file_identity(optional)

    def hash_and_mutate(path):
        digest = file_sha256(path)
        if path == optional:
            path.write_bytes(b"modified")
            os.utime(path, ns=(path.stat().st_atime_ns, before["mtime_ns"]))
        return digest

    monkeypatch.setattr("scripts.inspect_training_assets.file_sha256", hash_and_mutate)
    with pytest.raises(ValueError, match="configuration changed during inspection"):
        inspect_model(directory, "registered-revision")
    assert optional.stat().st_size == before["bytes"]
    assert optional.stat().st_mtime_ns == before["mtime_ns"]


def test_rejects_optional_runtime_replacement_with_same_content_and_mtime(tmp_path, monkeypatch):
    directory = cached_model(tmp_path)
    optional = directory / "vocab.json"
    optional.write_text("{}")
    before = file_identity(optional)
    original_digest = file_sha256(optional)

    def hash_and_replace(path):
        digest = file_sha256(path)
        if path == optional:
            replacement = directory / "replacement.json"
            replacement.write_bytes(optional.read_bytes())
            os.utime(replacement, ns=(replacement.stat().st_atime_ns, before["mtime_ns"]))
            replacement.replace(optional)
        return digest

    monkeypatch.setattr("scripts.inspect_training_assets.file_sha256", hash_and_replace)
    with pytest.raises(ValueError, match="configuration changed during inspection"):
        inspect_model(directory, "registered-revision")
    assert file_sha256(optional) == original_digest
    assert optional.stat().st_mtime_ns == before["mtime_ns"]
    assert optional.stat().st_ino != before["inode"]


def test_rejects_optional_runtime_mutation_while_hashing_later_shard(tmp_path, monkeypatch):
    directory = cached_model(tmp_path)
    optional = directory / "special_tokens_map.json"
    optional.write_text("{}")

    def hash_and_mutate(path):
        digest = file_sha256(path)
        if path.name.endswith(".safetensors"):
            optional.write_text('{"changed": true}')
        return digest

    monkeypatch.setattr("scripts.inspect_training_assets.file_sha256", hash_and_mutate)
    with pytest.raises(ValueError, match="changed during inspection"):
        inspect_model(directory, "registered-revision")


@pytest.mark.parametrize("initially_present", (False, True))
def test_rejects_optional_runtime_inventory_changes(tmp_path, monkeypatch, initially_present):
    directory = cached_model(tmp_path)
    optional = directory / "generation_config.json"
    if initially_present:
        optional.write_text("{}")

    def hash_and_change_inventory(path):
        digest = file_sha256(path)
        if path.name.endswith(".safetensors"):
            if initially_present:
                optional.unlink()
            else:
                optional.write_text("{}")
        return digest

    monkeypatch.setattr("scripts.inspect_training_assets.file_sha256", hash_and_change_inventory)
    with pytest.raises(ValueError, match="changed during inspection"):
        inspect_model(directory, "registered-revision")


@pytest.mark.parametrize("target_exists", (False, True))
def test_rejects_optional_runtime_symlinks_including_dangling_links(tmp_path, target_exists):
    directory = cached_model(tmp_path)
    target = directory / "unbound.json"
    if target_exists:
        target.write_text("{}")
    (directory / "added_tokens.json").symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        inspect_model(directory, "registered-revision")


def test_rejects_optional_runtime_directory(tmp_path):
    directory = cached_model(tmp_path)
    (directory / "generation_config.json").mkdir()
    with pytest.raises(ValueError, match="regular file"):
        inspect_model(directory, "registered-revision")


@pytest.mark.parametrize("initially_present", (False, True))
def test_receipt_rechecks_optional_runtime_files_after_cpu_preflight(
        tmp_path, monkeypatch, initially_present):
    directory = cached_model(tmp_path)
    optional = directory / "generation_config.json"
    if initially_present:
        optional.write_text("{}")
    output = tmp_path / "receipt.json"

    def mutate_during_cpu_preflight(model_directory):
        assert model_directory == directory
        optional.write_text('{"changed": true}')
        return {"cuda_initialized": False}

    monkeypatch.setattr("scripts.inspect_training_assets.inspect_environment",
                        mutate_during_cpu_preflight)
    with pytest.raises(ValueError, match="changed during inspection"):
        main(["--model-dir", str(directory), "--revision", "registered-revision",
              "--output", str(output), "--check-imports"])
    assert not output.exists()
