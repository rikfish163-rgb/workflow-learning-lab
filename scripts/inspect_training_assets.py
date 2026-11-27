"""Verify cached model files and a CPU-only training environment before allocation."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import struct
import time
from pathlib import Path

PACKAGES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors")
OPTIONAL_RUNTIME_FILES = (
    "generation_config.json", "vocab.json", "vocab.txt", "merges.txt",
    "special_tokens_map.json", "added_tokens.json", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model", "chat_template.json", "processor_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path):
    info = Path(path).stat()
    return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "inode": info.st_ino, "ctime_ns": info.st_ctime_ns}


def _verify_model_snapshot(directory, files):
    directory = Path(directory)
    for name in OPTIONAL_RUNTIME_FILES:
        path = directory / name
        if name not in files and (path.exists() or path.is_symlink()):
            raise ValueError("cached runtime configuration inventory changed during inspection")
    for name, metadata in files.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("cached model file changed during inspection")
        actual = file_identity(path)
        if actual != {key: metadata[key] for key in actual}:
            raise ValueError("cached model file changed during inspection")
        if name in OPTIONAL_RUNTIME_FILES:
            digest = file_sha256(path)
            if (digest != metadata["sha256"] or path.is_symlink() or not path.is_file()
                    or file_identity(path) != actual):
                raise ValueError("cached configuration changed during inspection")


def inspect_model(directory, expected_revision):
    directory = Path(directory).resolve(strict=True)
    files = {}
    configuration_names = (
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "model.safetensors.index.json", "weight-source.json",
    ) + tuple(
        name for name in OPTIONAL_RUNTIME_FILES
        if (directory / name).exists() or (directory / name).is_symlink()
    )
    for name in configuration_names:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("cached configuration must be a regular file")
        before = file_identity(path)
        digest = file_sha256(path)
        if path.is_symlink() or not path.is_file() or file_identity(path) != before:
            raise ValueError("cached configuration changed during inspection")
        files[name] = {**before, "sha256": digest}
    source = json.loads((directory / "weight-source.json").read_text())
    if source.get("hf_revision") != expected_revision:
        raise ValueError("cached model revision differs")
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    names = {row["name"] for row in source["files"]}
    if len(names) != len(source["files"]) or set(weight_map.values()) != names:
        raise ValueError("weight source and tensor index differ")
    tensor_names = set()
    for row in source["files"]:
        name = row["name"]
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid cached shard name")
        path = directory / name
        before = file_identity(path)
        if path.is_symlink() or before["bytes"] != row["size"]:
            raise ValueError("cached model shard is missing or has a different size")
        digest = file_sha256(path)
        if digest != row["sha256"]:
            raise ValueError("cached model shard hash differs")
        if file_identity(path) != before:
            raise ValueError("cached model shard changed during inspection")
        with path.open("rb") as stream:
            header_length = struct.unpack("<Q", stream.read(8))[0]
            if not 2 <= header_length <= min(path.stat().st_size - 8, 32 * 1024 * 1024):
                raise ValueError("invalid safetensors header length")
            header = json.loads(stream.read(header_length))
        payload_bytes = path.stat().st_size - header_length - 8
        for tensor, metadata in header.items():
            if tensor == "__metadata__":
                continue
            start, end = metadata["data_offsets"]
            if (tensor in tensor_names or weight_map.get(tensor) != name
                    or type(start) is not int or type(end) is not int
                    or not 0 <= start <= end <= payload_bytes):
                raise ValueError("cached tensor coverage or storage differs")
            tensor_names.add(tensor)
        files[name] = {**before, "sha256": digest}
    if tensor_names != set(weight_map):
        raise ValueError("cached shards do not cover the complete tensor index")
    config = json.loads((directory / "config.json").read_text())
    _verify_model_snapshot(directory, files)
    return {
        "repo": source["hf_repo"], "revision": expected_revision,
        "model_directory": str(directory), "files": files, "tensor_count": len(tensor_names),
        "model_type": config["model_type"], "architectures": config["architectures"],
        "text_layers": config["text_config"]["num_hidden_layers"],
        "layer_types": sorted(set(config["text_config"]["layer_types"])),
        "verification_scope": "Local files match the recorded cache source and tensor index.",
    }


def inspect_environment(directory):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU preflight requires explicitly empty CUDA visibility")
    versions = {}
    for package in PACKAGES:
        module = importlib.import_module(package)
        versions[package] = {"version": importlib.metadata.version(package),
                             "module_path": str(Path(module.__file__).resolve())}
    import torch
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "system", "content": "Return only a JSON tool call."},
                {"role": "user", "content": "List the available tools."}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not prompt_tokens or tokenizer.decode(prompt_tokens) != prompt:
        raise ValueError("tokenizer prompt round trip failed")
    if torch.cuda.is_initialized():
        raise ValueError("CPU preflight unexpectedly initialized CUDA")
    return {
        "packages": versions, "torch_cuda_build": torch.version.cuda,
        "cuda_initialized": False, "tokenizer_class": type(tokenizer).__name__,
        "vocabulary_size": len(tokenizer), "nonthinking_prompt_tokens": len(prompt_tokens),
        "config_class": type(config).__name__,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-imports", action="store_true")
    args = parser.parse_args(argv)
    started = time.monotonic()
    report = {"schema_version": 1, "model": inspect_model(args.model_dir, args.revision)}
    if args.check_imports:
        report["environment"] = inspect_environment(args.model_dir)
        _verify_model_snapshot(report["model"]["model_directory"], report["model"]["files"])
    report["elapsed_seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"status": "passed", "output": str(args.output),
                      "tensor_count": report["model"]["tensor_count"],
                      "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
