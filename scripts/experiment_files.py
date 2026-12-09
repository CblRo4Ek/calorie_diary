"""Контрольные суммы, атомарное сохранение и состояние обучения."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, lambda temporary: temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"))


def artifact_valid(path, context):
    path = Path(path)
    try:
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        return metadata["context"] == context and metadata["sha256"] == sha256(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_artifact(path, context, writer):
    path = Path(path)
    atomic_write(path, writer)
    save_json(path.with_suffix(path.suffix + ".json"), {
        "context": context, "sha256": sha256(path),
    })


def begin_run(directory, context):
    save_json(Path(directory) / "state.json", {"status": "running", "context": context})


def finish_run(directory, context):
    directory = Path(directory)
    with (directory / "history.csv").open() as stream:
        history = list(csv.DictReader(stream))
    if not history or int(history[-1]["epoch"]) != context["epochs"]:
        raise ValueError("История не содержит последнюю эпоху: обучение ещё не завершено.")
    save_json(directory / "state.json", {
        "status": "complete", "context": context,
        "files": {name: sha256(directory / name) for name in ("best.pt", "history.csv")},
    })


def run_complete(directory, context):
    directory = Path(directory)
    try:
        state = json.loads((directory / "state.json").read_text())
        return (state["status"] == "complete" and state["context"] == context
                and all(state["files"][name] == sha256(directory / name)
                        for name in ("best.pt", "history.csv")))
    except (OSError, ValueError, KeyError, TypeError):
        return False
