"""Build inspected code-only distributions from an allowlisted staging directory."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT_FILES = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "NOTICE",
    "MANIFEST.in",
    ".gitignore",
    "Dockerfile",
    "compose.yaml",
    ".dockerignore",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "download_data.py",
    "build_labelling_pool.py",
    "prepare_complaints.py",
    "prepare_topic_model.py",
    "review_complaints.py",
    "train_complaints.py",
)
PATTERNS = (
    "src/feedbacklens/**/*.py",
    "app/*.py",
    "tests/*.py",
    "scripts/*.py",
    "notebooks/*.py",
    "notebooks/*.ipynb",
    "data/samples/*.csv",
    "data/samples/*.json",
    "data/samples/*.xlsx",
    "data/labelling_guidelines.md",
    ".streamlit/*.toml",
    ".github/workflows/*.yml",
    "requirements/*.txt",
)
FORBIDDEN = {"artifacts", "raw", "research", "labelling", "__pycache__", ".cache", ".tmp", ".git"}
BAD_SUFFIXES = (
    ".sqlite3",
    ".sqlite",
    ".db",
    ".pyc",
    ".pt",
    ".pth",
    ".safetensors",
    ".joblib",
    ".log",
)


def inspect_members(names):
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or FORBIDDEN.intersection(path.parts):
            raise ValueError(f"Forbidden distribution path: {name}")
        if any(part.startswith((".venv", ".env")) for part in path.parts) or name.endswith(
            BAD_SUFFIXES
        ):
            raise ValueError(f"Forbidden distribution file: {name}")


def build(root, out):
    root, out = root.resolve(), out.resolve()
    if out.exists():
        raise ValueError("Choose a new release output directory; nothing will be overwritten.")
    paths = {root / name for name in ROOT_FILES}
    paths.update(path for pattern in PATTERNS for path in root.glob(pattern) if path.is_file())
    for path in paths:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Missing or unsafe release source: {path.name}")
    stage = out / "staging"
    stage.mkdir(parents=True)
    for path in sorted(paths):
        relative = path.relative_to(root)
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"] = []
                    cell["execution_count"] = None
                cell["metadata"] = {}
            notebook["metadata"] = {
                k: v
                for k, v in notebook.get("metadata", {}).items()
                if k in {"kernelspec", "language_info"}
            }
            target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
        else:
            shutil.copyfile(path, target)
    subprocess.run([sys.executable, "-m", "build", "--outdir", str(out), str(stage)], check=True)
    archives = sorted([*out.glob("*.whl"), *out.glob("*.tar.gz")])
    if len(archives) != 2:
        raise ValueError("Expected one wheel and one source distribution.")
    manifest = {
        "scope": "code, documentation, tests, synthetic samples; no research data/models",
        "archives": {},
    }
    for archive in archives:
        if archive.suffix == ".whl":
            with zipfile.ZipFile(archive) as handle:
                names = handle.namelist()
        else:
            with tarfile.open(archive) as handle:
                entries = handle.getmembers()
                if any(item.issym() or item.islnk() for item in entries):
                    raise ValueError("Links are not allowed in the source archive.")
                names = [entry.name for entry in entries]
        inspect_members(names)
        manifest["archives"][archive.name] = {
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "bytes": archive.stat().st_size,
            "members": sorted(names),
        }
    subprocess.run([sys.executable, "-m", "twine", "check", *map(str, archives)], check=True)
    (out / "release-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                name: {k: v for k, v in info.items() if k != "members"}
                for name, info in manifest["archives"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.out)
