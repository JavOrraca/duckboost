"""Build the app uploads offline from the marketplace ZIP linked on plugin.qmd."""

import argparse
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo

VERSION = "0.2.2"
ARCHIVE = f"duckboost-plugin-{VERSION}"
DIGEST = "934af85ad18c8c01551ac8b9e8f62ca4b1cffd505ee7b5c6ae9eddc2ab2d6721"
TAR_DIGEST = "5de3eec5f1a213897285f6d6c8c72d9fa06a77731fcfe0e3a0f1660ef125787a"
OUTPUT = Path(__file__).resolve().parents[1] / "downloads"


def package(name, files, check):
    path = OUTPUT / f"{name}-{VERSION}.zip"
    # Fixed timestamps and uncompressed entries make regeneration byte-stable.
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as bundle:
        for member, data in sorted(files.items()):
            info = ZipInfo(member)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data)
    if check:
        if path.read_bytes() != buffer.getvalue():
            raise SystemExit(f"Outdated upload file: {path}")
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(buffer.getvalue())
    print(path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=OUTPUT / f"{ARCHIVE}.zip",
                        help="Path to the marketplace ZIP")
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    data = args.archive.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise SystemExit(f"Unexpected SHA-256 for {ARCHIVE}.zip")
    if sha256((OUTPUT / f"{ARCHIVE}.tar.gz").read_bytes()).hexdigest() != TAR_DIGEST:
        raise SystemExit(f"Unexpected SHA-256 for {ARCHIVE}.tar.gz")

    with ZipFile(io.BytesIO(data)) as source:
        plugin = f"{ARCHIVE}/plugins/duckboost"
        license_text = source.read(f"{ARCHIVE}/LICENSE")
        cowork = {"LICENSE": license_text}
        for member in (".claude-plugin/plugin.json", "README.md", "assets/icon.png"):
            cowork[member] = source.read(f"{plugin}/{member}")
        shared = {f"data/{name}": source.read(f"{plugin}/data/{name}")
                  for name in ("README.md", "penguins.csv")}
        cowork.update(shared)
        workflow = source.read(f"{plugin}/skills/duckboost-export/scripts/workflow.py")
        for topic in ("setup", "prepare", "regression", "classification", "tune", "export"):
            skill = f"duckboost-{topic}"
            prefix = f"{plugin}/skills/{skill}/"
            members = {key.removeprefix(prefix): source.read(key)
                       for key in source.namelist() if key.startswith(prefix)}
            if "SKILL.md" not in members:
                raise SystemExit(f"No skill instructions for {skill}")
            cowork.update({f"skills/{skill}/{key}": value for key, value in members.items()})
            # Single-skill uploads cannot rely on sibling skills being installed.
            if topic == "tune":
                members["scripts/workflow.py"] = workflow
            members.update(shared)
            members["LICENSE"] = license_text
            package(skill, {f"{skill}/{key}": value for key, value in members.items()}, args.check)
        package("duckboost-cowork", cowork, args.check)


if __name__ == "__main__":
    main()
