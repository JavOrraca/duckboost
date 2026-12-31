"""Build the app uploads offline from the marketplace ZIP linked on plugin.qmd."""

import argparse
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo

VERSION = "0.2.2.1"
ARCHIVE = f"duckboost-plugin-{VERSION}"
DIGEST = "85939b532db2196495b5c0de713ad6d3e52da894b554fc6111e3e9dca4c99a12"
TAR_DIGEST = "fd74719b4830a08b869ea7b2126f83e22e903c1f60da23c4e269f063793c52f1"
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
        if shared["data/penguins.csv"] != (OUTPUT.parents[1] / "data/penguins.csv").read_bytes():
            raise SystemExit("The plugin and walkthrough must use the same penguins CSV.")
        for topic in ("setup", "prepare", "regression", "classification", "tune", "export"):
            skill = f"duckboost-{topic}"
            prefix = f"{plugin}/skills/{skill}/"
            members = {key.removeprefix(prefix): source.read(key)
                       for key in source.namelist() if key.startswith(prefix)}
            if set(members) != {"SKILL.md"}:
                raise SystemExit(f"Expected only the self-contained SQL guide for {skill}")
            cowork.update({f"skills/{skill}/{key}": value for key, value in members.items()})
            # Single-skill uploads cannot rely on sibling skills being installed.
            members.update(shared)
            members["LICENSE"] = license_text
            package(skill, {f"{skill}/{key}": value for key, value in members.items()}, args.check)
        package("duckboost-cowork", cowork, args.check)


if __name__ == "__main__":
    main()
