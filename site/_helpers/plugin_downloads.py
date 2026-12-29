"""Repackage the official marketplace ZIP for the two upload forms on plugin.qmd."""

import argparse
from hashlib import sha256
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo

VERSION = "0.2.0"
ARCHIVE = f"duckboost-plugin-{VERSION}"
URL = f"https://github.com/JavOrraca/duckboost-plugin/releases/download/v{VERSION}/{ARCHIVE}.zip"
DIGEST = "1b51b1fdc4107c631732dde4439c997f6108d043f311e6780282f641c44bb313"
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
    parser.add_argument("--archive", type=Path, help="Use an already downloaded release ZIP")
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise SystemExit(f"Unexpected SHA-256 for {ARCHIVE}.zip")

    with ZipFile(io.BytesIO(data)) as source:
        plugin = f"{ARCHIVE}/plugins/duckboost"
        license_text = source.read(f"{ARCHIVE}/LICENSE")
        cowork = {"LICENSE": license_text}
        for member in (".claude-plugin/plugin.json", "README.md", "assets/icon.png"):
            cowork[member] = source.read(f"{plugin}/{member}")
        for topic in ("setup", "regression", "classification", "export"):
            skill = f"duckboost-{topic}"
            path = f"{skill}/SKILL.md"
            text = source.read(f"{plugin}/skills/{path}")
            package(skill, {path: text, f"{skill}/LICENSE": license_text}, args.check)
            cowork[f"skills/{path}"] = text
        package("duckboost-cowork", cowork, args.check)


if __name__ == "__main__":
    main()
