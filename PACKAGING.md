# Packaging duckboost as a community extension

This repository is a standalone DuckDB extension in the
[extension-template](https://github.com/duckdb/extension-template) layout. It
targets DuckDB **2.0.1 LTS**:

| Knob | Value |
| --- | --- |
| `duckdb` submodule | `8d78114e90a53823803660bf821f6073ac87da8c` (`v2.0.1`) |
| Local binary footer | `v2.0.1` |
| `extension-ci-tools` | `v2.0-cyanoptera` (`e97b2bf7210a29f58546bbdce4e8ac169316377c`) |

Optional ML vendor libraries stay out of the default community binary.

## Why the two git submodules stay

Do **not** remove `duckdb` or `extension-ci-tools`. The official extension
template uses both:

- `extension-ci-tools` provides the shared `Makefile` (`make` / `make test` /
  format / CI reusable workflows).
- `duckdb` is the engine the local shell and tests link against.

Community CI ignores these submodule SHAs and builds from its own DuckDB pin
plus your `repo.ref`. The [community workflow](https://github.com/duckdb/community-extensions/blob/e13b63f7cbed4c94a529774f9e34a8c1293a1418/.github/workflows/build.yml) targets v2.0.1.
Check the current workflow and confirm the deployed package in a clean 2.0.1 CLI.

## Build

```bash
git submodule update --init --recursive
make
# or
GEN=ninja make
```

The root `Makefile` sets `DUCKDB_VERSION` / `OVERRIDE_GIT_DESCRIBE` to `v2.0.1`
and `DUCKDB_COMMIT` to the release SHA so extension footers match community
hosts.

Artifacts:

- Shell: `./build/release/duckdb`
- Tests: `make test`
- Loadable extension: `build/release/extension/duckboost/duckboost.duckdb_extension`
- Footer check: `make check-extension-metadata` (expects `v2.0.1` in the binary)

The shell, `libduckdb` and `make test` have duckboost statically linked
(`duckdb_extension_statically_link` in `extension_config.cmake`), so
`LOAD duckboost;` works there. To check the loadable file itself, load it from
an unsigned DuckDB 2.0.1 shell built from the same submodule commit **without**
duckboost linked:

```bash
/path/to/other/duckdb -unsigned
```

```sql
LOAD '<path>/build/release/extension/duckboost/duckboost.duckdb_extension';
```

## Community extensions

duckboost is published:
https://duckdb.org/community_extensions/extensions/duckboost

```sql
INSTALL duckboost FROM community;
LOAD duckboost;
```

Descriptor source of truth:
[`docs/community_extensions_description.yml`](docs/community_extensions_description.yml).
Function docs for the community “Added Functions” table:
[`docs/community_extensions_function_descriptions.csv`](docs/community_extensions_function_descriptions.csv).
Republish checklist: [`docs/COMMUNITY_PUBLISH.md`](docs/COMMUNITY_PUBLISH.md).

To bump a release:

1. Cut a duckboost release and set `repo.ref` to that commit SHA.
2. Copy the YAML to `extensions/duckboost/description.yml` on a
   [community-extensions](https://github.com/duckdb/community-extensions) fork.
3. Copy the CSV to `extensions/duckboost/docs/function_descriptions.csv`.
4. Open a PR; after merge and deploy, `INSTALL` picks up the new build.

Docs: https://duckdb.org/community_extensions/documentation.html

### Descriptor fields (summary)

| Field | duckboost value |
| --- | --- |
| `extension.name` | `duckboost` |
| `extension.version` | latest release in [`CHANGELOG.md`](CHANGELOG.md) |
| `extension.license` | `MIT` |
| `extension.maintainers` | `JavOrraca` |
| `extension.requires_toolchains` | *(omit)* — default build is dependency-free CMake |
| `repo.github` | `JavOrraca/duckboost` |
| `repo.ref` | commit SHA to build (bump when submitting) |
| `repo.variegata` | *(omit)* — duckboost is 2.0-only |
| `repo.ref_next` | *(omit)* |
| `docs.hello_world` | Native first model on Palmer penguins via the public raw CSV URL |

Default community binaries intentionally omit vendor ML libraries: they ship the
native trainer + dump import. Optional `DUCKBOOST_WITH_*` native trainers are for
custom builds.

## Native trainer flags

| CMake option | Env hint | Effect |
| --- | --- | --- |
| `DUCKBOOST_WITH_XGBOOST=ON` | `XGBOOST_ROOT` | Link XGBoost C API train bridge |
| `DUCKBOOST_WITH_LIGHTGBM=ON` | `LIGHTGBM_ROOT` | Link LightGBM C API train bridge |
| `DUCKBOOST_WITH_CATBOOST=ON` | — | Compile-time capability flag only (no train C API) |
| `DUCKBOOST_NATIVE_STUB_ONLY=ON` | — | Compile `#ifdef` paths without linking vendor libs |

Example:

```bash
EXT_FLAGS='-DDUCKBOOST_WITH_XGBOOST=ON -DDUCKBOOST_WITH_LIGHTGBM=ON' make release
```

`EXT_FLAGS` is the extension-ci-tools makefile knob (passed into DuckDB's cmake).
Reconfigure after changing it (`rm -rf build/release` or delete `CMakeCache.txt`)
so cached `OFF` options are not reused.

```sql
SELECT * FROM duckboost_build_info();
SELECT * FROM duckboost_backends();
```

Native train tests (linked builds only):

```bash
export LD_LIBRARY_PATH="$HOME/.local/lib/python3.12/site-packages/xgboost/lib:$HOME/.local/lib/python3.12/site-packages/lightgbm/lib:${LD_LIBRARY_PATH}"
DUCKBOOST_NATIVE_TRAIN_TEST=1 make test T=test/sql/duckboost/native_train.test
```

## GitHub Pages (`site/`)

The root [AGENTS.md](AGENTS.md) is the public guide for **users** of duckboost.
CMake embeds it in `duckboost_agent_guide()`. Quarto publishes the same file at
`/duckboost/AGENTS.md` and runs its SQL examples when rendering `agents.qmd`.
Keep all SQL fences runnable in order in one in-memory session with duckboost
already available. Keep contributor instructions and local settings out of the guide.
Rebuild before rendering after edits. The optional
[agent plugin](https://github.com/JavOrraca/duckboost-plugin) normally uses the same release version as duckboost.
Check the two marketplace entries, plugin manifests, archives and release tag
together. Document any intentional version difference in the release notes.

The [Plugin page](site/plugin.qmd) offers individual ChatGPT skills and a
Cowork plugin ZIP. These are repackaged copies of the official plugin release.
When updating them, set `VERSION` and the release ZIP's SHA-256 in
`site/_helpers/plugin_downloads.py`. Run `python3 site/_helpers/plugin_downloads.py`,
update the version and links in `site/plugin.qmd`, and commit the matching
`site/downloads/` files. Use `--check` to compare them with the release or
`--archive PATH` to use a local copy. Edit skills in the plugin repository.
Each upload includes the CSV and attribution. The standalone tuning ZIP
also needs the export helper. Rendering the tuning and workflow guides
runs these packaged scripts against the local build and checks the
training data against the CSV in this checkout. Review any changed helper
scripts before packaging and rendering.

`.github/workflows/publish-docs.yml` builds DuckDB with duckboost, renders
`site/` from scratch with Quarto, and deploys to Pages on pushes to `main`.

```bash
make
python3 -m venv .venv-quarto
.venv-quarto/bin/pip install -r site/requirements.txt
QUARTO_PYTHON=$PWD/.venv-quarto/bin/python quarto render site
```

## Releases

Versions follow [semantic versioning](https://semver.org/). Git tags `vX.Y.Z`
are the source of truth. Use the numerical version alone to identify releases
in documentation, site captions and release titles. Publish a full release from
the tested commit after the site deploys.

Unreleased changes go under `## X.Y.Z (unreleased)` at the top of
[`CHANGELOG.md`](CHANGELOG.md). To cut a release:

1. In a PR, replace `(unreleased)` with the date, set `extension.version` in
   `docs/community_extensions_description.yml`, and merge after the release checks pass. Verify the deployed Pages changelog and a changed example.
2. Set `release_commit` to the tested full SHA on main and `release_notes_file` to the reviewed changelog entry with installation instructions. Tag and publish:

   ```bash
   git switch main && git pull
   git tag -a v0.2.1 "$release_commit" -m "duckboost 0.2.1"
   git push origin v0.2.1
   gh release create v0.2.1 --title "duckboost 0.2.1" --verify-tag --latest --notes-file "$release_notes_file"
   ```

3. Confirm:

   ```sql
   SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'duckboost';
   ```
