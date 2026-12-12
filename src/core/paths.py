"""Single source of truth for the data and external trees (plan08 infra).

`DENTATE_DATA_ROOT` / `DENTATE_EXTERNAL_ROOT` (absolute, existing directories) relocate the `data/` and `external/`
trees, so code running from a git worktree (which has no `data/` or `external/`) can READ the main checkout's data
without links. With the variables unset every helper reproduces today's behaviour exactly.

Everything resolves at call time (functions), so tests can monkeypatch the environment. Module attributes
`DATA_ROOT` / `EXTERNAL_ROOT` are computed on access for the same reason.

READ-ONLY ENFORCEMENT: when either root variable is set, nothing may write under that root unless
`DENTATE_DATA_WRITE=1`. Writers call `guard_write(path)` (raises `DataRootReadOnlyError`); persistent SQLite caches open
the file read-only (`open_cache_readonly`) and skip puts with one warning. Unset variables: no guard, today's behaviour.

Two flavours, to keep the unset case byte-identical to the code they replaced:
  data_path / external_path : absolute, anchored at REPO_ROOT (replaces `ROOT / "data" / ...`).
  data_rel  / external_rel  : unset -> the cwd-relative `Path("data", ...)` (replaces the string `"data/..."`
                              defaults, which hash/log as relative strings); set -> absolute under the root.
`data/splits/` is tracked in git and has no special case: unset it is `REPO_ROOT/data/splits` (the code checkout's
copy); with DENTATE_DATA_ROOT set it is `DATA_ROOT/splits`.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_DATA = "DENTATE_DATA_ROOT"
ENV_EXTERNAL = "DENTATE_EXTERNAL_ROOT"
ENV_WRITE = "DENTATE_DATA_WRITE"
_log = logging.getLogger("dentate.paths")
_warned: set[str] = set()


def _env_root(var: str) -> Path | None:
    raw = os.environ.get(var)
    if raw is None or raw.strip() == "":
        return None
    p = Path(raw)
    if not p.is_absolute():
        raise ValueError(f"{var} must be an absolute path, got {raw!r}")
    if not p.is_dir():
        raise FileNotFoundError(f"{var} points to a directory that does not exist: {raw!r}")
    return p


def data_root() -> Path:
    return _env_root(ENV_DATA) or (REPO_ROOT / "data")


def external_root() -> Path:
    return _env_root(ENV_EXTERNAL) or (REPO_ROOT / "external")


def data_path(*parts: str | os.PathLike) -> Path:
    return data_root().joinpath(*parts)


def external_path(*parts: str | os.PathLike) -> Path:
    return external_root().joinpath(*parts)


def data_rel(*parts: str | os.PathLike) -> Path:
    r = _env_root(ENV_DATA)
    return r.joinpath(*parts) if r else Path("data", *parts)


def external_rel(*parts: str | os.PathLike) -> Path:
    r = _env_root(ENV_EXTERNAL)
    return r.joinpath(*parts) if r else Path("external", *parts)


def resolve_repo_rel(rel: str | os.PathLike) -> Path:
    """Resolve a repo-relative path recorded in provenance ("data/..." / "external/..."): those two trees follow the
    env roots, anything else (and absolute paths) stays `REPO_ROOT / rel`. Unset: exactly `REPO_ROOT / rel`."""
    p = Path(rel)
    if p.is_absolute():
        return p
    if p.parts[:1] == ("data",):
        return data_path(*p.parts[1:])
    if p.parts[:1] == ("external",):
        return external_path(*p.parts[1:])
    return REPO_ROOT / p


def repo_rel(path: str | os.PathLike, repo_root: str | os.PathLike = REPO_ROOT) -> str:
    """Posix path of `path` relative to `repo_root` for provenance. A file that lives under an env-set root is
    recorded by its logical name ("data/..." / "external/...") so provenance is identical to an in-repo run."""
    p = Path(path)
    try:
        return p.relative_to(repo_root).as_posix()
    except ValueError:
        for name, root in (("data", _env_root(ENV_DATA)), ("external", _env_root(ENV_EXTERNAL))):
            if root is not None:
                try:
                    return (Path(name) / p.relative_to(root)).as_posix()
                except ValueError:
                    pass
        raise


def __getattr__(name: str) -> Path:
    if name == "DATA_ROOT":
        return data_root()
    if name == "EXTERNAL_ROOT":
        return external_root()
    raise AttributeError(name)


class DataRootReadOnlyError(PermissionError):
    """A write under an env-set data/external root was attempted without DENTATE_DATA_WRITE=1."""


def guarded_root(path: str | os.PathLike) -> tuple[str, Path] | None:
    """(variable, root) when `path` resolves under an env-set root and writing is not enabled, else None."""
    if os.environ.get(ENV_WRITE) == "1":
        return None
    try:
        target = Path(path).resolve()
    except OSError:
        return None
    for var in (ENV_DATA, ENV_EXTERNAL):
        root = _env_root(var)
        if root is not None:
            rr = root.resolve()
            if target == rr or rr in target.parents:
                return var, rr
    return None


def is_guarded(path: str | os.PathLike) -> bool:
    return guarded_root(path) is not None


def guard_write(path: str | os.PathLike) -> None:
    """Raise DataRootReadOnlyError if `path` is under an env-set root (and DENTATE_DATA_WRITE != "1")."""
    g = guarded_root(path)
    if g is not None:
        raise DataRootReadOnlyError(
            f"refusing to write {path}: it is under {g[0]}={g[1]} which is read-only from this process "
            f"(set {ENV_WRITE}=1 to allow, or write elsewhere)"
        )


def warn_once(key: str, msg: str) -> None:
    if key not in _warned:
        _warned.add(key)
        _log.warning(msg)


def open_cache_readonly(path: str | os.PathLike, ddl: str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Read-only connection to an existing cache file under a guarded root; if the file does not exist, an in-memory
    database with the schema (reads miss, puts never reach the disk). Writes on the read-only handle raise
    sqlite3.OperationalError, which callers turn into a skip via `readonly_write_skipped`."""
    p = Path(path)
    if p.exists():
        return sqlite3.connect(f"file:{p.resolve().as_posix()}?mode=ro", uri=True, check_same_thread=check_same_thread)
    conn = sqlite3.connect(":memory:", check_same_thread=check_same_thread)
    conn.execute(ddl)
    return conn


def readonly_write_skipped(exc: BaseException, what: str) -> bool:
    """True (after one warning) when `exc` is SQLite's read-only-database error: the caller skips the write."""
    if isinstance(exc, sqlite3.OperationalError) and "readonly" in str(exc).lower().replace("-", "").replace(" ", ""):
        warn_once(what, f"{what}: data root is read-only (DENTATE_DATA_ROOT set); cache writes are skipped")
        return True
    return False
