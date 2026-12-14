"""AxonFlow-Agent: Companion AI research agent skill and downstream playbooks for AxonFlow."""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from pathlib import Path

__version__ = "2.0.8"

SKILL_TARGET_SUBPATHS: dict[str, tuple[str, Path]] = {
    "antigravity": ("home", Path(".agents/skills/axonflow-agent")),
    "claude": ("home", Path(".claude/skills/axonflow-agent")),
    "codex": ("home", Path(".codex/skills/axonflow-agent")),
    "cursor": ("cwd", Path(".cursor/skills/axonflow-agent")),
}


def bundled_skill_dir() -> Path:
    """Return the path to the packaged self-contained Agent Skill directory."""
    skill_dir = Path(__file__).resolve().parent / "skill_data"
    if not (skill_dir / "SKILL.md").is_file():
        raise FileNotFoundError(
            f"Bundled skill_data directory is incomplete or missing SKILL.md: {skill_dir}"
        )
    return skill_dir


def resolve_skill_destination(
    *,
    target: str = "antigravity",
    dest: str | Path | None = None,
) -> Path:
    """Resolve the destination path for installing the AxonFlow-Agent skill."""
    if dest is not None:
        return Path(dest).expanduser()
    key = str(target).strip().lower()
    if key not in SKILL_TARGET_SUBPATHS:
        supported = ", ".join(sorted(SKILL_TARGET_SUBPATHS))
        raise ValueError(f"Unsupported skill target {target!r}; expected one of: {supported}")
    anchor_kind, rel_path = SKILL_TARGET_SUBPATHS[key]
    base = Path.home() if anchor_kind == "home" else Path.cwd()
    return base / rel_path


def install_skill(
    *,
    target: str = "antigravity",
    dest: str | Path | None = None,
    force: bool = True,
) -> Path:
    """Install the bundled AxonFlow-Agent skill directory for an AI coding/research client."""
    src_dir = bundled_skill_dir().resolve()
    raw_dest = resolve_skill_destination(target=target, dest=dest)
    tmp_root = Path(tempfile.gettempdir())
    home_root = Path.home()
    cwd_root = Path.cwd()
    os_base_ancestors = {
        Path("/"),
        Path("/tmp"),
        Path("/var"),
        tmp_root,
        *tmp_root.parents,
        home_root,
        *home_root.parents,
        cwd_root,
        *cwd_root.parents,
    }
    for component in (raw_dest, *raw_dest.parents):
        if component in os_base_ancestors:
            continue
        if component.is_symlink():
            raise ValueError(f"Refusing to install skill through symlink path: {component}")
    dest_resolved = raw_dest.resolve()
    home_resolved = home_root.resolve()
    cwd_resolved = cwd_root.resolve()
    tmp_resolved = tmp_root.resolve()
    forbidden = {Path("/").resolve(), home_resolved, cwd_resolved, tmp_resolved, src_dir}
    if (
        dest_resolved == dest_resolved.parent
        or dest_resolved in forbidden
        or home_resolved.is_relative_to(dest_resolved)
        or cwd_resolved.is_relative_to(dest_resolved)
        or tmp_resolved.is_relative_to(dest_resolved)
        or src_dir.is_relative_to(dest_resolved)
        or dest_resolved.is_relative_to(src_dir)
    ):
        raise ValueError(f"Refusing to install skill into unsafe destination: {dest_resolved}")
    if dest_resolved.exists():
        if not force:
            raise FileExistsError(
                f"Skill destination {dest_resolved} already exists; pass force=True / --force to overwrite."
            )
        if not dest_resolved.is_dir():
            raise ValueError(
                f"Skill destination exists and is not a directory: {dest_resolved}"
            )
        for dirpath, dirnames, filenames in os.walk(dest_resolved, followlinks=False):
            dp = Path(dirpath)
            for entry_name in (*dirnames, *filenames):
                entry = dp / entry_name
                if entry.is_symlink():
                    raise ValueError(
                        f"Refusing to overwrite skill destination containing symlink: {entry}"
                    )
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{dest_resolved.name}.staging_",
            dir=str(dest_resolved.parent),
        )
    )
    try:
        shutil.copytree(
            src_dir,
            stage_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.py[cod]", ".DS_Store"),
        )
        pkg_playbooks_dir = Path(__file__).resolve().parent / "playbooks"
        stage_playbooks_dir = stage_dir / "playbooks"
        stage_playbooks_dir.mkdir(parents=True, exist_ok=True)
        for pb_name in (
            "sni_ketamine_rescue_screen.py",
            "sliding_window_pkpd.py",
            "spatial_distance_coupling.py",
            "unified_cohort_comparison.py",
            "publication_figure_atlas.py",
        ):
            pb_src = pkg_playbooks_dir / pb_name
            if pb_src.is_file():
                shutil.copy2(pb_src, stage_playbooks_dir / pb_name)
        if not dest_resolved.exists():
            shutil.move(str(stage_dir), str(dest_resolved))
        else:
            backup_dir = (
                dest_resolved.parent / f".{dest_resolved.name}.backup_{uuid.uuid4().hex[:10]}"
            )
            shutil.move(str(dest_resolved), str(backup_dir))
            try:
                shutil.move(str(stage_dir), str(dest_resolved))
            except BaseException:
                if dest_resolved.exists() and backup_dir.exists():
                    shutil.rmtree(dest_resolved, ignore_errors=True)
                if backup_dir.exists():
                    shutil.move(str(backup_dir), str(dest_resolved))
                raise
            else:
                shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return dest_resolved


__all__ = [
    "SKILL_TARGET_SUBPATHS",
    "__version__",
    "bundled_skill_dir",
    "install_skill",
    "resolve_skill_destination",
]
