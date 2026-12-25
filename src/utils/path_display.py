"""Portable path formatting for console, log, and metadata output."""

from __future__ import annotations

from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
import re
import sys
import traceback
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[2]

_WINDOWS_ABSOLUTE_PATH = re.compile(
    r"(?i)(?<![A-Za-z0-9_.])([A-Z]:[\\/][^\r\n;,:\"'<>|]+)"
)
_POSIX_ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.:/])(/[^\r\n;,:\"'<>|]+)"
)


def _pure_path(value: str | PurePath) -> PurePath:
    """Create a lexical path without consulting the host filesystem."""
    if isinstance(value, PureWindowsPath):
        return value
    if isinstance(value, PurePosixPath):
        return value

    raw = str(value)
    if re.match(r"(?i)^[A-Z]:[\\/]", raw) or "\\" in raw:
        return PureWindowsPath(raw)
    return PurePosixPath(raw)


def _parts_equal(left: str, right: str, *, windows: bool) -> bool:
    if windows:
        return left.casefold() == right.casefold()
    return left == right


def display_path(
    path: str | PurePath,
    project_root: str | PurePath = PROJECT_ROOT,
) -> str:
    """Return a POSIX-style path relative to the project root for display."""
    target = _pure_path(path)
    root = _pure_path(project_root)
    windows = isinstance(target, PureWindowsPath)

    if isinstance(root, PureWindowsPath) != windows:
        return target.name or "."
    if target.is_absolute() != root.is_absolute():
        return target.as_posix()
    if not target.is_absolute():
        return target.as_posix()
    if not _parts_equal(target.anchor, root.anchor, windows=windows):
        return target.name or "."

    target_parts = target.parts[1:]
    root_parts = root.parts[1:]
    common = 0
    for target_part, root_part in zip(target_parts, root_parts):
        if not _parts_equal(target_part, root_part, windows=windows):
            break
        common += 1

    if common != len(root_parts) and common < 2:
        return target.name or "."

    relative_parts = ("..",) * (len(root_parts) - common) + target_parts[common:]
    return PurePosixPath(*relative_parts).as_posix() if relative_parts else "."


def sanitize_text(
    text: object,
    project_root: str | PurePath = PROJECT_ROOT,
) -> str:
    """Replace absolute paths embedded in free-form output with safe displays."""
    sanitized = str(text)
    sanitized = _WINDOWS_ABSOLUTE_PATH.sub(
        lambda match: display_path(PureWindowsPath(match.group(1)), project_root),
        sanitized,
    )
    sanitized = _POSIX_ABSOLUTE_PATH.sub(
        lambda match: display_path(PurePosixPath(match.group(1)), project_root),
        sanitized,
    )
    return sanitized.replace("\\", "/")


def format_warning(
    message,
    category,
    filename,
    lineno,
    line=None,
    project_root: str | PurePath = PROJECT_ROOT,
) -> str:
    """Format a warning without exposing an absolute source path."""
    rendered = (
        f"{display_path(filename, project_root)}:{lineno}: "
        f"{category.__name__}: {message}\n"
    )
    if line:
        rendered += f"  {line.strip()}\n"
    return sanitize_text(rendered, project_root)


def format_exception(
    exc_type,
    exc_value,
    exc_traceback,
    project_root: str | PurePath = PROJECT_ROOT,
) -> str:
    """Format an exception traceback with sanitized source paths."""
    rendered = "".join(
        traceback.format_exception(exc_type, exc_value, exc_traceback)
    )
    return sanitize_text(rendered, project_root)


def install_relative_diagnostics(
    project_root: str | PurePath = PROJECT_ROOT,
) -> None:
    """Use project-relative paths for warnings and uncaught exceptions."""
    warnings.formatwarning = lambda message, category, filename, lineno, line=None: (
        format_warning(
            message,
            category,
            filename,
            lineno,
            line,
            project_root,
        )
    )

    def relative_excepthook(exc_type, exc_value, exc_traceback):
        sys.stderr.write(
            format_exception(exc_type, exc_value, exc_traceback, project_root)
        )

    sys.excepthook = relative_excepthook
