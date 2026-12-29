"""内置只读文件工具：`read_file` 与 `list_directory`。

两个工具共享一个显式配置的授权根目录与路径安全检查；阻塞文件 I/O 放在
`asyncio.to_thread` 中执行，不阻塞事件循环。路径检查不是完整沙箱，不能隔离
恶意并发修改宿主文件系统的情况。
"""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evermind.tools.base import Tool, ToolError

__all__ = [
    "DEFAULT_MAX_DIRECTORY_ENTRIES",
    "DEFAULT_MAX_READ_BYTES",
    "create_filesystem_tools",
]

DEFAULT_MAX_READ_BYTES = 64 * 1024
DEFAULT_MAX_DIRECTORY_ENTRIES = 200

_SENSITIVE_DIR_NAMES = frozenset({".git", ".ssh", ".aws", ".gnupg"})
_SENSITIVE_NAME_PREFIXES = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519")
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")


# ===== 工具参数模型（公开；模型可见的参数 Schema 来源） =====


class ReadFileArgs(BaseModel):
    """read_file 的参数模型：只有相对授权根目录的路径。"""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        min_length=1,
        description="相对授权根目录的文件路径；禁止绝对路径与越界路径",
    )


class ListDirectoryArgs(BaseModel):
    """list_directory 的参数模型：相对目录路径，默认为根目录。"""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        default=".",
        min_length=1,
        description="相对授权根目录的目录路径；默认为根目录（.）",
    )


# ===== 工具工厂（公开入口）与真正的工具执行函数 =====


def create_filesystem_tools(
    allowed_root: str | os.PathLike[str],
    *,
    max_read_bytes: int = DEFAULT_MAX_READ_BYTES,
    max_directory_entries: int = DEFAULT_MAX_DIRECTORY_ENTRIES,
) -> list[Tool]:
    """创建绑定到 `allowed_root` 的只读文件工具 `[read_file, list_directory]`。

    根目录和限制通过闭包绑定到执行函数，模型只能传相对路径参数，无法修改配置。
    """
    root = _validate_root(allowed_root)
    _validate_positive_int("max_read_bytes", max_read_bytes)
    _validate_positive_int("max_directory_entries", max_directory_entries)

    # 真正的 read_file 工具执行函数：闭包绑定 root 与 max_read_bytes，
    # 把阻塞的文件读取放进线程池执行，避免卡住事件循环。
    async def read_file(args: ReadFileArgs) -> str:
        """read_file 工具的实际入口：在线程池中执行同步读取。"""
        return await asyncio.to_thread(_read_file_sync, root, args.path, max_read_bytes)

    # 真正的 list_directory 工具执行函数：闭包绑定 root 与 max_directory_entries。
    async def list_directory(args: ListDirectoryArgs) -> str:
        """list_directory 工具的实际入口：在线程池中执行同步目录列举。"""
        return await asyncio.to_thread(_list_directory_sync, root, args.path, max_directory_entries)

    return [
        Tool(
            name="read_file",
            description=(
                "读取授权根目录内普通文本文件的完整内容；"
                f"每次最多读取 {max_read_bytes} 字节，超出会截断并标注。"
                "path 必须是相对授权根目录的路径。"
            ),
            args_model=ReadFileArgs,
            execute=read_file,
        ),
        Tool(
            name="list_directory",
            description=(
                "列出授权根目录内某目录的直接子项（不递归）；"
                f"最多返回 {max_directory_entries} 项，超出会截断并标注。"
                "path 必须是相对授权根目录的路径，默认根目录。"
            ),
            args_model=ListDirectoryArgs,
            execute=list_directory,
        ),
    ]


# ===== 私有辅助函数（仅本模块内部使用，均以下划线开头） =====


def _validate_root(allowed_root: str | os.PathLike[str]) -> Path:
    """校验授权根目录：解析为绝对真实路径，必须存在且是目录，否则抛 ValueError。"""
    try:
        root = Path(allowed_root).resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"授权根目录不存在：{allowed_root!s}") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"授权根目录无效：{allowed_root!s}") from exc
    if not root.is_dir():
        raise ValueError(f"授权根目录必须是目录：{allowed_root!s}")
    return root


def _validate_positive_int(name: str, value: int) -> None:
    """校验上限参数是正整数（bool 不算），否则抛 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数")


def _is_sensitive(relative_path: Path) -> bool:
    """判断路径中是否包含内置基线拒绝的敏感文件/目录名（大小写不敏感）。"""
    for part in relative_path.parts:
        name = part.lower()
        if name in _SENSITIVE_DIR_NAMES:
            return True
        if name == ".env" or name.startswith(".env."):
            return True
        if name.startswith(_SENSITIVE_NAME_PREFIXES):
            return True
        if name.endswith(_SENSITIVE_SUFFIXES):
            return True
    return False


def _resolve_allowed_path(root: Path, relative_path: str) -> Path:
    """把用户路径解析为根目录内的真实路径；越界、符号链接逃逸或敏感路径抛 ToolError。"""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ToolError("路径不能为空")
    if "\x00" in relative_path:
        raise ToolError("路径包含非法字符")

    raw = Path(relative_path)
    if raw.is_absolute() or raw.drive or raw.root:
        raise ToolError(f"不允许使用绝对路径：{relative_path}")

    try:
        resolved = (root / raw).resolve(strict=True)
    except FileNotFoundError as exc:
        raise ToolError(f"路径不存在：{relative_path}") from exc
    except (OSError, RuntimeError) as exc:
        raise ToolError(f"无法解析路径：{relative_path}") from exc

    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ToolError(f"路径超出授权根目录：{relative_path}") from exc

    if _is_sensitive(raw) or _is_sensitive(relative):
        raise ToolError(f"不允许访问敏感文件或目录：{relative_path}")
    return resolved


def _read_file_sync(root: Path, relative_path: str, max_bytes: int) -> str:
    """同步读取文件（由 asyncio.to_thread 调用）。

    流程：路径安全检查 → 确认普通文件 → 按上限读取字节 → UTF-8 解码，
    超出上限时截断并附加明确标记。
    """
    resolved = _resolve_allowed_path(root, relative_path)
    try:
        info = resolved.stat()
    except OSError as exc:
        raise ToolError(f"无法读取文件信息：{relative_path}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ToolError(f"不是普通文件：{relative_path}")

    try:
        with resolved.open("rb") as file:
            data = file.read(max_bytes + 1)
    except OSError as exc:
        raise ToolError(f"读取文件失败：{relative_path}") from exc

    truncated = len(data) > max_bytes
    if truncated:
        data = data[:max_bytes]
    text = _decode_utf8(data, truncated=truncated, relative_path=relative_path)
    if truncated:
        return f"{text}\n\n[已截断：仅读取前 {max_bytes} 字节，文件内容未完整显示]"
    return text


def _decode_utf8(data: bytes, *, truncated: bool, relative_path: str) -> str:
    """把字节解码为 UTF-8 文本。

    截断可能把多字节字符切成两半，此时最多回退 3 个字节重试；
    仍无法解码则抛 ToolError，说明不是有效 UTF-8 文本。
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        if truncated:
            # 截断可能把多字节字符切成两半：最多回退 3 个字节再试一次。
            for dropped in range(1, 4):
                if dropped > len(data):
                    break
                try:
                    return data[:-dropped].decode("utf-8")
                except UnicodeDecodeError:
                    continue
        raise ToolError(f"文件不是有效的 UTF-8 文本：{relative_path}") from exc


def _list_directory_sync(root: Path, relative_path: str, max_entries: int) -> str:
    """同步列举目录（由 asyncio.to_thread 调用）。

    返回按名称排序的直接子项文本；跳过敏感条目，超过上限时截断并标注。
    """
    resolved = _resolve_allowed_path(root, relative_path)
    if not resolved.is_dir():
        raise ToolError(f"不是目录：{relative_path}")

    raw_entries: list[tuple[str, str, int | None]] = []
    try:
        with os.scandir(resolved) as iterator:
            for entry in iterator:
                try:
                    if entry.is_symlink():
                        kind = "symlink"
                    elif entry.is_dir(follow_symlinks=False):
                        kind = "dir"
                    elif entry.is_file(follow_symlinks=False):
                        kind = "file"
                    else:
                        kind = "other"
                    size = entry.stat(follow_symlinks=False).st_size if kind == "file" else None
                except OSError:
                    kind = "unreadable"
                    size = None
                raw_entries.append((entry.name, kind, size))
    except OSError as exc:
        raise ToolError(f"无法列举目录：{relative_path}") from exc

    raw_entries.sort(key=lambda item: (item[0].lower(), item[0]))

    lines: list[str] = []
    skipped_sensitive = False
    truncated = False
    for name, kind, size in raw_entries:
        if _is_sensitive(Path(name)):
            skipped_sensitive = True
            continue
        if len(lines) >= max_entries:
            truncated = True
            break
        if kind == "dir":
            lines.append(f"{name}/")
        elif kind == "file":
            lines.append(f"{name} ({size} bytes)")
        else:
            lines.append(f"{name} ({kind})")

    body = "\n".join(lines) if lines else "（空目录）"
    notes: list[str] = []
    if skipped_sensitive:
        notes.append("已忽略敏感条目")
    if truncated:
        notes.append(f"已截断：仅显示前 {max_entries} 项")
    if notes:
        body = f"{body}\n\n[{'；'.join(notes)}]"
    return body
