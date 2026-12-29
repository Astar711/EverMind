"""Local source snapshots. Parse the entire batch before replacing any live index."""

import io
import json
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

MAX_FILE_BYTES = 16 * 1024**2
MAX_BATCH_BYTES = 64 * 1024**2
MAX_CHUNKS = 30_000
MAX_TEXT = 8_000_000
WINDOW = 1100
_SKIP = {"node_modules", "__pycache__", "venv", "dist", "build", "secrets", "credentials"}
_JSON = {"conversations.json", "messages.json", "chat.json"}
_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class Segment:
    locator: str
    day: str
    text: str
    role: str = "author"


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    kind: str
    segments: list[Segment]


def _excluded(path: Path) -> bool:
    name = path.name.casefold()
    return (
        name.startswith((".", "id_rsa", "id_ed25519", "credentials.", "secrets."))
        or name in _SKIP
        or path.is_symlink()
        or path.is_junction()
    )


def _authorized(path: Path) -> Path:
    path = path.expanduser()
    if str(path).startswith(("\\\\", "//")) or ".." in path.parts:
        raise ValueError("请选择明确的本地路径")
    path = path.absolute()
    if any(_excluded(part) for part in (*reversed(path.parents), path) if part.name):
        raise ValueError("不允许导入隐藏、敏感或链接路径")
    return path.resolve(strict=True)


def discover(path: Path) -> tuple[Path, list[Path]]:
    root = _authorized(path)
    if root.is_file():
        if root.suffix.casefold() not in _SUFFIXES | {".json"}:
            raise ValueError("仅支持 Markdown、TXT、PDF 与聊天 JSON")
        paths = [root]
    elif root.is_dir():
        if root.parent == root or root == Path.home().resolve():
            raise ValueError("请只授权具体的资料目录")
        paths = []
        for directory, dirs, files in root.walk(on_error=_raise):
            dirs[:] = sorted(d for d in dirs if not _excluded(directory / d))
            for name in sorted(files):
                file = directory / name
                suffix = file.suffix.casefold()
                if (
                    suffix in _SUFFIXES
                    or name.casefold() in _JSON
                    or name.casefold().endswith(".chat.json")
                ) and not _excluded(file):
                    paths.append(file)
                    if len(paths) > 1000:
                        raise ValueError("一次最多导入 1000 个文件，请拆分目录")
    else:
        raise ValueError("请选择普通文件或目录")
    if sum(file.stat().st_size for file in paths) > MAX_BATCH_BYTES:
        raise ValueError("单批超过 64 MiB，请拆分导入")
    return root, paths


def _raise(error: OSError) -> None:
    raise error


def _split(text: str, locator: str, day: str, role: str = "author") -> Iterator[Segment]:
    if "\0" in text:
        raise ValueError("拒绝包含空字节的文本")
    for offset in range(0, len(text), WINDOW):
        piece = text[offset : offset + WINDOW]
        if not piece.strip():
            continue
        suffix = f" · 字符 {offset + 1}–{offset + len(piece)}" if len(text) > WINDOW else ""
        yield Segment(locator + suffix, day, piece, role)


def _paragraphs(text: str, day: str, page: str = "") -> Iterator[Segment]:
    first = 1
    parts: list[str] = []
    for number, line in enumerate(text.splitlines() + [""], 1):
        if parts and (not line.strip() or line.startswith("#")):
            yield from _split("\n".join(parts), f"{page}行 {first}–{number - 1}", day)
            parts = []
        if line.strip():
            if not parts:
                first = number
            parts.append(line)


def _pdf(data: bytes, day: str) -> Iterator[Segment]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 500:
            raise ValueError("不支持加密或超过 500 页的 PDF")
        for i, page in enumerate(reader.pages, 1):
            yield from _paragraphs(page.extract_text(), day, f"第 {i} 页 · ")
    except PyPdfError as error:
        raise ValueError("PDF 无法解析") from error


def _message_day(message: dict, fallback: str) -> str:
    for key in ("day", "timestamp", "create_time", "created_at", "date"):
        value = message.get(key)
        if value:
            if isinstance(value, (float, int)):
                if abs(value) > 10**11:
                    value /= 1000
                return datetime.fromtimestamp(value).date().isoformat()
            parsed = datetime.fromisoformat(str(value))
            if parsed.tzinfo:
                parsed = parsed.astimezone()
            return parsed.date().isoformat()
    return fallback


def _messages(item: dict) -> list:
    # ChatGPT exports may contain alternative replies. Follow the selected branch only.
    mapping = item.get("mapping")
    if isinstance(mapping, dict):
        cursor = item.get("current_node")
        if not cursor:
            raise ValueError("缺少聊天当前分支")
        chain = []
        visited = set()
        while cursor:
            if cursor in visited or cursor not in mapping:
                raise ValueError("聊天分支缺失或循环")
            visited.add(cursor)
            node = mapping[cursor]
            if node.get("message"):
                chain.append(node["message"])
            cursor = node.get("parent")
        return chain[::-1]
    messages = item.get("messages", item.get("chat_messages"))
    if not isinstance(messages, list):
        raise ValueError("聊天记录应包含 messages 数组")
    return messages


def _chat(payload: dict | list, fallback: str, override: str | None) -> Iterator[Segment]:
    items = payload.get("conversations", [payload]) if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
        raise ValueError("聊天记录应是对象或非空列表")
    if "role" in items[0] or "sender" in items[0]:
        items = [{"messages": items}]
    for i, conversation in enumerate(items, 1):
        for j, message in enumerate(_messages(conversation), 1):
            if not isinstance(message, dict):
                raise ValueError("无效聊天消息")
            author = message.get("author") or {}
            role = message.get("role") or message.get("sender") or author.get("role")
            role = {"human": "user", "ai": "assistant", "model": "assistant"}.get(role, role)
            if role not in {"user", "assistant", "system", "tool"}:
                raise ValueError("聊天角色无法识别")
            text = message.get("content") or message.get("text")
            if isinstance(text, dict):
                text = text.get("parts", text.get("text"))
            if isinstance(text, list):
                text = "\n".join(
                    p if isinstance(p, str) else str(p.get("text", ""))
                    for p in text
                    if isinstance(p, (str, dict))
                )
            if isinstance(text, str) and text.strip():
                yield from _split(
                    text, f"对话 {i} · 消息 {j}", override or _message_day(message, fallback), role
                )


def _collect(pieces: Iterator[Segment]) -> list[Segment]:
    segments = []
    size = 0
    for piece in pieces:
        size += len(piece.text)
        if len(segments) >= MAX_CHUNKS or size > MAX_TEXT:
            raise ValueError("文本超限，请拆分来源")
        segments.append(piece)
    return segments


def read_document(file: Path, day: str | None) -> Document:
    file = _authorized(file)
    if not file.is_file() or file.stat().st_nlink > 1:
        raise ValueError("不支持非常规文件或多重硬链接")
    with file.open("rb") as handle:
        data = handle.read(MAX_FILE_BYTES + 1)
        stat = os.fstat(handle.fileno())
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("单个文件超过 16 MiB")
    fallback = day or datetime.fromtimestamp(stat.st_mtime).date().isoformat()
    suffix = file.suffix.casefold()
    if suffix == ".pdf":
        segments = _collect(_pdf(data, fallback))
        if not segments:
            raise ValueError("没有可提取文本，请先对扫描件进行 OCR")
        kind = "pdf"
    elif suffix == ".json":
        try:
            segments = _collect(_chat(json.loads(data.decode("utf-8-sig")), fallback, day))
        except (
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
            RecursionError,
            OSError,
            OverflowError,
        ) as error:
            raise ValueError("聊天导出格式或日期无效") from error
        if not segments:
            raise ValueError("没有可用的聊天文本")
        kind = "chat"
    else:
        segments = _collect(_paragraphs(data.decode("utf-8-sig"), fallback))
        kind = "note"
    return Document(os.path.normcase(str(file)), file.name, kind, segments)


def chat_document(name: str, messages: list[dict], day: str | None) -> Document:
    if not name.strip() or len(name) > 200 or "\0" in name:
        raise ValueError("会话名不能为空且最多 200 个字符")
    pieces = _collect(_chat(messages, date.today().isoformat(), day))
    if not pieces:
        raise ValueError("没有可用的聊天文本")
    return Document(f"session:{name}", name, "chat", pieces)


def git_document(repo: Path, limit: int) -> Document:
    root = _authorized(repo)
    git_dir = root / ".git"
    if (
        not git_dir.is_dir()
        or git_dir.is_symlink()
        or git_dir.is_junction()
        or not 1 <= limit <= 1000
    ):
        raise ValueError("需要明确的本地 Git 仓库根目录，提交数为 1 到 1000")
    # Read only commit metadata, never the working tree or diffs. No optional fetches.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(
        GIT_ALLOW_PROTOCOL="",
        GIT_NO_LAZY_FETCH="1",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
    )
    command = [
        "git",
        "--no-pager",
        "--no-optional-locks",
        "-C",
        str(root),
        "log",
        "--no-show-signature",
        "--no-notes",
        f"-n{limit}",
        "--format=%H%x00%cs%x00%<(500,trunc)%s",
    ]
    try:
        log = subprocess.run(command, capture_output=True, timeout=20, env=env, check=True)
    except (subprocess.SubprocessError, OSError) as error:
        raise ValueError("无法读取本地提交记录") from error
    segments = []
    for line in log.stdout.decode("utf-8", errors="replace").split("\n"):
        if line:
            oid, day, message = line.split("\0", 2)
            if re.fullmatch(r"[a-f0-9]{40,64}", oid):
                segments.append(Segment("commit " + oid, day, message.strip()))
    return Document("git:" + os.path.normcase(str(root)), root.name, "git", segments)
