"""显式订阅的公开数据。外部条目始终当文本，不跟随其中的链接。"""

import http.client
import ipaddress
import json
import re
import socket
import ssl
import stat
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree as ET

MAX_BYTES = 2 * 1024 * 1024
MAX_ITEMS = 500
IO_TIMEOUT = 8.0


class SourceError(ValueError):
    """仅使用固定文案，不把 URL 参数或异常正文记入错误状态。"""


def _public_ip(value: str) -> None:
    address = ipaddress.ip_address(value)
    if (
        not address.is_global
        or address.is_multicast
        or address.is_reserved
        or getattr(address, "ipv4_mapped", None) is not None
        or getattr(address, "sixtofour", None) is not None
        or getattr(address, "teredo", None) is not None
    ):
        raise SourceError("只允许公开地址")


def _checked_url(source: str) -> tuple[str, str]:
    """订阅和每次请求均检查目的地。主机不交给外部代理，响应不接受重定向。"""
    try:
        parts = urlsplit(source)
        host = parts.hostname or ""
        if (
            parts.scheme != "https"
            or parts.port not in (None, 443)
            or not host
            or parts.username is not None
            or parts.fragment
            or len(source) > 4096
            or not source.isascii()
            or not source.isprintable()
            or " " in source
            or "\\" in source
            or "%" in host
            or host.rstrip(".").endswith((".local", ".localhost", ".internal"))
        ):
            raise SourceError("只接受无凭据、无片段的公开 HTTPS 地址")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or "." not in host.rstrip("."):
                raise SourceError("主机名无效") from None
        else:
            _public_ip(str(address))
        target = urlunsplit(("", "", parts.path or "/", parts.query, ""))
        return host, target
    except SourceError:
        raise
    except ValueError:
        raise SourceError("订阅地址无效") from None


def _local(source: str) -> Path:
    if source.replace("\\", "/").startswith("//") or "\0" in source:
        raise SourceError("只允许本地订阅文件")
    path = Path(source).expanduser()
    if path.suffix.lower() not in {".json", ".xml", ".atom", ".rss"}:
        raise SourceError("请选择 JSON、XML、RSS 或 Atom 文件")
    if ":" in source[len(path.drive) :]:
        raise SourceError("不支持该订阅路径")
    for component in [*reversed(path.parents), path]:
        if component.is_symlink() or component.is_junction():
            raise SourceError("不接受通过符号链接或目录联接的订阅文件")
    if not path.is_file():
        raise SourceError("请指定普通订阅文件")
    return path.resolve(strict=True)


def normalize_source(source: str) -> str:
    source = source.strip()
    if "://" in source:
        _checked_url(source)
        return source
    return str(_local(source))


def _request(host: str, path: str, family: int, address: tuple) -> bytes:
    # 使用已验证的数字地址直连。TLS 的主机名验证、SNI 和 Host 仍绑定原订阅域名。
    context = ssl.create_default_context()
    conn = http.client.HTTPSConnection(host, timeout=IO_TIMEOUT, context=context)
    deadline = time.monotonic() + IO_TIMEOUT
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(IO_TIMEOUT)
        sock.connect(address)
        try:
            conn.sock = context.wrap_socket(sock, server_hostname=host)
            conn.request("GET", path, headers={"User-Agent": "EverMind/1.0", "Connection": "close"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise SourceError("订阅源没有返回成功响应，已禁止跳转")
                if response.getheader("Content-Encoding", "identity").lower() != "identity":
                    raise SourceError("不接收压缩内容")
                if response.length is not None and response.length > MAX_BYTES:
                    raise SourceError("订阅内容过大")
                buf = bytearray()
                while len(buf) <= MAX_BYTES:
                    if time.monotonic() >= deadline:
                        raise SourceError("获取超时")
                    chunk = response.read1(min(65536, MAX_BYTES + 1 - len(buf)))
                    if not chunk:
                        if response.length:
                            raise SourceError("订阅内容不完整")
                        return bytes(buf)
                    buf.extend(chunk)
                raise SourceError("订阅内容过大")
        finally:
            conn.close()


def read_source(source: str) -> bytes:
    if "://" not in source:
        path = _local(source)
        if str(path) != source or not stat.S_ISREG(path.stat().st_mode):
            raise SourceError("订阅文件路径已变化")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise SourceError("订阅内容过大")
        return raw
    host, path = _checked_url(source)
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses:
        raise SourceError("域名无法解析")
    for *_, address in addresses:
        _public_ip(address[0])
    # 单次刷新只尝试一个已核实地址，下一轮由调度器重试。
    family, _, _, _, address = addresses[0]
    return _request(host, path, family, address)


@dataclass(frozen=True)
class Entry:
    item_id: str
    title: str
    url: str
    summary: str
    published: str


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str):
        self.parts.append(data)


def _clean(value: object, limit: int) -> str:
    if not isinstance(value, str | int | float):
        return ""
    text = _Text()
    text.feed(str(value)[: limit * 4])
    text.close()
    # 过滤控制字符、方向覆盖符和 JSON 中可能出现的孤立代理码点，避免污染终端与存储。
    plain = "".join(ch if ch.isprintable() else " " for ch in "".join(text.parts))
    return " ".join(plain.split())[:limit]


def _link(value: object) -> str:
    if not isinstance(value, str) or len(value) > 4096 or not value.isprintable():
        return ""
    try:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
        ):
            return ""
        query = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=128)
        query = [(k, v) for k, v in query if not k.lower().startswith("utm_")]
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, urlencode(query), ""))
    except ValueError:
        return ""


def _entry(item: dict) -> Entry:
    title = _clean(item.get("title") or item.get("name"), 512)
    url = _link(item.get("url") or item.get("link") or item.get("html_url"))
    item_id = _clean(item.get("id") or item.get("guid"), 512)
    if not title:
        raise SourceError("订阅条目缺少标题")
    summary = _clean(
        item.get("summary")
        or item.get("description")
        or item.get("content_text")
        or item.get("content_html")
        or item.get("content")
        or item.get("body"),
        4096,
    )
    published = _clean(
        item.get("published")
        or item.get("updated")
        or item.get("date_published")
        or item.get("pubdate")
        or item.get("published_at")
        or item.get("date"),
        128,
    )
    return Entry(item_id, title, url, summary, published)


def _xml_rows(text: str) -> list[dict]:
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", text, re.I) or "\x00" in text:
        raise SourceError("订阅 XML 不允许文档类型及实体声明")
    root = ET.fromstring(text)
    if root.tag.split("}")[-1].lower() not in {"rss", "feed", "rdf"}:
        raise SourceError("仅接受 RSS 或 Atom")
    rows = []
    for elem in root.iter():
        if elem.tag.split("}")[-1].lower() not in {"entry", "item"}:
            continue
        if len(rows) == MAX_ITEMS:
            raise SourceError("订阅条目超出上限")
        row = {}
        for field in elem:
            name = field.tag.split("}")[-1].lower()
            if name == "link":
                if field.get("rel", "alternate") == "alternate":
                    row[name] = field.get("href") or field.text
            elif name in {
                "title",
                "summary",
                "description",
                "content",
                "published",
                "updated",
                "pubdate",
                "guid",
                "id",
            }:
                row[name] = "".join(field.itertext())
        rows.append(row)
    return rows


def parse(raw: bytes) -> list[Entry]:
    if len(raw) > MAX_BYTES:
        raise SourceError("订阅内容过大")
    try:
        text = raw.decode("utf-8-sig").strip()
        if text.startswith("<"):
            rows = _xml_rows(text)
        else:
            data = json.loads(text)
            rows = data.get("items", data.get("entries")) if isinstance(data, dict) else data
        if (
            not isinstance(rows, list)
            or len(rows) > MAX_ITEMS
            or any(not isinstance(r, dict) for r in rows)
        ):
            raise SourceError("需要最多 500 条订阅对象")
        return [_entry(item) for item in rows]
    except SourceError:
        raise
    except (ValueError, RecursionError, ET.ParseError, AssertionError, OverflowError):
        raise SourceError("无法解析订阅内容，请检查 UTF-8 和格式") from None
