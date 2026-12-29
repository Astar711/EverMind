"""Exercise the bundled CLI over stdio without any external model or user data."""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from evermind.desk import Desk


async def test_cli_stdio_scoped_version_and_revocation(tmp_path):
    path = tmp_path / "local.db"
    note = tmp_path / "approved.md"
    other = tmp_path / "private.md"
    note.write_text("SDK 版本 1.5", encoding="utf-8")
    other.write_text("SDK confidential", encoding="utf-8")
    with Desk(path) as d:
        [source] = d.kb.import_path(note)
        d.kb.import_path(other)
        sid = source["source_id"]
        server = StdioServerParameters(
            command=sys.executable,
            args=["-B", "-X", "utf8", "-m", "evermind", "--db", str(path), "mcp", sid, "--yes"],
        )

        async with (
            asyncio.timeout(40),
            stdio_client(server) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            assert [t.name for t in (await client.list_tools()).tools] == ["search_notes"]
            response = await client.call_tool("search_notes", {"query": "SDK"})
            assert not response.isError and "1.5" in str(response.content)
            assert "confidential" not in str(response.content)
            assert "approved.md" not in str(response.content)
            note.write_text("SDK 版本 2.0", encoding="utf-8")
            d.kb.import_path(note)
            changed = await client.call_tool("search_notes", {"query": "SDK"})
            assert changed.isError and "2.0" not in str(changed.content)
            d.kb.remove(sid)
            removed = await client.call_tool("search_notes", {"query": "SDK"})
            assert removed.isError and "1.5" not in str(removed.content)
