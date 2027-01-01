"""MCP server (R5): AI agents query spending / estimate cost / check budgets.

Run:  python -m app.mcp_server        (requires: pip install "mcp[cli]")
The tool logic itself lives in app/tools.py and is unit-tested without MCP.
"""
from .tools import TOOLS


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit('MCP SDK not installed. Run: pip install "mcp[cli]"')
    server = FastMCP("llm-cost-tracker")
    for fn in TOOLS:
        server.tool()(fn)
    server.run()


if __name__ == "__main__":
    main()
