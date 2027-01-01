"""MCP server (R5): AI agents query spending / estimate cost / check budgets.

Run:  python -m app.mcp_server        (requires: pip install "mcp[cli]")
The tool logic itself lives in app/tools.py and is unit-tested without MCP.

SECURITY: local stdio ONLY. Every tool call authenticates via
LLM_COST_TRACKER_MCP_API_KEY and enforces tenant/project/user
authorization (v0.7.0); missing/invalid credentials fail closed.
Never expose over a network transport.
"""
from .tools import TOOLS, McpAuthError, _principal


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit('MCP SDK not installed. Run: pip install "mcp[cli]"')
    try:
        _principal()  # fail closed at startup; re-checked per call
    except McpAuthError as e:
        raise SystemExit(f"MCP authentication failed: {e}")
    server = FastMCP("llm-cost-tracker")
    for fn in TOOLS:
        server.tool()(fn)
    server.run()


if __name__ == "__main__":
    main()
