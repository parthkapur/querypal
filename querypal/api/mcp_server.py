"""MCP server (spec 10): one tool, ask_data(question). Same guarded path as the HTTP API."""
import os
import uuid

from querypal.api.app import AskFn, GENERIC_FAIL, safe_ask, user_for

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer


def create_mcp_server(ask_fn: AskFn, role: str = "content") -> MCPServer:
    server = MCPServer("querypal")
    user = user_for(role)
    session = uuid.uuid4().hex  # one MCP server process = one session

    @server.tool()
    def ask_data(question: str) -> str:
        """Ask a business question about EduTest data. Returns the answer table, the SQL and how the question was read."""
        r = safe_ask(ask_fn, question, user, session, lambda s: None)
        if r.status == "answer":
            table = "\n".join(" | ".join(map(str, row)) for row in [r.columns, *r.rows])
            return f"{table}\n\nSQL ({r.engine}):\n{r.sql}\n\nHow I read it: {r.interpretation}"
        if r.status == "clarify":
            return f"I need more detail: {r.reason or r.interpretation}"
        return f"I could not answer: {r.reason or GENERIC_FAIL}" + (f"\nFailed SQL:\n{r.sql}" if r.sql else "")

    return server


if __name__ == "__main__":
    from querypal.api.app import demo_ask  # ponytail: demo agent until the real one is wired in

    create_mcp_server(demo_ask, os.environ.get("QUERYPAL_MCP_ROLE", "content")).run()
