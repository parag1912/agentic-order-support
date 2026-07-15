"""
Thin entry point so you can run the MCP Inspector without -m syntax:

    mcp dev run_server.py

Or start the server directly:

    python run_server.py
"""

from mcp_server.server import mcp

if __name__ == "__main__":
    mcp.run()
