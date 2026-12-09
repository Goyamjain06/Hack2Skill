"""Manual connectivity check for the official NSE MCP servers.

Usage:  python scripts/check_nse_mcp.py INFY
Prints the available tools, a live quote with the parsed price, and recent corporate actions.
"""

from __future__ import annotations

import sys

from research_desk.data.nse_mcp import BHAVCOPY_URL, LIVE_URL, MCPHttpClient, extract_price


def main(symbol: str) -> None:
    """Query both NSE MCP servers for one symbol and print what comes back."""
    live = MCPHttpClient(LIVE_URL).connect()
    print("live tools:", sorted(live.tools))
    answer = live.call("cm_get_stock_quote", symbol)
    print(answer[:800])
    print("parsed price:", extract_price(answer))
    eod = MCPHttpClient(BHAVCOPY_URL).connect()
    print("bhavcopy tools:", sorted(eod.tools))
    print(eod.call("get_corporate_actions", symbol)[:800])


if __name__ == "__main__":
    main((sys.argv[1] if len(sys.argv) > 1 else "INFY").upper())
