# MCP server

`receipt-mcp` exposes one tool, `extract_receipt(ocr_text)`, over stdio. It runs the same
local model as the HTTP API and returns:

```json
{
  "receipt": {"items": [{"name": "ICED LATTE", "quantity": "1", "price": "32,000"}], "total": "32,000"},
  "valid_json": true,
  "latency_ms": 1840
}
```

Model selection uses the same environment variables as the API (`EXTRACTOR_BACKEND`,
`MODEL_ID`, `ADAPTER_PATH`, `MAX_RETRIES`); a `.env` file in the project directory is read too.
The model loads on the first tool call, so the first call is slower.

## Cursor

Add to `~/.cursor/mcp.json` (or `.cursor/mcp.json` in a project):

```json
{
  "mcpServers": {
    "receipt-extractor": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/receipt-extractor-lora", "run", "receipt-mcp"],
      "env": {
        "ADAPTER_PATH": "adapters"
      }
    }
  }
}
```

## Claude Desktop

Add the same block to `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "receipt-extractor": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/receipt-extractor-lora", "run", "receipt-mcp"]
    }
  }
}
```

If `uv` is not on the GUI app's `PATH`, use its absolute path (`which uv`, e.g.
`/opt/homebrew/bin/uv`).

## Testing locally

```bash
npx @modelcontextprotocol/inspector uv --directory "$PWD" run receipt-mcp
```
