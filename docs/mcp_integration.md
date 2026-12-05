# MCP Integration

DistillKit provides a stdio MCP server (`distillkit-mcp` or `distillkit mcp`) built with the official Python MCP SDK.

## Claude Code / Cursor Configuration

```json
{
  "mcpServers": {
    "distillkit": {
      "command": "/path/to/DistillKit/.venv/bin/distillkit-mcp",
      "env": {
        "OLLAMA_HOST": "http://localhost:11434"
      }
    }
  }
}
```

On Windows, use `C:\\path\\to\\DistillKit\\.venv\\Scripts\\distillkit-mcp.exe`.
