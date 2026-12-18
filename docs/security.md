# Security

- **Credential Protection**: API keys are resolved from environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`, `${ENV_VAR}` in custom HTTP headers) and never stored in `config.json` or dataset exports.
- **Log Redaction**: `RedactingFilter` and `redact_secrets()` strip Bearer tokens, provider keys (`sk-*`, `sk-or-*`, `nvapi-*`, `gsk_*`, `hf_*`, `AIza*`, `AQ.*`, Z.ai keys), and configured secrets from logs and SQLite `execution_logs`.
- **Path Safety**: `safe_resolve_path()` prevents directory traversal outside the configured output directory.
- **SSRF Protection**: `CustomHTTPProvider` validates URLs with `validate_http_url()` and blocks private/loopback/link-local addresses by default.
- **Safe Parsing**: Model outputs are parsed strictly with `json.loads()` and validated via Pydantic—never evaluated or executed as shell commands.
