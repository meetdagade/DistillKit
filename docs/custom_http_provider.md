# Custom HTTP Provider

Use `custom_http` to connect any REST JSON API. See [examples/custom_http_provider.json](../examples/custom_http_provider.json).

- **Headers**: Support `${ENV_VAR}` placeholders so secrets stay in environment variables.
- **Request Mapping**: Supports `{{prompt}}`, `{{messages}}`, `{{temperature}}`, `{{max_tokens}}`, and `{{model}}`.
- **Response Mapping**: Dot-path extraction via `response_mapping.answer` (e.g., `data.output` or `choices.0.text`).
- **SSRF Protection**: Private, loopback, and link-local IPs are blocked unless `execution.allow_private_network_endpoints` is explicitly enabled.
