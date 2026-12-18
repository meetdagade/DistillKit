# Architecture

DistillKit separates concerns into independent, testable modules:

- **Core (`distillkit/core/`)**: Pydantic configuration (`GenerationConfig`, `AppSettings`), domain models (`JobStatus`, `BatchStatus`, `DatasetRecord`), structured exceptions, `StreamingSourceCorpus`, and `BatchExecutionEngine`.
- **Providers (`distillkit/providers/`)**: `BaseModelProvider` abstraction implemented by `OllamaProvider`, `OpenAICompatibleProvider`, `GeminiProvider`, `HuggingFaceProvider`, and `CustomHTTPProvider`, managed via `ModelRegistry`.
- **Generators (`distillkit/generators/`)**: `QuestionGenerator`, `AnswerGenerator`, `QuestionDeduplicator`, and safe JSON extraction (`extract_json_object`).
- **Validators (`distillkit/validators/`)**: `DatasetValidator` for deterministic rule-based checks and optional model-assisted evaluation.
- **Storage (`distillkit/storage/`)**: SQLite `Database` with schema migrations as the source of truth, plus atomic `DatasetStorage` for JSON/JSONL exports.
- **MCP Server (`distillkit/mcp/`)**: Official Python MCP SDK (`MCPServer`) exposing tools, read-only resources, and prompts.
- **CLI (`distillkit/cli/`)**: Standalone Typer + Rich command-line interface.
- **Utils (`distillkit/utils/`)**: Secret redaction, SSRF URL validation, path traversal prevention, and logging.
