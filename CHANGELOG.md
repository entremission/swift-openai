# Changelog

## 0.2.0 — 2026-12-29

- `responses.reasoningEfforts(of:)` and `chat.completions.reasoningEfforts(of:)`, which find out the effort levels of a model whose server doesn't list them, from the way it refuses one.
- `APIStatusError.refusesReasoningEffort` and `reasoningEfforts(besides:)`, which recognise a refused effort level and read the levels that the server names.
- `models.detect` reads the effort levels that Radiance lists.

## 0.1.0 — 2026-12-26

- `responses.create`, `stream`, `retrieve`, `delete`, `cancel`, `inputItems`, `countInputTokens` and `compact`, with types for the whole Responses API.
- `chat.completions.create`, `stream` and `chunks`, with types for the whole of Chat Completions. The stream puts tool calls together and separates reasoning from the answer, `<think>` blocks included.
- `models.list`, and `models.detect` for the context size, image input and effort levels that OpenRouter, LM Studio, llama.cpp and others report.
- `responses.support()`, which finds out whether a server has the Responses API.
- `OpenAIClient`, with `send` for JSON responses and `stream` for server-sent events.
- `OpenAIError` and `APIStatusError`, which tell a rate limit from a spent quota, and a conversation that is too long from other bad requests.
- Retries with backoff, honouring `retry-after`, `retry-after-ms` and waits given in an error's body.
- `HTTPTransport`, with a `URLSession` implementation for Linux and Apple platforms.
