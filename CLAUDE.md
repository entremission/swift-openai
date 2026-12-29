# CLAUDE.md

Unofficial Swift client for the OpenAI API and compatible servers: Responses, Chat Completions and models. The first and main use is Quiver, a macOS chat app. It is modelled on `swift-anthropic`, a sibling package. `EXAMPLES.md` documents the public interface: update it with the API, and compile what you change.

## Commands

```sh
swift build
swift test
swift test --filter ResponsesTests
swift test --sanitize=thread --scratch-path /tmp/tsan    # after changing concurrent code
docker run --rm -v "$PWD":/src:ro -w /src swift:6.4 swift test --scratch-path /tmp/build    # on Linux, from a Mac
swift format --in-place --recursive Package.swift Sources Tests Examples
swift format lint --strict --recursive Package.swift Sources Tests Examples
python3 Scripts/generate_types.py path/to/openapi.json COMMIT    # then format
(cd Examples/Chat && swift build)
```

`swift test` prints an XCTest summary of 0 tests first. The real result is the later "Test run with N tests" line. After a failed build, `--skip-build` runs the old binary. `CONTRIBUTING.md` has the live tests.

## Rules

- **Work is done only when the tests pass and `swift format lint --strict` reports nothing.** Settings are in `.swift-format`. CI runs both on macOS and Linux.
- Support Linux and Apple platforms (macOS 26, iOS 26). Only claim that a platform or a server was tested if it was.
- No package dependencies. Keep the tools version at 6.2, the lowest that has the 26 platforms.
- Keep the client lightweight. It is used in harnesses; it is not one. There is no loop that runs tools.
- Never edit `Sources/OpenAI/Generated/`. Change `Scripts/generate_types.py` and run it.
- Tests use Swift Testing and need no key or network. `LiveTests` is skipped unless `SWIFT_OPENAI_LIVE_URL` is set. Use a cheap model for it.
- Never commit API keys. Pass them only as environment variables.
- Working with any compatible server, not only OpenAI's, is what sets this package apart. Never drop a tolerance because OpenAI doesn't need it.

## Layout

| File in `Sources/OpenAI` | Contents |
|---|---|
| `OpenAIClient.swift` | Configuration, request building, retry loop |
| `Responses.swift` | `responses`, its stream and conveniences |
| `ChatCompletions.swift` | `chat.completions`, its stream, putting tool calls together, conveniences |
| `ThinkTagSplitter.swift` | Separates `<think>` blocks from the answer |
| `ModelDetection.swift` | `models`, what servers say of their models, `responses.support()` |
| `ReasoningEffortDetection.swift` | `reasoningEfforts(of:)`, and what an error says of effort levels |
| `Generated/` | Types from the OpenAPI spec |
| `Coding.swift` | Coding helpers that the generated types use |
| `HTTP.swift` | `HTTPTransport` and its request, response and header types |
| `URLSessionTransport.swift` | Default transport |
| `EventStream.swift` | Server-sent events |
| `RetryPolicy.swift` | Which failures to retry, and the delay |
| `Errors.swift` | `OpenAIError`, `APIStatusError` and its kinds |
| `RateLimits.swift` | Rate limit headers |
| `JSONValue.swift`, `PartialJSON.swift` | Untyped JSON, and JSON that is still arriving |

In `Tests/OpenAITests`, `Support.swift` has `MockTransport` for client tests and `LocalServer`, a socket server for testing the real transport.

## Things to know

**Servers**

- On OpenAI's own service, GPT-6 models refuse tools over Chat Completions with a 400 about `reasoning_effort`. `gpt-6-luna` takes them with effort `none`; `gpt-6-astra`, `gpt-6.2-sol` and `gpt-6.3-astra` don't have that level, so they need Responses. Checked in December 2026. OpenRouter accepts them all, since it converts the request itself.
- No server advertises the Responses API. `support()` posts `{}`, which no server can run a model for, and goes by the complaint. LM Studio answers unknown paths with a 200 and an error body.
- Few servers list a model's effort levels, but most name them when they refuse one. `reasoningEfforts(of:)` asks for a level that doesn't exist. A refusal with the code `invalid_value` may list what the API takes and not the model, so it then asks for `minimal`, which few models have. The wordings in the tests are from servers' documentation and Radiance; the probe hasn't been run on OpenAI's own service.
- Item IDs may be temporary (`msg_tmp_…`). With `store: false` they aren't needed when items go back.
- Reasoning goes back only as it came: encrypted, whole and in its place among the items.
- A reply's calls may be cut off unless its status is `completed`. A Responses stream without a terminal event throws; a Chat Completions stream that just stops is taken as complete, since servers differ in how they end one.
- Tool calls may come without an `index` (Gemini), without an ID, or with empty names. Usage may come in a chunk of its own. `[DONE]` is optional.
- Rate limit and quota errors look alike. `Errors.swift` goes by the code, the wording and the wait together.

**Types**

- Only fields a client can't work without can make decoding fail (`ESSENTIAL` in the generator). A malformed optional field becomes nil and keeps its raw value in `additionalFields`. Unknown items, events and enum values are kept.
- No case or constant is called `none`: `.none` would mean nil. `ReasoningEffort.off` is `"none"`.
- JSON is encoded with sorted keys so that identical requests have identical bytes, which prompt caching needs.
- No default is ever filled in for a setting the caller left out.

**Transport**

- `URLSession.bytes(for:)` doesn't exist on Linux, so the transport uses a delegate. Files that use `URLSession` need `#if canImport(FoundationNetworking)`, and its types stay out of the public API.
- All `URLSessionTransport`s share one `URLSession` that is never invalidated. On Linux, tearing down a session that made HTTPS requests crashes the process. Plain HTTP doesn't show it, so the tests can't catch it.
- `URLSession` on Linux drops the body when it follows a redirect, so the transport follows same-origin redirects itself.
- On Linux the thread sanitizer reports false races for `Mutex` from `Synchronization`. On macOS it reports nothing for this code, so treat a report there as real.
- Use `--scratch-path` when macOS and Linux share the folder, because `.build` holds one platform's output.
- Retries, authentication and error mapping belong in the client, not in a transport. Errors that a custom transport throws pass through unchanged.
- A cancelled `AsyncThrowingStream` ends as if it were complete. Call `Task.checkCancellation()` after reading one, or cut-off data passes for whole data.
- The environment is read only by `fromEnvironment()`, never as a silent fallback: an app must not send a key it wasn't given.
- A sandboxed macOS app without the `com.apple.security.network.client` entitlement gets `OpenAIError.connection`, saying that the hostname could not be found.
