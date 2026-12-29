# swift-openai

An unofficial Swift client for the [OpenAI API](https://platform.openai.com/docs) and for the many servers that speak it, such as OpenRouter, LM Studio, Ollama, llama.cpp and vLLM. It runs on macOS, iOS and Linux, and has no dependencies beyond Foundation.

> **Early development.** Responses, Chat Completions and the model list work. Other endpoints have no typed methods yet. The API of this package may still change.

This project is not affiliated with or endorsed by OpenAI.

## Requirements

- Swift 6.2 or later
- macOS 26, iOS 26 or Linux

Tested with Swift 6.4 on macOS 27, and with Swift 6.2 and 6.4 on Linux. It has not been run on an iPhone or iPad.

A sandboxed macOS app needs the outgoing network entitlement, `com.apple.security.network.client` ("Outgoing Connections (Client)" in Xcode). Without it, requests fail with `OpenAIError.connection` and a misleading message that the hostname could not be found.

## Installation

Add the package to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/entremission/swift-openai.git", from: "0.2.0")
],
targets: [
    .target(
        name: "YourTarget",
        dependencies: [.product(name: "OpenAI", package: "swift-openai")]
    )
]
```

## Usage

[EXAMPLES.md](EXAMPLES.md) covers the rest.

Don't ship an API key inside an app: anyone can extract it. Send requests through your own server instead.

```swift
import OpenAI

let client = try OpenAIClient(apiKey: "sk-...")

let response = try await client.responses.create(
    ResponseCreateParams(model: .gpt6Luna, store: false, input: "Name a river."))
print(response.outputText)
```

`OpenAIClient.fromEnvironment()` reads `OPENAI_API_KEY` and `OPENAI_BASE_URL`. Nothing else reads the environment.

### Which API?

OpenAI has two APIs for conversations, and this package has both.

- **Responses** (`client.responses`) is the newer one. Most of OpenAI's latest models can use tools only here, so use this with OpenAI.
- **Chat Completions** (`client.chat.completions`) is the one that nearly every other server has.

For any other server, `support()` finds out, without running a model:

```swift
let hasResponses = try await client.responses.support() == .supported
```

### Other servers

Give the client the server's address, and no key if it needs none. `baseURL(from:)` takes an address as people type it, and adds the usual `/v1` to a bare host.

```swift
let local = try OpenAIClient(apiKey: nil, baseURL: OpenAIClient.baseURL(from: "http://localhost:1234"))

let completion = try await local.chat.completions.create(
    ChatCompletionCreateParams(messages: [.user(text: "Name a river.")], model: "qwen3.7"))
print(completion.text)
```

Compatible servers leave out fields that OpenAI always sends, add fields of their own, and stream in slightly different ways. Replies are read leniently for that reason: only what a client can't work without is required.

### Streaming

Leaving the loop or cancelling the task closes the connection.

```swift
let question = ResponseCreateParams(model: .gpt6Luna, store: false, input: "Name three rivers.")
for try await event in try await client.responses.stream(question) {
    switch event {
    case .outputTextDelta(let delta): print(delta.delta, terminator: "")
    case .completed(let event): print("\nUsed \(event.response.usage?.outputTokens ?? 0) tokens")
    default: break
    }
}

let chat = ChatCompletionCreateParams(messages: [.user(text: "Name three rivers.")], model: "qwen3.7")
for try await event in try await local.chat.completions.stream(chat) {
    switch event {
    case .reasoning(let text): print("[thinking]", text)
    case .text(let text): print(text, terminator: "")
    default: break
    }
}
```

### Tools

Describe your functions, run the ones the model calls, and send back the results with everything else the model wrote. Run calls only when `status` is `.completed`: a reply that was cut off can hold incomplete ones.

```swift
struct WeatherInput: Decodable { var city: String }

var input: [InputItem] = [.user(text: "Is it warmer in Oslo or in Rome?")]
var params = ResponseCreateParams(
    model: .gpt6Luna,
    tools: [
        .function(
            name: "get_weather", description: "Returns the weather in a city.",
            parameters: [
                "type": "object", "properties": ["city": ["type": "string"]], "required": ["city"],
                "additionalProperties": false,
            ], strict: true)
    ],
    include: [.reasoningEncryptedContent], store: false, input: .items(input))

var reply = try await client.responses.create(params)
while reply.status == .completed, !reply.functionCalls.isEmpty {
    input += try reply.output.map { try InputItem($0) }
    for call in reply.functionCalls {
        let city = try call.decodedArguments(as: WeatherInput.self).city
        input.append(.functionResult(id: call.callID, output: "Sunny in \(city)"))
    }
    params.input = .items(input)
    reply = try await client.responses.create(params)
}
print(reply.outputText)
```

With `store: false` OpenAI keeps nothing, so the model's reasoning has to go back with the results. `include: [.reasoningEncryptedContent]` asks for it in encrypted form, and `InputItem(_:)` returns it as it came.

[`Examples/Chat`](Examples/Chat) is a small terminal chat with tools for either API.

### Reasoning effort

```swift
let hard = ResponseCreateParams(
    model: .gpt6Luna, reasoning: .init(effort: .high, summary: .auto), store: false, input: "Is 2027 prime?")
print(try await client.responses.create(hard).outputText)
```

In Chat Completions it is `reasoningEffort`. Left out, the model uses its own default. Which levels a model takes differs, and servers may have their own, so `ReasoningEffort` accepts any text: `"thorough"`. The level called `none` is `.off`, since `.none` would mean nil in Swift.

### Models

`models.list()` returns the server's list. `models.detect()` adds what OpenRouter, LM Studio, llama.cpp, vLLM and others say of a model in their own ways: its context size, whether it accepts images, and its effort levels.

```swift
for model in try await local.models.detect() {
    print(model.id, model.contextLength ?? 0, model.acceptsImages ?? false, model.reasoningEfforts ?? [])
}
```

For a server that doesn't list effort levels, `reasoningEfforts(of:)` finds them out from the way it refuses one. A server that ignores the setting writes a reply of up to 16 tokens:

```swift
if case .levels(let efforts) = try await client.responses.reasoningEfforts(of: "gpt-6.2-sol") { print(efforts) }
```

### Errors

```swift
do {
    print(try await client.responses.create(params).outputText)
} catch OpenAIError.status(let error) where error.kind == .rateLimit {
    print("Try again in \(error.retryAfter ?? 60) seconds")
} catch OpenAIError.status(let error) where error.kind == .contextLengthExceeded {
    print("The conversation is too long: \(error.message)")
}
```

`kind` goes by the status, the error's code and its wording, since servers differ. Connection errors, timeouts and temporary errors are retried twice by default; change this with `maxRetries`. A failure partway through a stream is thrown, not retried.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). To run the tests, on macOS or Linux:

```sh
swift test
```

They need no key and no network. To run them on Linux from a Mac with Docker:

```sh
docker run --rm -v "$PWD":/src:ro -w /src swift:6.4 swift test --scratch-path /tmp/build
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The API types are generated from OpenAI's [OpenAPI specification](https://github.com/openai/openai-openapi), which uses the MIT License.
