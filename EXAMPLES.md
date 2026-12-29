# Examples

Each section stands on its own, given `import OpenAI`, `import Foundation` and these:

```swift
let client = try OpenAIClient.fromEnvironment()
let model: ModelID = .gpt6Luna
```

## Client

### Creating a client

```swift
let custom = try OpenAIClient(
    apiKey: "sk-...",
    baseURL: OpenAIClient.baseURL(from: "https://openrouter.ai/api/v1"),
    timeout: .seconds(120),  // The longest wait without any data. 10 minutes by default.
    maxRetries: 4,
    headers: ["X-Title": "My App"],
    userAgent: "MyApp/1.0")  // nil leaves it to the transport.
print(custom.baseURL)
```

### Options for one request

```swift
let options = OpenAIClient.RequestOptions(
    headers: ["OpenAI-Project": "proj_123"], query: [], timeout: .seconds(30), maxRetries: 0)
print(try await client.models.list(options: options).data.count)
```

## Responses

### A conversation

Either send all of it each time, or let OpenAI store responses and name the last one. Many compatible servers can only do the first.

```swift
var input: [InputItem] = [.user(text: "Name a river.")]
let first = try await client.responses.create(
    .init(model: model, store: false, instructions: "Be brief.", input: .items(input)))

input += try first.output.map { try InputItem($0) }
input.append(.user(text: "How long is it?"))
let second = try await client.responses.create(
    .init(model: model, store: false, instructions: "Be brief.", input: .items(input)))
print(second.outputText)

// Stored by OpenAI, which is the default there.
let stored = try await client.responses.create(.init(model: model, input: "Name a river."))
let next = try await client.responses.create(
    .init(previousResponseID: stored.id, model: model, input: "How long is it?"))
print(next.outputText)
```

### Images

```swift
let picture = InputItem.user(parts: [
    .inputText(.init(text: "What is this?")),
    .inputImage(.init(imageURL: "https://example.com/picture.png", detail: .auto)),  // Or a data: URL.
])
print(try await client.responses.create(.init(model: model, store: false, input: .items([picture]))).outputText)
```

### Every kind of event

```swift
let stream = try await client.responses.stream(
    .init(model: model, reasoning: .init(summary: .auto), store: false, input: "Is 2027 prime?"))
print(stream.requestID ?? "", stream.rateLimits?.remainingRequests ?? 0)
for try await event in stream {
    switch event {
    case .reasoningSummaryTextDelta(let delta): print("[thinking]", delta.delta)
    case .reasoningTextDelta(let delta): print("[thinking]", delta.delta)  // From servers that show all of it.
    case .outputTextDelta(let delta): print(delta.delta, terminator: "")
    case .functionCallArgumentsDelta(let delta): print("[call]", delta.delta)
    case .outputItemDone(let done): print("[item]", done.item)
    case .completed(let event): print("[done]", event.response.usage?.totalTokens ?? 0)
    case .incomplete(let event): print("[cut off]", event.response.incompleteDetails?.reason?.rawValue ?? "")
    case .unknown(let json): print("[new kind]", json)
    default: break
    }
}
```

A stream throws when the reply fails or breaks off, so one that ends has ended properly. For only the whole reply, use `finalResponse()`:

```swift
let whole = try await client.responses.stream(.init(model: model, store: false, input: "Hello")).finalResponse()
print(whole.outputText)
```

### Structured output

```swift
struct River: Decodable { var name: String; var length: Int }

let answer = try await client.responses.create(
    .init(
        model: model,
        text: .init(
            format: .jsonSchema(
                .init(
                    name: "river",
                    schema: [
                        "type": "object",
                        "properties": ["name": ["type": "string"], "length": ["type": "integer"]],
                        "required": ["name", "length"], "additionalProperties": false,
                    ], strict: true))),
        store: false, input: "Describe a river."))
print(try JSONDecoder().decode(River.self, from: Data(answer.outputText.utf8)).name)
```

### Stored responses

```swift
let job = try await client.responses.create(.init(model: model, background: true, input: "Write a long story."))
if let id = job.id {
    print(try await client.responses.retrieve(id).status?.rawValue ?? "")
    print(try await client.responses.inputItems(id, limit: 20).data.count)
    print(try await client.responses.cancel(id).status?.rawValue ?? "")
    try await client.responses.delete(id)
}
```

### Counting tokens and compacting

```swift
let count = try await client.responses.countInputTokens(.init(model: model.rawValue, input: "Name a river."))
print(count.inputTokens)

let compacted = try await client.responses.compact(
    .init(model: model, input: .items([.user(text: "Name a river."), .assistant(text: "The Nile.")])))
print(compacted.output.count)
```

## Chat Completions

### A conversation

```swift
var messages: [ChatCompletionMessageParam] = [.system(text: "Be brief."), .user(text: "Name a river.")]
let completion = try await client.chat.completions.create(
    .init(messages: messages, model: model, reasoningEffort: .low))
print(completion.text, completion.usage?.totalTokens ?? 0)

messages += [.assistant(text: completion.text), .user(text: "How long is it?")]
print(try await client.chat.completions.create(.init(messages: messages, model: model)).text)
```

### Images

```swift
let picture = ChatCompletionMessageParam.user(parts: [
    .text(.init(text: "What is this?")),
    .imageURL(.init(imageURL: .init(url: "https://example.com/picture.png"))),  // Or a data: URL.
])
print(try await client.chat.completions.create(.init(messages: [picture], model: model)).text)
```

### Streaming with tools

The stream puts tool calls together and reports each one whole. Of OpenAI's latest models, `gpt-6-luna` takes tools here only with `reasoningEffort: .off`, and the larger ones not at all.

```swift
struct WeatherInput: Decodable { var city: String }

var params = ChatCompletionCreateParams(
    messages: [.user(text: "Is it warmer in Oslo or in Rome?")], model: model, reasoningEffort: .off,
    streamOptions: .init(includeUsage: true),
    tools: [
        .function(
            name: "get_weather", description: "Returns the weather in a city.",
            parameters: ["type": "object", "properties": ["city": ["type": "string"]], "required": ["city"]])
    ])
var isAnswered = false
while !isAnswered {
    var text = ""
    var calls: [ChatCompletionMessageToolCall] = []
    var reason: FinishReason?
    for try await event in try await client.chat.completions.stream(params) {
        switch event {
        case .text(let piece): text += piece
        case .reasoning(let piece): print("[thinking]", piece)
        case .textWasReasoning: text = ""  // It belonged to a <think> block that was never opened.
        case .refusal(let piece): print("[refused]", piece)
        case .toolCallStarted: print("[calling]")
        case .toolCall(let call): calls.append(call)
        case .usage(let usage): print("[tokens]", usage.totalTokens ?? 0)
        case .finished(let finished): reason = finished
        }
    }
    isAnswered = calls.isEmpty || reason == .length
    if isAnswered { print(text) }
    params.messages.append(.assistant(text: text, toolCalls: calls))
    for call in calls {
        let city = try call.decodedArguments(as: WeatherInput.self).city
        params.messages.append(.toolResult(id: call.id ?? "", content: "Sunny in \(city)"))
    }
}
```

`client.chat.completions.chunks` gives the server's chunks as they are.

## Models

### Effort levels a server doesn't list

`reasoningEfforts(of:)` asks for a level that doesn't exist and reads the refusal, which often names those that do. A server that ignores the setting writes a reply of up to 16 tokens. Chat Completions has the same method, and a model may take other levels there.

```swift
switch try await client.responses.reasoningEfforts(of: model.rawValue) {
case .levels(let efforts): print(efforts.map(\.rawValue))
case .unsupported: print("It takes no effort level.")
case .unknown: print("The server didn't say.")
}
```

## Arguments while they arrive

`JSONValue(partialJSON:)` reads JSON that isn't finished, to show what a call is about before it is whole. Never act on it.

```swift
print(JSONValue(partialJSON: #"{"city":"Oslo","units":"cel"#)?["city"]?.stringValue ?? "")
```

## Errors and retries

```swift
do {
    print(try await client.models.list().data.count)
} catch let error as OpenAIError {
    switch error {
    case .status(let error):
        print(error.status, error.kind, error.code ?? "", error.message, error.requestID ?? "")
        if error.kind == .quotaExceeded { print("Waiting won't help.") }
    case .timeout: print("No answer in time.")
    case .connection(let message): print("No connection: \(message)")
    case .decoding(let message, let body): print("Unexpected answer: \(message), \(body.count) bytes")
    case .configuration(let message): print("Set up wrongly: \(message)")
    }
}
```

A cancelled task ends with `CancellationError`. To use Chat Completions where a server turns out not to have Responses, look at `saysResponsesIsMissing`:

```swift
do {
    print(try await client.responses.create(.init(model: model, store: false, input: "Hello")).outputText)
} catch OpenAIError.status(let error) where error.saysResponsesIsMissing {
    print(try await client.chat.completions.create(.init(messages: [.user(text: "Hello")], model: model)).text)
}
```

## New and untyped features

What this package doesn't know yet doesn't break it. New kinds of items and events arrive as `.unknown` with their JSON, enumerations accept any text, and new fields are in `additionalFields`, which also sends fields that have no property here. `nil` leaves a field out; `.null` in `additionalFields` sends a null.

```swift
let extended = ResponseCreateParams(
    model: "some-new-model", store: false, input: "Hello", additionalFields: ["new_setting": ["level": 3]])
print(try await client.responses.create(extended).additionalFields)
```

For endpoints without a typed method, use `send` and `stream` with `JSONValue` or your own `Codable` types:

```swift
let body: [String: JSONValue] = ["model": "text-embedding-3-small", "input": "river"]
let embedding: JSONValue = try await client.send("POST", "/embeddings", body: body)
print(embedding["data"]?.arrayValue?.count ?? 0)
```

## Transports

To use another HTTP library, or to test without a network, implement `HTTPTransport`. Retries, authentication and errors stay with the client.

```swift
struct Canned: HTTPTransport {
    var json: String

    func send(_ request: HTTPRequest) async throws -> HTTPResponse {
        let (body, continuation) = HTTPResponse.Body.makeStream()
        continuation.yield(Data(json.utf8))
        continuation.finish()
        return HTTPResponse(status: 200, headers: ["content-type": "application/json"], body: body)
    }
}

let fake = try OpenAIClient(apiKey: nil, transport: Canned(json: #"{"object":"list","data":[{"id":"m"}]}"#))
print(try await fake.models.list().data.map(\.id))
```
