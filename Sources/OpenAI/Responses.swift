import Foundation

extension OpenAIClient {
    /// The Responses API.
    public var responses: Responses { Responses(client: self) }
}

/// Sends conversations to a model. Get it from `OpenAIClient.responses`.
///
/// OpenAI recommends this API over Chat Completions, and some of its models can only use tools here. Many compatible
/// servers don't have it: `support()` finds out.
public struct Responses: Sendable {
    let client: OpenAIClient

    /// Sends a conversation and returns the model's whole reply.
    ///
    /// OpenAI stores responses unless `params.store` is false.
    public func create(
        _ params: ResponseCreateParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> Response {
        try await client.send("POST", "/responses", body: params, options: options)
    }

    /// Sends a conversation and returns the model's reply as it is written.
    public func stream(
        _ params: ResponseCreateParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ResponseStream {
        var params = params
        params.additionalFields["stream"] = true
        let events: EventStream<ResponseStreamEvent> = try await client.stream(
            "POST", "/responses", body: params, options: options)
        return ResponseStream(response: events.response)
    }

    /// Returns a stored response.
    public func retrieve(
        _ id: String, include: [IncludeEnum] = [], options: OpenAIClient.RequestOptions = .init()
    ) async throws -> Response {
        var options = options
        options.query += include.map { URLQueryItem(name: "include[]", value: $0.rawValue) }
        return try await client.send("GET", try Self.path(id), options: options)
    }

    /// Deletes a stored response.
    public func delete(_ id: String, options: OpenAIClient.RequestOptions = .init()) async throws {
        let _: JSONValue = try await client.send("DELETE", try Self.path(id), options: options)
    }

    /// Stops a response that was created with `background`.
    public func cancel(_ id: String, options: OpenAIClient.RequestOptions = .init()) async throws -> Response {
        try await client.send("POST", try Self.path(id) + "/cancel", options: options)
    }

    /// Lists the input of a stored response, a page at a time. To get the next page, pass the list's `lastID`.
    public func inputItems(
        _ id: String, after: String? = nil, limit: Int? = nil, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ResponseItemList {
        var options = options
        if let after { options.query.append(.init(name: "after", value: after)) }
        if let limit { options.query.append(.init(name: "limit", value: "\(limit)")) }
        return try await client.send("GET", try Self.path(id) + "/input_items", options: options)
    }

    /// Counts the input tokens of a request without sending it to a model.
    public func countInputTokens(
        _ params: InputTokenCountParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> InputTokenCount {
        try await client.send("POST", "/responses/input_tokens", body: params, options: options)
    }

    /// Shortens a conversation. Its output is the input to go on from.
    public func compact(
        _ params: ResponseCompactParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> CompactedResponse {
        try await client.send("POST", "/responses/compact", body: params, options: options)
    }

    /// The path of one response. An ID is one part of a path, so it can't lead anywhere else.
    private static func path(_ id: String) throws -> String {
        let allowed = CharacterSet.alphanumerics.union(.init(charactersIn: "-_."))
        guard !id.isEmpty, id != ".", id != "..", let part = id.addingPercentEncoding(withAllowedCharacters: allowed)
        else { throw OpenAIError.configuration("\(id) is not a response ID.") }
        return "/responses/" + part
    }
}

/// A reply that arrives while the model writes it.
///
/// Read it once, either by iterating it or with `finalResponse()`. Stopping early, or cancelling the task that reads it,
/// closes the connection. It throws when the reply fails, or breaks off before `completed` or `incomplete`, so it can't
/// be mistaken for a complete one.
public struct ResponseStream: AsyncSequence, Sendable {
    let response: HTTPResponse

    /// The headers of the response.
    public var headers: HTTPHeaders { response.headers }
    /// The ID to quote to OpenAI support.
    public var requestID: String? { headers["x-request-id"] }
    /// What the server said is left of its rate limits.
    public var rateLimits: RateLimits? { RateLimits(headers: headers) }

    /// Reads the whole stream and returns the response. Use it instead of iterating.
    public func finalResponse() async throws -> Response {
        var items: [OutputItem] = []
        var final: Response?
        for try await event in self {
            switch event {
            case .outputItemDone(let done): items.append(done.item)
            case .completed(let event): final = event.response
            case .incomplete(let event): final = event.response
            default: break
            }
        }
        guard var final else { throw Self.incomplete }
        // Some servers leave the output out of their last event.
        if final.output.isEmpty { final.output = items }
        return final
    }

    public func makeAsyncIterator() -> Iterator {
        Iterator(lines: DataLines(response: response))
    }

    public struct Iterator: AsyncIteratorProtocol {
        var lines: DataLines
        var hasEnded = false

        public mutating func next() async throws -> ResponseStreamEvent? {
            try await next(isolation: #isolation)
        }

        public mutating func next(isolation actor: isolated (any Actor)?) async throws -> ResponseStreamEvent? {
            guard !hasEnded, let data = try await lines.next(isolation: actor) else {
                guard hasEnded else { throw ResponseStream.incomplete }
                return nil
            }
            let event = try JSON.decode(ResponseStreamEvent.self, from: data)
            switch event {
            case .error, .failed: throw OpenAIError.status(lines.error(data))
            case .completed, .incomplete: hasEnded = true
            case .unknown(let json):
                // Some servers send an error without a type, as in Chat Completions.
                if let error = lines.error(in: data) { throw error }
                hasEnded = ["response.completed", "response.incomplete"].contains(json["type"]?.stringValue)
            default: break
            }
            return event
        }
    }

    private static let incomplete = OpenAIError.connection("The stream ended before the response was complete.")
}

// MARK: - Conveniences

extension Response {
    /// The text of the reply, without reasoning or tool calls.
    public var outputText: String {
        output.map { if case .message(let message) = $0 { message.text } else { "" } }.joined()
    }

    /// The calls of your functions. Run them only when `status` is `.completed`: otherwise they may be cut off.
    public var functionCalls: [FunctionToolCall] {
        output.compactMap { if case .functionCall(let call) = $0 { call } else { nil } }
    }
}

extension OutputMessage {
    /// The text of the message, without refusals.
    public var text: String {
        content.map { if case .outputText(let part) = $0 { part.text } else { "" } }.joined()
    }

    /// The model's reason for not answering, if it gave one.
    public var refusal: String? {
        content.lazy.compactMap { if case .refusal(let part) = $0 { part.refusal } else { nil } }.first
    }
}

extension InputItem {
    /// An item of a reply, to send back as part of the conversation.
    ///
    /// Everything in it is kept, including encrypted reasoning, which models need while they use tools.
    public init(_ item: OutputItem) throws {
        self = try JSON.decode(InputItem.self, from: JSON.encode(item))
    }

    public static func user(text: String) -> Self { .message(.init(role: .user, content: .string(text))) }
    public static func user(parts: [InputContent]) -> Self { .message(.init(role: .user, content: .array(parts))) }
    public static func system(text: String) -> Self { .message(.init(role: .system, content: .string(text))) }
    public static func developer(text: String) -> Self { .message(.init(role: .developer, content: .string(text))) }
    public static func assistant(text: String, phase: MessagePhase? = nil) -> Self {
        .message(.init(role: .assistant, content: .string(text), phase: phase))
    }

    /// The result of a function call. `id` is the call's `callID`.
    public static func functionResult(id: String, output: String) -> Self {
        .functionCallOutput(.init(callID: id, output: .string(output)))
    }
}

extension Tool {
    /// A function that the model can call. `parameters` is a JSON schema of an object.
    ///
    /// Without `strict`, OpenAI tries to hold the model to the schema exactly, which not every schema allows.
    public static func function(
        name: String, description: String? = nil, parameters: [String: JSONValue]? = nil, strict: Bool? = nil
    ) -> Self {
        .function(.init(name: name, description: description, parameters: parameters, strict: strict))
    }
}

extension FunctionToolCall {
    /// Decodes the arguments into your own type.
    public func decodedArguments<Arguments: Decodable>(as type: Arguments.Type = Arguments.self) throws -> Arguments {
        try JSON.decode(type, from: Data(arguments.utf8))
    }
}
