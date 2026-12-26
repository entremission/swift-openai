import Foundation

extension OpenAIClient {
    public var chat: Chat { Chat(completions: ChatCompletions(client: self)) }

    public struct Chat: Sendable {
        /// The Chat Completions API, which nearly every compatible server has.
        public let completions: ChatCompletions
    }
}

/// Sends conversations to a model. Get it from `OpenAIClient.chat.completions`.
public struct ChatCompletions: Sendable {
    let client: OpenAIClient

    /// Sends a conversation and returns the model's whole reply.
    public func create(
        _ params: ChatCompletionCreateParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ChatCompletion {
        try await client.send("POST", "/chat/completions", body: params, options: options)
    }

    /// Sends a conversation and returns the model's reply as it is written, with tool calls put together.
    ///
    /// Token counts arrive only when `params.streamOptions` asks for them with `includeUsage`.
    ///
    /// - Parameter splitsThinkTags: Reports a leading `<think>…</think>` in the text as reasoning. Some servers leave
    ///   a model's thinking there instead of sending it apart.
    public func stream(
        _ params: ChatCompletionCreateParams, splitsThinkTags: Bool = true,
        options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ChatCompletionStream {
        let events = try await chunks(params, options: options)
        return ChatCompletionStream(response: events.response, splitsThinkTags: splitsThinkTags)
    }

    /// Sends a conversation and returns the chunks of the reply as the server sends them.
    public func chunks(
        _ params: ChatCompletionCreateParams, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> EventStream<ChatCompletionChunk> {
        var params = params
        params.additionalFields["stream"] = true
        return try await client.stream("POST", "/chat/completions", body: params, options: options)
    }
}

/// A step in a streamed reply.
public enum ChatCompletionStreamEvent: Hashable, Sendable {
    /// More text of the answer.
    case text(String)
    /// More of what a reasoning model thinks before it answers, from servers that show it.
    case reasoning(String)
    /// All the text so far was reasoning: the model closed a `<think>` block that it never visibly opened.
    case textWasReasoning
    /// More of the model's reason for not answering.
    case refusal(String)
    /// The model has begun to write tool calls. Sent once. Their arguments are still arriving.
    case toolCallStarted
    /// A tool call, with all of its arguments. They may still not be valid JSON: a model wrote them.
    case toolCall(ChatCompletionMessageToolCall)
    case usage(CompletionUsage)
    /// The reply is complete. The reason is nil when the server gave none.
    case finished(FinishReason?)
}

/// A reply that arrives while the model writes it.
///
/// Iterate it once. Stopping early, or cancelling the task that reads it, closes the connection. Servers differ in how
/// they end a stream, so one that just stops is taken as complete, and a chunk that can't be read is skipped. When a
/// request asks for several choices, only the first is reported; use `chunks` for all of them.
public struct ChatCompletionStream: AsyncSequence, Sendable {
    let response: HTTPResponse
    let splitsThinkTags: Bool

    /// The headers of the response.
    public var headers: HTTPHeaders { response.headers }
    /// The ID to quote to OpenAI support.
    public var requestID: String? { headers["x-request-id"] }
    /// What the server said is left of its rate limits.
    public var rateLimits: RateLimits? { RateLimits(headers: headers) }

    public func makeAsyncIterator() -> Iterator {
        Iterator(
            lines: DataLines(response: response),
            accumulator: ChatCompletionAccumulator(splitsThinkTags: splitsThinkTags))
    }

    public struct Iterator: AsyncIteratorProtocol {
        var lines: DataLines
        var accumulator: ChatCompletionAccumulator
        var pending: ArraySlice<ChatCompletionStreamEvent> = []
        var isFinished = false

        public mutating func next() async throws -> ChatCompletionStreamEvent? {
            try await next(isolation: #isolation)
        }

        public mutating func next(isolation actor: isolated (any Actor)?) async throws -> ChatCompletionStreamEvent? {
            while true {
                if let event = pending.popFirst() { return event }
                if isFinished { return nil }
                guard let data = try await lines.next(isolation: actor) else {
                    isFinished = true
                    pending = accumulator.finish()[...]
                    continue
                }
                if let error = lines.error(in: data) { throw error }
                guard let chunk = try? JSONDecoder().decode(ChatCompletionChunk.self, from: data) else { continue }
                pending = accumulator.add(chunk)[...]
            }
        }
    }
}

/// Turns the chunks of a reply into events.
struct ChatCompletionAccumulator {
    private var toolCalls = ToolCallAssembler()
    private var thinkTags: ThinkTagSplitter?
    private var choice: Int?
    private var finishReason: FinishReason?
    private var hasToolCalls = false
    private var toolCallStarted = false

    init(splitsThinkTags: Bool = true) {
        thinkTags = splitsThinkTags ? ThinkTagSplitter() : nil
    }

    mutating func add(_ chunk: ChatCompletionChunk) -> [ChatCompletionStreamEvent] {
        var events: [ChatCompletionStreamEvent] = []
        for choice in chunk.choices where isFirst(choice) { events += add(choice) }
        if let usage = chunk.usage { events.append(.usage(usage)) }
        return events
    }

    private mutating func isFirst(_ choice: ChatCompletionChunkChoice) -> Bool {
        guard let index = choice.index else { return true }
        if self.choice == nil { self.choice = index }
        return self.choice == index
    }

    private mutating func add(_ choice: ChatCompletionChunkChoice) -> [ChatCompletionStreamEvent] {
        var events: [ChatCompletionStreamEvent] = []
        if let delta = choice.delta {
            if let reasoning = delta.reasoning, !reasoning.isEmpty { events.append(.reasoning(reasoning)) }
            if let content = delta.content, !content.isEmpty {
                events += thinkTags?.consume(content) ?? [.text(content)]
            }
            if let refusal = delta.refusal, !refusal.isEmpty { events.append(.refusal(refusal)) }
            if let pieces = delta.toolCalls, !pieces.isEmpty {
                thinkTags?.noteToolCall()
                if !toolCallStarted { events.append(.toolCallStarted) }
                toolCallStarted = true
                for piece in pieces { toolCalls.add(piece) }
            }
        }
        if let reason = choice.finishReason {
            events += endParts()
            finishReason = reason
        }
        return events
    }

    /// Call once the stream ends.
    mutating func finish() -> [ChatCompletionStreamEvent] {
        // Some servers say "stop" even when the model called tools.
        endParts() + [.finished(hasToolCalls ? .toolCalls : finishReason)]
    }

    private mutating func endParts() -> [ChatCompletionStreamEvent] {
        let calls = toolCalls.take()
        if !calls.isEmpty { hasToolCalls = true }
        return (thinkTags?.finish() ?? []) + calls.map(ChatCompletionStreamEvent.toolCall)
    }
}

/// Puts together tool calls that arrive in pieces.
struct ToolCallAssembler {
    private struct PartialCall {
        var id = ""
        var name = ""
        var arguments = ""
        /// Fields that the API doesn't define, such as Gemini's `extra_content`. They must go back with the call.
        var additionalFields: [String: JSONValue] = [:]

        var isWhole: Bool {
            guard !id.isEmpty, !arguments.isEmpty else { return false }
            return (try? JSONDecoder().decode([String: JSONValue].self, from: Data(arguments.utf8))) != nil
        }
    }

    private var partialCalls: [Int: PartialCall] = [:]
    /// The call that pieces without an index belong to.
    private var unindexed = 0

    mutating func add(_ piece: ChatCompletionMessageToolCallChunk) {
        let index = piece.index ?? position(ofUnindexed: piece)
        var partial = partialCalls[index] ?? PartialCall()
        if let id = piece.id, !id.isEmpty { partial.id = id }
        if let name = piece.function?.name, !name.isEmpty { partial.name = name }
        partial.arguments += piece.function?.arguments ?? ""
        for (key, value) in piece.additionalFields where value != .null && key != "index" {
            partial.additionalFields[key] = value
        }
        partialCalls[index] = partial
    }

    /// The calls gathered so far, in order, leaving none behind.
    mutating func take() -> [ChatCompletionMessageToolCall] {
        let calls = partialCalls.sorted { $0.key < $1.key }.map(\.value).filter { !$0.name.isEmpty }
        partialCalls.removeAll()
        unindexed = 0
        return calls.map {
            ChatCompletionMessageToolCall(
                id: $0.id.isEmpty ? "call_\(UUID().uuidString)" : $0.id,
                function: .init(name: $0.name, arguments: $0.arguments), additionalFields: $0.additionalFields)
        }
    }

    /// Gemini leaves the index out and sends each call whole, so only their IDs tell calls apart. A piece with a name
    /// and a new ID starts another call once the current one is whole. Any other piece continues the current one, as
    /// from a server that streams a single call in pieces without an index.
    private mutating func position(ofUnindexed piece: ChatCompletionMessageToolCallChunk) -> Int {
        guard let id = piece.id, !id.isEmpty else { return unindexed }
        if let known = partialCalls.first(where: { $0.value.id == id })?.key {
            unindexed = known
        } else if piece.function?.name?.isEmpty == false, partialCalls[unindexed]?.isWhole == true {
            unindexed = (partialCalls.keys.max() ?? -1) + 1
        }
        return unindexed
    }
}

// MARK: - Conveniences

/// The field for reasoning, which isn't part of OpenAI's API: `reasoning_content` from llama.cpp, DeepSeek and vLLM,
/// or `reasoning` from OpenRouter, Ollama and LM Studio.
private func reasoning(in fields: [String: JSONValue]) -> String? {
    fields["reasoning_content"]?.stringValue ?? fields["reasoning"]?.stringValue
}

extension ChatCompletionDelta {
    /// More of the model's reasoning, from servers that send it apart from `content`.
    public var reasoning: String? { OpenAI.reasoning(in: additionalFields) }
}

extension ChatCompletionMessage {
    /// The model's reasoning, from servers that send it apart from `content`.
    public var reasoning: String? { OpenAI.reasoning(in: additionalFields) }
}

extension ChatCompletion {
    /// The message of the first choice.
    public var message: ChatCompletionMessage? { choices.first?.message }

    /// The text of the first choice.
    public var text: String { message?.content ?? "" }

    /// The function calls of the first choice.
    public var toolCalls: [ChatCompletionMessageToolCall] {
        (message?.toolCalls ?? []).compactMap { if case .function(let call) = $0 { call } else { nil } }
    }
}

extension ChatCompletionMessageParam {
    public static func system(text: String) -> Self { .system(.init(content: .string(text))) }
    public static func developer(text: String) -> Self { .developer(.init(content: .string(text))) }
    public static func user(text: String) -> Self { .user(.init(content: .string(text))) }

    public static func user(parts: [ChatCompletionRequestUserMessageContentPart]) -> Self {
        .user(.init(content: .array(parts)))
    }

    /// A reply to send back as part of the conversation.
    public static func assistant(text: String?, toolCalls: [ChatCompletionMessageToolCall] = []) -> Self {
        var message = ChatCompletionAssistantMessageParam(content: text.map { .string($0) })
        if !toolCalls.isEmpty { message.toolCalls = toolCalls.map(ChatCompletionToolCall.function) }
        // Servers expect the field even when there is no text.
        if text == nil { message.additionalFields["content"] = .null }
        return .assistant(message)
    }

    /// The result of a tool call, to send after the message that made it.
    public static func toolResult(id: String, content: String) -> Self {
        .tool(.init(content: .string(content), toolCallID: id))
    }
}

extension ChatCompletionToolUnion {
    /// A function that the model can call. `parameters` is a JSON schema of an object.
    public static func function(
        name: String, description: String? = nil, parameters: [String: JSONValue]? = nil, strict: Bool? = nil
    ) -> Self {
        .function(.init(function: .init(name: name, description: description, parameters: parameters, strict: strict)))
    }
}

extension ChatCompletionMessageToolCall {
    /// Decodes the arguments into your own type.
    public func decodedArguments<Arguments: Decodable>(as type: Arguments.Type = Arguments.self) throws -> Arguments {
        try JSON.decode(type, from: Data((function?.arguments ?? "").utf8))
    }
}
