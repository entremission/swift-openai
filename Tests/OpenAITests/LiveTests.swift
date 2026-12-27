import Foundation
import Testing

@testable import OpenAI

/// Runs against a real server when `SWIFT_OPENAI_LIVE_URL` is set, with `SWIFT_OPENAI_LIVE_KEY` if it needs a key and
/// `SWIFT_OPENAI_LIVE_MODEL`, by default the first that it lists. The model must be able to call tools.
private enum Live {
    static let environment = ProcessInfo.processInfo.environment
    static let isOn = environment["SWIFT_OPENAI_LIVE_URL"]?.isEmpty == false

    static func client() throws -> OpenAIClient {
        try OpenAIClient(
            apiKey: environment["SWIFT_OPENAI_LIVE_KEY"],
            baseURL: OpenAIClient.baseURL(from: environment["SWIFT_OPENAI_LIVE_URL"] ?? ""), timeout: .seconds(120))
    }

    static func model() async throws -> ModelID {
        if let model = environment["SWIFT_OPENAI_LIVE_MODEL"], !model.isEmpty { return ModelID(rawValue: model) }
        return ModelID(rawValue: try #require(try await client().models.list().data.first).id)
    }

    /// Skips the tests of the Responses API on a server that doesn't have it.
    static func hasResponses() async throws -> Bool {
        guard isOn else { return false }
        return try await client().responses.support() == .supported
    }

    static let weather: [String: JSONValue] = [
        "type": "object", "properties": ["city": ["type": "string"]], "required": ["city"],
        "additionalProperties": false,
    ]
    static let question = "What is the weather in Paris? Use the tool, then answer in one sentence."
    static let result = #"{"temperature_celsius":31,"conditions":"thunderstorms"}"#
}

@Suite(.enabled(if: Live.isOn)) struct LiveTests {
    @Test func modelsAreDetected() async throws {
        let models = try await Live.client().models.detect()
        #expect(!models.isEmpty)
        let id = try await Live.model().rawValue
        if let model = models.first(where: { $0.id == id }) { print("Detected: \(model)") }
    }

    @Test func supportIsFoundOut() async throws {
        let support = try await Live.client().responses.support()
        print("Responses API: \(support)")
        #expect(support != .unknown)
    }

    @Test func anUnknownModelIsAnError() async throws {
        let params = ChatCompletionCreateParams(messages: [.user(text: "Hi")], model: "no-such/model-at-all")
        let error = try await statusError {
            _ = try await Live.client().chat.completions.stream(params).collect()
        }
        #expect([.badRequest, .notFound].contains(error.kind), "\(error)")
        #expect(!error.message.isEmpty)
    }

    @Test func chatAnswers() async throws {
        let params = ChatCompletionCreateParams(
            messages: [.system(text: "Answer with one word."), .user(text: "What is the capital of France?")],
            model: try await Live.model())
        let completion = try await Live.client().chat.completions.create(params)
        #expect(completion.text.contains("Paris"))
        #expect((completion.usage?.promptTokens ?? 0) > 0)
    }

    @Test func chatStreamsARoundOfTools() async throws {
        let client = try Live.client()
        var params = ChatCompletionCreateParams(
            messages: [.user(text: Live.question)], model: try await Live.model(),
            streamOptions: .init(includeUsage: true),
            tools: [.function(name: "get_weather", description: "The weather in a city.", parameters: Live.weather)])
        let first: [ChatCompletionStreamEvent]
        do {
            first = try await client.chat.completions.stream(params).collect()
        } catch OpenAIError.status(let error)
            where error.kind == .badRequest && error.message.contains("reasoning_effort")
        {
            // Some models, such as `gpt-6-luna`, only take tools here with reasoning turned off.
            params.reasoningEffort = .off
            first = try await client.chat.completions.stream(params).collect()
        }
        let calls = first.compactMap { if case .toolCall(let call) = $0 { call } else { nil } }
        let call = try #require(calls.first)
        #expect(call.function?.name == "get_weather")
        #expect(try call.decodedArguments(as: [String: String].self)["city"]?.contains("Paris") == true)
        #expect(first.last == .finished(.toolCalls))
        #expect(first.contains { if case .usage = $0 { true } else { false } })

        params.messages.append(.assistant(text: nil, toolCalls: calls))
        for call in calls { params.messages.append(.toolResult(id: call.id ?? "", content: Live.result)) }
        let second = try await client.chat.completions.stream(params).collect()
        #expect(second.map { if case .text(let text) = $0 { text } else { "" } }.joined().contains("31"))
        #expect(second.last == .finished(.stop))
    }

    @Test func chatTakesAnEffort() async throws {
        let model = try await Live.model()
        let known = try await Live.client().models.detect().first { $0.id == model.rawValue }?.reasoningEfforts
        guard let effort = known?.first(where: { [.low, .high].contains($0) }) else { return }
        let params = ChatCompletionCreateParams(
            messages: [.user(text: "What is 17 × 23? Answer with the number.")], model: model, reasoningEffort: effort)
        #expect(try await Live.client().chat.completions.create(params).text.contains("391"))
    }
}

@Suite(.enabled("Needs a live server that has the Responses API") { try await Live.hasResponses() })
struct LiveResponsesTests {
    @Test func answers() async throws {
        let params = ResponseCreateParams(
            model: try await Live.model(), store: false, instructions: "Answer with one word.",
            input: "What is the capital of France?")
        let response = try await Live.client().responses.create(params)
        #expect(response.outputText.contains("Paris"))
        #expect((response.usage?.inputTokens ?? 0) > 0)
    }

    @Test func streamsARoundOfTools() async throws {
        let client = try Live.client()
        var input: [InputItem] = [.user(text: Live.question)]
        var params = ResponseCreateParams(
            model: try await Live.model(),
            tools: [
                .function(
                    name: "get_weather", description: "The weather in a city.", parameters: Live.weather, strict: false)
            ], include: [.reasoningEncryptedContent], store: false, input: .items(input))
        let first = try await client.responses.stream(params).finalResponse()
        #expect(first.status == .completed)
        let call = try #require(first.functionCalls.first)
        #expect(try call.decodedArguments(as: [String: String].self)["city"]?.contains("Paris") == true)

        // Everything goes back, reasoning included.
        input += try first.output.map { try InputItem($0) }
        for call in first.functionCalls { input.append(.functionResult(id: call.callID, output: Live.result)) }
        params.input = .items(input)
        var text = ""
        for try await event in try await client.responses.stream(params) {
            if case .outputTextDelta(let delta) = event { text += delta.delta }
        }
        #expect(text.contains("31"))
    }

    @Test func takesAnEffort() async throws {
        let model = try await Live.model()
        let known = try await Live.client().models.detect().first { $0.id == model.rawValue }?.reasoningEfforts
        guard let effort = known?.first(where: { [.low, .high].contains($0) }) else { return }
        let params = ResponseCreateParams(
            model: model, reasoning: .init(effort: effort), store: false,
            input: "What is 17 × 23? Answer with the number.")
        #expect(try await Live.client().responses.create(params).outputText.contains("391"))
    }
}
