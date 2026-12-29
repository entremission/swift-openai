import Foundation
import Testing

@testable import OpenAI

@Suite struct ReasoningEffortTests {
    /// Radiance's own answer, word for word.
    private static let radiance = #"""
        {"error":{"message":"reasoning_effort: 'unknown' is not a level this model's chat template takes. It takes 'low', 'medium', 'high' and 'xhigh'; 'none' and 'minimal' turn thinking off","type":"invalid_request_error","param":"reasoning_effort","code":"unsupported_value","supported":["none","minimal","low","medium","high","xhigh"]}}
        """#
    private static let everyLevel =
        #"{"error":{"message":"Invalid value: 'unknown'. Supported values are: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', and 'max'.","param":"reasoning.effort","code":"invalid_value"}}"#
    private static let ofTheModel =
        #"{"error":{"message":"Unsupported value: 'minimal' is not supported with the 'gpt-6-astra' model. Supported values are: 'low', 'medium', 'high', and 'xhigh'.","param":"reasoning.effort","code":"unsupported_value"}}"#
    private static let noSetting =
        #"{"error":{"message":"Unsupported parameter: 'reasoning.effort' is not supported with this model.","param":"reasoning.effort","code":"unsupported_parameter"}}"#

    private func probe(_ replies: MockTransport.Reply..., chat: Bool = false) async throws -> (
        ReasoningEffortSupport, [HTTPRequest]
    ) {
        let transport = MockTransport(replies)
        let client = try testClient(transport)
        let support =
            chat
            ? try await client.chat.completions.reasoningEfforts(of: "m")
            : try await client.responses.reasoningEfforts(of: "m")
        return (support, transport.requests)
    }

    @Test func levelsAreReadFromTheRefusal() async throws {
        let (support, requests) = try await probe(.response(400, [:], [Self.radiance]))
        #expect(support == .levels([.off, .minimal, .low, .medium, .high, .xhigh]))
        #expect(requests.count == 1 && requests[0].url.path == "/v1/responses")
    }

    @Test func chatCompletionsAreAskedInTheirOwnWay() async throws {
        let (support, requests) = try await probe(.response(400, [:], [Self.radiance]), chat: true)
        #expect(support == .levels([.off, .minimal, .low, .medium, .high, .xhigh]))
        let body = try JSONDecoder().decode(JSONValue.self, from: try #require(requests[0].body))
        #expect(requests[0].url.path == "/v1/chat/completions")
        #expect(body["reasoning_effort"] == "unknown" && body["max_completion_tokens"] == 16)
    }

    /// What the API knows isn't what the model takes, so the model is asked about a level that exists.
    @Test func aListOfTheWholeAPIIsNotTheModels() async throws {
        let (support, requests) = try await probe(
            .response(400, [:], [Self.everyLevel]), .response(400, [:], [Self.ofTheModel]))
        #expect(support == .levels([.low, .medium, .high, .xhigh]))
        #expect(requests.count == 2)
        #expect(try await probe(.response(400, [:], [Self.everyLevel]), .response(200, [:], ["{}"])).0 == .unknown)
    }

    @Test(arguments: [
        (400, noSetting, ReasoningEffortSupport.unsupported),
        (400, #"{"error":{"message":"Unrecognized request argument supplied: reasoning_effort"}}"#, .unsupported),
        (
            400, #"{"error":{"message":"reasoning_effort must be one of low, medium, high"}}"#,
            .levels([.low, .medium, .high])
        ),
        (400, #"{"error":{"message":"Bad reasoning effort"}}"#, .unknown),
        (400, #"{"error":{"message":"The model is high on demand","param":"model"}}"#, .unknown),
        (401, #"{"error":{"message":"Incorrect API key"}}"#, .unknown),
        (404, "404 page not found", .unknown),
        (200, "{}", .unknown),
    ])
    func otherAnswers(status: Int, body: String, expected: ReasoningEffortSupport) async throws {
        #expect(try await probe(.response(status, [:], [body])).0 == expected)
    }

    @Test func aRefusedLevelIsToldFromOtherErrors() {
        func error(_ body: String, status: Int = 400) -> APIStatusError {
            APIStatusError(status: status, headers: [:], body: Data(body.utf8))
        }
        #expect(error(Self.ofTheModel).refusesReasoningEffort)
        #expect(error(Self.ofTheModel).reasoningEfforts(besides: .minimal) == [.low, .medium, .high, .xhigh])
        #expect(!error(Self.ofTheModel, status: 500).refusesReasoningEffort)
        #expect(
            !error(#"{"error":{"message":"Function tools with reasoning_effort are not supported."}}"#)
                .refusesReasoningEffort)
        #expect(!error(#"{"error":{"message":"Bad summary","param":"reasoning.summary"}}"#).refusesReasoningEffort)
    }

    @Test func radianceListsTheLevels() {
        let entry: JSONValue = [
            "id": "glimmer", "capabilities": ["image": true, "reasoning_efforts": ["none", "low", "xhigh"]],
        ]
        #expect(DetectedModel(entry)?.reasoningEfforts == [.off, .low, .xhigh])
        #expect(DetectedModel(["id": "m", "capabilities": ["vision"]])?.reasoningEfforts == nil)
    }
}
