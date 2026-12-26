import Foundation
import Testing

@testable import OpenAI

@Suite struct ResponsesTests {
    private let params = ResponseCreateParams(model: "m", store: false, input: "Hi")

    private let output: JSONValue = [
        ["type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"],
        [
            "type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": "commentary",
            "content": [["type": "output_text", "text": "Looking.", "annotations": []]],
        ],
        ["type": "hologram", "id": "h", "beam": 1],
        [
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{\"n\":2}",
            "status": "completed",
        ],
    ]

    private func json(_ value: some Encodable) throws -> JSONValue {
        try JSON.decode(JSONValue.self, from: JSON.encode(value))
    }

    private func stream(_ payloads: [String]) async throws -> ResponseStream {
        // Named events, as OpenAI sends them, without a [DONE].
        let body = payloads.map { "event: e\ndata: \($0)\n\n" }.joined()
        return try await testClient(MockTransport(.response(200, ["x-request-id": "r"], [body]))).responses
            .stream(params)
    }

    @Test func create() async throws {
        let body: JSONValue = [
            "id": "resp_1", "object": "response", "status": "completed", "output": output,
            "usage": ["input_tokens": 3, "output_tokens": 9, "output_tokens_details": ["reasoning_tokens": 5]],
        ]
        let transport = MockTransport(
            .response(200, [:], [String(decoding: try JSON.encode(body), as: UTF8.self)]))
        let response = try await testClient(transport).responses.create(params)
        #expect(response.outputText == "Looking.")
        #expect(response.functionCalls.map(\.callID) == ["call_1"])
        #expect(response.usage?.outputTokensDetails?.reasoningTokens == 5)
        #expect(response.status == .completed)
        let request = try #require(transport.requests.first)
        #expect(request.url.absoluteString == "https://x.test/v1/responses")
        #expect(
            String(decoding: request.body ?? Data(), as: UTF8.self) == #"{"input":"Hi","model":"m","store":false}"#)
    }

    @Test func requestsAreWritten() throws {
        let params = ResponseCreateParams(
            model: "m", tools: [.function(name: "f", parameters: ["type": "object"], strict: false)],
            reasoning: .init(effort: .low, summary: .auto), include: [.reasoningEncryptedContent], instructions: "S",
            input: .items([
                .user(parts: [.inputText(.init(text: "Look")), .inputImage(.init(imageURL: "data:x", detail: .auto))]),
                .assistant(text: "ok", phase: .commentary), .functionResult(id: "call_1", output: "done"),
            ]))
        let expected: JSONValue = [
            "model": "m", "instructions": "S", "reasoning": ["effort": "low", "summary": "auto"],
            "include": ["reasoning.encrypted_content"],
            "tools": [["type": "function", "name": "f", "parameters": ["type": "object"], "strict": false]],
            "input": [
                [
                    "type": "message", "role": "user",
                    "content": [
                        ["type": "input_text", "text": "Look"],
                        ["type": "input_image", "image_url": "data:x", "detail": "auto"],
                    ],
                ],
                ["type": "message", "role": "assistant", "content": "ok", "phase": "commentary"],
                ["type": "function_call_output", "call_id": "call_1", "output": "done"],
            ],
        ]
        #expect(try json(params) == expected)
    }

    /// Reasoning, and items this version doesn't know, must go back exactly as they came.
    @Test func outputGoesBackAsInputUnchanged() throws {
        let items = try JSON.decode([OutputItem].self, from: JSON.encode(output))
        let input = try items.map { try InputItem($0) }
        #expect(try json(input) == output)
        guard case .reasoning = input[0], case .outputMessage = input[1], case .unknown = input[2],
            case .functionCall = input[3]
        else {
            Issue.record("Unexpected items: \(input)")
            return
        }
    }

    @Test func streamsUntilTheResponseIsComplete() async throws {
        let stream = try await stream([
            #"{"type":"response.created","response":{"id":"r","status":"in_progress","error":null,"output":[]}}"#,
            #"{"type":"response.output_text.delta","item_id":"m","output_index":0,"content_index":0,"delta":"Hel"}"#,
            #"{"type":"response.reasoning_summary_text.delta","delta":"Hm","summary_index":0}"#,
            #"{"type":"response.brand_new","x":1}"#,
            #"{"type":"response.completed","response":{"id":"r","status":"completed","output":[]}}"#,
            #"{"type":"response.output_text.delta","delta":"never read"}"#,
        ])
        #expect(stream.requestID == "r")
        let events = try await stream.collect()
        #expect(events.count == 5)
        guard case .outputTextDelta(let text) = events[1], case .reasoningSummaryTextDelta(let summary) = events[2],
            case .unknown(let unknown) = events[3], case .completed = events[4]
        else {
            Issue.record("Unexpected events: \(events)")
            return
        }
        #expect(text.delta == "Hel" && summary.delta == "Hm")
        #expect(unknown["x"] == 1)
    }

    @Test func finalResponseHasTheOutput() async throws {
        let item = #"{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello"}]}"#
        let done = #"{"type":"response.output_item.done","output_index":0,"item":\#(item)}"#
        // From the last event, or from the finished items when a server leaves it out there.
        for output in [item, ""] {
            let last =
                #"{"type":"response.incomplete","response":{"id":"r","status":"incomplete","output":[\#(output)],"incomplete_details":{"reason":"max_output_tokens"}}}"#
            let response = try await stream([done, last]).finalResponse()
            #expect(response.outputText == "Hello")
            #expect(response.incompleteDetails?.reason == .maxOutputTokens)
        }
    }

    @Test func aStreamThatBreaksOffThrows() async throws {
        let delta = #"{"type":"response.output_text.delta","delta":"Hel"}"#
        for payloads in [[], [delta], [delta, "[DONE]"]] {
            await #expect(throws: OpenAIError.self) { try await stream(payloads).collect() }
            await #expect(throws: OpenAIError.self) { try await stream(payloads).finalResponse() }
        }
    }

    @Test(arguments: [
        #"{"type":"error","code":"rate_limit_exceeded","message":"Slow down","param":null}"#,
        #"{"type":"error","error":{"type":"rate_limit_error","message":"Slow down"}}"#,
        #"{"type":"response.failed","response":{"id":"r","output":[],"status":"failed","error":{"code":"rate_limit_exceeded","message":"Slow down"}}}"#,
        #"{"error":{"code":429,"message":"Slow down"}}"#,
    ])
    func errorsInTheStreamAreThrown(payload: String) async throws {
        let error = try await statusError { _ = try await stream([payload]).collect() }
        #expect(error.kind == .rateLimit)
        #expect(error.message == "Slow down")
        #expect(error.requestID == "r")
    }

    @Test func storedResponses() async throws {
        let empty = MockTransport.Reply.response(200, [:], [#"{"id":"r"}"#])
        let transport = MockTransport(empty, empty, empty, empty, .response(200, [:], [#"{"input_tokens":7}"#]), empty)
        let responses = try testClient(transport).responses
        _ = try await responses.retrieve("resp_1", include: [.reasoningEncryptedContent])
        try await responses.delete("a/../b?c")
        _ = try await responses.cancel("resp_1")
        _ = try await responses.inputItems("resp_1", after: "i", limit: 5)
        #expect(try await responses.countInputTokens(.init(model: "m", input: "Hi")).inputTokens == 7)
        _ = try await responses.compact(.init(model: "m", input: "Hi"))
        #expect(
            transport.requests.map { "\($0.method) \($0.url.absoluteString.dropFirst("https://x.test/v1".count))" }
                == [
                    "GET /responses/resp_1?include%5B%5D=reasoning.encrypted_content",
                    "DELETE /responses/a%2F..%2Fb%3Fc", "POST /responses/resp_1/cancel",
                    "GET /responses/resp_1/input_items?after=i&limit=5", "POST /responses/input_tokens",
                    "POST /responses/compact",
                ])
        for id in ["", ".", ".."] {
            await #expect(throws: OpenAIError.self) { try await responses.retrieve(id) }
        }
    }

    @Test(arguments: [
        (400, #"{"error":{"message":"Missing model"}}"#, ResponsesSupport.supported),
        (422, #"{"detail":[{"msg":"Field required"}]}"#, .supported),
        (404, #"{"error":{"message":"model '' not found"}}"#, .supported),
        (404, #"{"error":{"message":"Not Found","code":404}}"#, .unsupported),
        (404, "404 page not found", .unsupported),
        (404, "<html>No model here</html>", .unsupported),
        (405, #"{"detail":"Method Not Allowed"}"#, .unsupported),
        (200, #"{"error":"Unexpected endpoint or method. (POST /v1/responses)"}"#, .unsupported),
        (200, "{}", .unknown),
        (400, "<html>Bad gateway</html>", .unknown),
        (401, #"{"error":{"message":"No key"}}"#, .unknown),
        (429, "", .unknown),
        (500, #"{"error":{"message":"Oops"}}"#, .unknown),
    ])
    func supportIsFoundOut(status: Int, body: String, expected: ResponsesSupport) async throws {
        let transport = MockTransport(.response(status, [:], [body]))
        #expect(try await testClient(transport).responses.support() == expected)
        #expect(transport.requests.map(\.body) == [Data("{}".utf8)])
    }
}
