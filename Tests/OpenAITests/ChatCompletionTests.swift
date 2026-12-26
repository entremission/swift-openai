import Foundation
import Testing

@testable import OpenAI

func sse(_ payloads: [String], done: Bool = true) -> String {
    (payloads + (done ? ["[DONE]"] : [])).map { "data: \($0)\n\n" }.joined()
}

@Suite struct ChatCompletionTests {
    private let params = ChatCompletionCreateParams(messages: [.user(text: "Hi")], model: "m")

    private func events(_ chunks: [String], splitsThinkTags: Bool = true) async throws -> [ChatCompletionStreamEvent] {
        let transport = MockTransport(.response(200, [:], chunks))
        return try await testClient(transport).chat.completions
            .stream(params, splitsThinkTags: splitsThinkTags).collect()
    }

    private func call(_ id: String, _ name: String, _ arguments: String) -> ChatCompletionStreamEvent {
        .toolCall(.init(id: id, function: .init(name: name, arguments: arguments)))
    }

    @Test func create() async throws {
        let body = """
            {"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"tool_calls",
            "message":{"role":"assistant","content":"Hello","reasoning":"Hm","tool_calls":[{"id":"t","type":"function",
            "function":{"name":"f","arguments":"{\\"n\\":2}"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}
            """
        let transport = MockTransport(.response(200, [:], [body]))
        let completion = try await testClient(transport).chat.completions.create(params)
        #expect(completion.text == "Hello")
        #expect(completion.message?.reasoning == "Hm")
        #expect(completion.choices.first?.finishReason == .toolCalls)
        #expect(completion.usage?.promptTokens == 3)
        struct Arguments: Decodable, Equatable { var n: Int }
        #expect(try completion.toolCalls.first?.decodedArguments() == Arguments(n: 2))

        let request = try #require(transport.requests.first)
        #expect(request.url.absoluteString == "https://x.test/v1/chat/completions")
        #expect(
            String(decoding: request.body ?? Data(), as: UTF8.self)
                == #"{"messages":[{"content":"Hi","role":"user"}],"model":"m"}"#)
    }

    @Test func requestsAreWritten() throws {
        let params = ChatCompletionCreateParams(
            messages: [
                .system(text: "S"),
                .user(parts: [.text(.init(text: "Look")), .imageURL(.init(imageURL: .init(url: "data:x")))]),
                .assistant(text: nil, toolCalls: [.init(id: "t", function: .init(name: "f", arguments: "{}"))]),
                .toolResult(id: "t", content: "ok"),
            ], model: "m", reasoningEffort: .high, streamOptions: .init(includeUsage: true),
            tools: [.function(name: "f", description: "d", parameters: ["type": "object"])])
        let expected: JSONValue = [
            "model": "m", "reasoning_effort": "high", "stream_options": ["include_usage": true],
            "messages": [
                ["role": "system", "content": "S"],
                [
                    "role": "user",
                    "content": [
                        ["type": "text", "text": "Look"], ["type": "image_url", "image_url": ["url": "data:x"]],
                    ],
                ],
                [
                    "role": "assistant", "content": nil,
                    "tool_calls": [["id": "t", "type": "function", "function": ["name": "f", "arguments": "{}"]]],
                ],
                ["role": "tool", "tool_call_id": "t", "content": "ok"],
            ],
            "tools": [
                ["type": "function", "function": ["name": "f", "description": "d", "parameters": ["type": "object"]]]
            ],
        ]
        #expect(try JSON.decode(JSONValue.self, from: JSON.encode(params)) == expected)
    }

    @Test func streamAsksForAStream() async throws {
        let transport = MockTransport(.response(200, ["x-request-id": "r", "x-ratelimit-remaining": "3"], [sse([])]))
        let stream = try await testClient(transport).chat.completions.stream(params)
        #expect(stream.requestID == "r")
        #expect(stream.rateLimits?.remainingRequests == 3)
        let request = try #require(transport.requests.first)
        #expect(request.headers["accept"] == "text/event-stream")
        #expect(try JSON.decode(JSONValue.self, from: request.body ?? Data())["stream"] == true)
    }

    @Test func streamsTextAndUsage() async throws {
        let body = sse([
            #"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            #"{"choices":[{"delta":{"content":"Hel"}}]}"#,
            #"{"choices":[{"delta":{"content":"lo"}}]}"#,
            #"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            #"{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15,"cost":0.1}}"#,
        ])
        var usage = CompletionUsage(promptTokens: 12, completionTokens: 3, totalTokens: 15)
        usage.additionalFields = ["cost": 0.1]
        #expect(try await events([body]) == [.text("Hel"), .text("lo"), .usage(usage), .finished(.stop)])
    }

    @Test func chunksMayFallAnywhere() async throws {
        let body = Array(sse([#"{"choices":[{"delta":{"content":"né\#u{2028}e 👋"}}]}"#]).utf8)
        for size in [1, 2, 3, 7] {
            var decoder = DataLineDecoder()
            var lines: [String] = []
            for start in stride(from: 0, to: body.count, by: size) {
                lines += decoder.decode(Data(body[start..<min(start + size, body.count)]))
            }
            #expect(
                lines + decoder.finish() == ["{\"choices\":[{\"delta\":{\"content\":\"né\u{2028}e 👋\"}}]}", "[DONE]"])
        }
    }

    @Test(arguments: ["\n", "\r", "\r\n"]) func everyLineEndingWorks(ending: String) async throws {
        let lines = [
            ": ping", "", "event: x", #"data:{"choices":[{"delta":{"content":"ok"},"finish_reason":"length"}]}"#,
        ]
        // Without a [DONE], or even an end to the last line.
        #expect(try await events([lines.joined(separator: ending)]) == [.text("ok"), .finished(.length)])
    }

    @Test func unreadableChunksAreSkipped() async throws {
        let body = sse([
            #"{"choices":[{"delta":{"content":"a"}}]}"#, "{broken", #"{"choices":[{"finish_reason":null}]}"#,
            #"{"choices":[{"delta":{"content":"b"}}],"usage":{"prompt_tokens":1.5}}"#,
        ])
        #expect(try await events([body]) == [.text("a"), .text("b"), .finished(nil)])
    }

    @Test func onlyTheFirstChoiceIsReported() async throws {
        let body = sse([
            #"{"choices":[{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"x"}}]}"#,
            #"{"choices":[{"index":1,"delta":{"content":"y"},"finish_reason":"length"}]}"#,
            #"{"choices":[{"index":0,"delta":{"content":"b"},"finish_reason":"stop"}]}"#,
        ])
        #expect(try await events([body]) == [.text("a"), .text("b"), .finished(.stop)])
    }

    @Test func parallelToolCallsArePutTogether() async throws {
        let body = sse([
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"glob","arguments":""}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pat"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"grep","arguments":"{}"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"tern\":\"*\"}"}}]}}]}"#,
            #"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        ])
        #expect(
            try await events([body]) == [
                .toolCallStarted, call("a", "glob", #"{"pattern":"*"}"#), call("b", "grep", "{}"),
                .finished(.toolCalls),
            ])
    }

    /// The calls made from `pieces`, each the JSON of one entry of `tool_calls`, sent one to a chunk.
    private func calls(_ pieces: [String]) throws -> [ChatCompletionMessageToolCall] {
        var assembler = ToolCallAssembler()
        for piece in pieces {
            assembler.add(try JSON.decode(ChatCompletionMessageToolCallChunk.self, from: Data(piece.utf8)))
        }
        return assembler.take()
    }

    /// Gemini leaves the index out, sends each call whole, and signs the first only.
    @Test func callsWithoutAnIndexAreKeptApart() async throws {
        let first =
            #"{"extra_content":{"google":{"thought_signature":"Eq"}},"function":{"arguments":"{\"c\":1}","name":"w"},"id":"1","type":"function"}"#
        let second = #"{"function":{"arguments":"{\"c\":2}","name":"w"},"id":"2","type":"function"}"#
        let calls = try calls([first, second])
        #expect(calls.map(\.id) == ["1", "2"])
        #expect(calls.map(\.function?.arguments) == [#"{"c":1}"#, #"{"c":2}"#])
        #expect(calls[0].additionalFields == ["extra_content": ["google": ["thought_signature": "Eq"]]])
        #expect(calls[1].additionalFields.isEmpty)

        // It also says "stop" after calling tools.
        let body = sse([#"{"choices":[{"delta":{"tool_calls":[\#(first),\#(second)]},"finish_reason":"stop"}]}"#])
        #expect(try await events([body]).last == .finished(.toolCalls))
    }

    @Test(arguments: [
        #"{"function":{"arguments":"tern\":\"*\"}"}}"#,
        #"{"id":"c","function":{"name":"glob","arguments":"tern\":\"*\"}"}}"#,
        #"{"id":"d","function":{"name":"glob","arguments":"tern\":\"*\"}"}}"#,
    ])
    func piecesOfOneCallWithoutAnIndexAreJoined(rest: String) throws {
        let calls = try calls([#"{"id":"c","function":{"name":"glob","arguments":"{\"pat"}}"#, rest])
        #expect(calls.map(\.function?.arguments) == [#"{"pattern":"*"}"#])
    }

    @Test func oddCallsAreMadeUsable() throws {
        let calls = try calls([
            #"{"index":0,"id":"a","function":{"name":"glob","arguments":"{}"}}"#,
            #"{"index":0,"id":"b","function":{"name":"","arguments":""}}"#,
            #"{"index":1,"function":{"name":"grep"}}"#,
            #"{"index":2,"id":"n","function":{"name":"","arguments":""}}"#,
        ])
        #expect(calls.map(\.function?.name) == ["glob", "grep"])
        #expect(calls[0].id == "b")
        #expect(calls[1].id?.hasPrefix("call_") == true)
    }

    @Test func reasoningIsReadFromEitherField() async throws {
        let body = sse([
            #"{"choices":[{"delta":{"role":"assistant","content":null}}]}"#,
            #"{"choices":[{"delta":{"reasoning_content":"Hmm"}}]}"#,
            #"{"choices":[{"delta":{"reasoning":", yes."}}]}"#,
            #"{"choices":[{"delta":{"reasoning":{"effort":"high"},"content":"Yes."}}]}"#,
            #"{"choices":[{"delta":{"refusal":"No."}}]}"#,
        ])
        #expect(
            try await events([body])
                == [.reasoning("Hmm"), .reasoning(", yes."), .text("Yes."), .refusal("No."), .finished(nil)])
    }

    @Test func thinkTagsAreSplitUnlessTurnedOff() async throws {
        let body = sse(
            ["<thi", "nk>Let me see.</th", "ink>  Done."].map { #"{"choices":[{"delta":{"content":"\#($0)"}}]}"# })
        #expect(try await events([body]) == [.reasoning("Let me see."), .text("Done."), .finished(nil)])
        let plain = try await events([body], splitsThinkTags: false)
        #expect(plain == [.text("<thi"), .text("nk>Let me see.</th"), .text("ink>  Done."), .finished(nil)])
    }

    @Test func anErrorInTheStreamIsThrown() async throws {
        let seen = Recorder<ChatCompletionStreamEvent>()
        let body = sse([
            #"{"choices":[{"delta":{"content":"a \"error\" b"}}],"error":null}"#,
            #"{"error":{"message":"Busy","code":503},"choices":[]}"#,
        ])
        let stream = try await testClient(MockTransport(.response(200, [:], [body]))).chat.completions.stream(params)
        let error = try await statusError { for try await event in stream { seen.add(event) } }
        #expect(seen.values == [.text(#"a "error" b"#)])
        #expect(error.kind == .overloaded)
    }

    @Test func aBrokenConnectionIsThrown() async throws {
        let transport = MockTransport(.response(200, [:], [sse(["{}"], done: false)], failure: .connection("reset")))
        let stream = try await testClient(transport).chat.completions.stream(params)
        await #expect(throws: OpenAIError.self) { try await stream.collect() }
    }

    @Test func chunksGiveEveryChoice() async throws {
        let body = sse([#"{"choices":[{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"x"}}]}"#])
        let chunks = try await testClient(MockTransport(.response(200, [:], [body]))).chat.completions.chunks(params)
        #expect(try await chunks.collect().flatMap(\.choices).map(\.delta?.content) == ["a", "x"])
    }
}

@Suite struct ThinkTagSplitterTests {
    private struct Split {
        var reasoning = ""
        var text = ""
        var events: [ChatCompletionStreamEvent] = []
    }

    private func split(_ chunks: [String], toolCallAfter: Int? = nil) -> Split {
        var splitter = ThinkTagSplitter()
        var result = Split()
        for (index, chunk) in chunks.enumerated() {
            result.events += splitter.consume(chunk)
            if index == toolCallAfter { splitter.noteToolCall() }
        }
        result.events += splitter.finish()
        for event in result.events {
            switch event {
            case .reasoning(let piece): result.reasoning += piece
            case .text(let piece): result.text += piece
            case .textWasReasoning:
                result.reasoning += result.text
                result.text = ""
            default: break
            }
        }
        return result
    }

    /// Every way of cutting `text` in two, and into single characters.
    private func cuts(of text: String) -> [[String]] {
        let characters = Array(text)
        return (0...characters.count).map { [String(characters[..<$0]), String(characters[$0...])] }
            + [characters.map(String.init)]
    }

    @Test func plainTextPassesThrough() {
        #expect(split(["Hello ", "there"]).events == [.text("Hello "), .text("there")])
    }

    @Test func aLeadingBlockIsSeparatedHoweverTheChunksFall() {
        for chunks in cuts(of: "  <think>Work it out: 17 × 23.</think>\n\nIt is **391**.") {
            #expect(split(chunks).reasoning == "Work it out: 17 × 23.", "\(chunks)")
            #expect(split(chunks).text == "It is **391**.", "\(chunks)")
        }
    }

    @Test func aClosingTagAloneEndsReasoning() {
        let stream = "Thinking without an opening tag.\n</think>\n\nThe answer."
        for chunks in cuts(of: stream) {
            #expect(split(chunks).reasoning == "Thinking without an opening tag.\n", "\(chunks)")
            #expect(split(chunks).text == "The answer.", "\(chunks)")
        }
        #expect(split([stream]).events.contains(.textWasReasoning))
    }

    @Test func tagsLaterInTheAnswerAreText() {
        let stream = "Models wrap thoughts in <think> tags.</think> Like that."
        for chunks in cuts(of: stream) { #expect(split(chunks).text == stream, "\(chunks)") }
        let afterReasoning = split(["<think>a</think>b ", "then </think> c"])
        #expect(afterReasoning.reasoning == "a")
        #expect(afterReasoning.text == "b then </think> c")
        let afterToolCall = split(["Calling a tool.", " </think> later"], toolCallAfter: 0)
        #expect(afterToolCall.reasoning.isEmpty)
        #expect(afterToolCall.text == "Calling a tool. </think> later")
    }

    @Test func nothingIsLostAtTheEnd() {
        #expect(split(["<think>Still going", "</thi"]).reasoning == "Still going</thi")
        #expect(split(["<thinking>"]).text == "<thinking>")
        #expect(split(["<thi"]).text == "<thi")
        #expect(split(["   "]).events.isEmpty)
        #expect(split(["Ends with <"]).text == "Ends with <")
    }
}
