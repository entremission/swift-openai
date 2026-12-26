import Foundation
import Testing

@testable import OpenAI

@Suite struct TypeTests {
    private func decode<Value: Decodable>(_ json: JSONValue, as type: Value.Type = Value.self) throws -> Value {
        try JSON.decode(type, from: JSON.encode(json))
    }

    private func json(_ value: some Encodable) throws -> JSONValue {
        try JSON.decode(JSONValue.self, from: JSON.encode(value))
    }

    @Test func unknownValuesSurviveARoundTrip() throws {
        let source: JSONValue = [
            "id": "c", "object": "chat.completion", "model": "m", "vibes": "good",
            "choices": [
                ["index": 0, "finish_reason": "bored", "message": ["role": "assistant", "content": nil, "x": 1]]
            ],
        ]
        let completion: ChatCompletion = try decode(source)
        #expect(completion.choices.first?.finishReason == FinishReason(rawValue: "bored"))
        #expect(completion.additionalFields["vibes"] == "good")
        #expect(completion.message?.additionalFields["x"] == 1)
        #expect(try json(completion)["vibes"] == "good")
    }

    @Test func aMalformedOptionalFieldIsKeptRaw() throws {
        let source: JSONValue = ["type": "message", "role": "assistant", "content": [], "status": 7]
        let message: OutputMessage = try decode(source)
        #expect(message.status == nil)
        #expect(message.additionalFields == ["status": 7])
        #expect(try json(message) == source)
    }

    @Test func aKnownItemThatCannotBeReadIsKeptRaw() throws {
        let source: JSONValue = ["type": "function_call", "id": "f"]
        #expect(try decode(source, as: OutputItem.self) == .unknown(source))
    }

    @Test func nilIsOmittedAndAdditionalFieldsWin() throws {
        var params = ChatCompletionCreateParams(messages: [], model: "m", reasoningEffort: .low)
        #expect(try json(params) == ["messages": [], "model": "m", "reasoning_effort": "low"])
        params.additionalFields = ["reasoning_effort": "ultra", "top_k": 5]
        #expect(try json(params) == ["messages": [], "model": "m", "reasoning_effort": "ultra", "top_k": 5])
    }

    @Test func effortIsOpen() throws {
        #expect(try json(ReasoningEffort.off) == "none")
        #expect(try json(Reasoning(effort: "ultra")) == ["effort": "ultra"])
    }

    @Test func toolChoice() throws {
        let hosted = ToolChoiceParam.function(.init(name: "f"))
        #expect(try json(ToolChoiceParam.option(.noTools)) == "none")
        #expect(try json(hosted) == ["type": "function", "name": "f"])
        #expect(try decode("required", as: ChatCompletionToolChoiceOption.self) == .option(.required))
        #expect(try decode(["type": "file_search"], as: ToolChoiceParam.self) == .hosted(.init(type: .fileSearch)))
    }

    /// Messages may leave their type out, and so may references to items.
    @Test func inputItemsWithoutATypeAreToldApart() throws {
        #expect(
            try decode(["role": "user", "content": "Hi"], as: InputItem.self)
                == .message(.init(role: .user, content: "Hi")))
        guard case .itemReference(let reference) = try decode(["id": "msg_1"], as: InputItem.self) else {
            Issue.record("Not a reference")
            return
        }
        #expect(reference.id == "msg_1")
        #expect(try decode(["x": 1], as: InputItem.self) == .unknown(["x": 1]))
    }

    @Test func stringOrArrayUnions() throws {
        #expect(try decode("text", as: InputParam.self) == "text")
        #expect(
            try decode([["type": "compaction_trigger"]], as: InputParam.self) == .items([.compactionTrigger(.init())]))
        #expect(try decode(["a", "b"], as: StopConfiguration.self) == .array(["a", "b"]))
        #expect(try decode(5, as: StopConfiguration.self) == .unknown(5))
    }

    @Test func jsonValues() throws {
        let value: JSONValue = ["b": true, "i": 3, "d": 2.5, "w": 4.0, "s": "x", "a": [1], "o": ["k": nil]]
        #expect(value["b"]?.boolValue == true)
        #expect(value["i"]?.integerValue == 3 && value["i"]?.doubleValue == 3)
        #expect(value["d"]?.integerValue == nil && value["d"]?.doubleValue == 2.5)
        #expect(value["w"]?.integerValue == 4)
        #expect(value["a"]?.arrayValue == [1])
        #expect(value["o"]?.objectValue == ["k": .null])
        #expect(value["s"]?.boolValue == nil)
        #expect(try value["o"]?.decoded(as: [String: Int?].self) == ["k": nil])
    }
}
