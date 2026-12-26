import Foundation
import Testing

@testable import OpenAI

@Suite struct ModelTests {
    /// Answers by path, with a 404 for anything else.
    private struct Server: HTTPTransport {
        var replies: [String: String]
        let paths = Recorder<String>()

        func send(_ request: HTTPRequest) async throws -> HTTPResponse {
            paths.add(request.url.path())
            let reply = replies[request.url.path()]
            let (body, continuation) = HTTPResponse.Body.makeStream()
            continuation.yield(Data((reply ?? "").utf8))
            continuation.finish()
            return HTTPResponse(status: reply == nil ? 404 : 200, headers: [:], body: body)
        }
    }

    private func detect(_ replies: [String: String]) async throws -> (models: [DetectedModel], paths: [String]) {
        let server = Server(replies: replies)
        let client = try OpenAIClient(
            apiKey: nil, baseURL: URL(string: "http://localhost:1234/v1")!, maxRetries: 0, transport: server)
        return (try await client.models.detect(), server.paths.values)
    }

    private let bare = #"{"data":[{"id":"google/gemma-4-12b","object":"model"},{"id":"other","object":"model"}]}"#

    @Test func list() async throws {
        let transport = MockTransport(
            .response(200, [:], [#"{"object":"list","data":[{"id":"m","object":"model","owned_by":"o","x":1}]}"#]))
        let model = try await testClient(transport).models.list().data.first
        #expect(model?.id == "m")
        #expect(model?.ownedBy == "o")
        #expect(model?.additionalFields == ["x": 1])
    }

    @Test func contextIsFoundWhereverServersPutIt() async throws {
        let body = """
            {"data":[{"id":"llama","meta":{"n_ctx":196608}},{"id":"plain"},{"id":"router","context_length":8192},
            {"id":"vllm","max_model_len":4096.0},{"id":"zero","context_length":0,"context_window":"2048"},{"x":1}]}
            """
        let models = try await detect(["/v1/models": body]).models
        #expect(models.map(\.id) == ["llama", "plain", "router", "vllm", "zero"])
        #expect(models.map(\.contextLength) == [196_608, nil, 8192, 4096, 2048])
    }

    @Test func openRouterDescribesImagesAndEffort() async throws {
        let body = """
            {"data":[{"id":"a","context_length":1,"architecture":{"input_modalities":["text","image"]},
            "reasoning":{"supported_efforts":["high","medium","none"],"default_effort":"medium"}},
            {"id":"b","context_length":1,"architecture":{"input_modalities":["text"]},"reasoning":null}]}
            """
        let (models, paths) = try await detect(["/v1/models": body])
        #expect(models.map(\.acceptsImages) == [true, false])
        #expect(models.map(\.reasoningEfforts) == [[.high, .medium, .off], nil])
        #expect(models.map(\.defaultReasoningEffort) == [.medium, nil])
        // It said everything, so nothing else is asked.
        #expect(paths == ["/v1/models"])
    }

    @Test func lmStudioIsAskedForTheLoadedContext() async throws {
        let native = """
            {"models":[
              {"type":"llm","key":"google/gemma-4-12b","max_context_length":262144,
               "loaded_instances":[{"id":"x","config":{"context_length":65535,"parallel":4}}],
               "capabilities":{"vision":true,"reasoning":{"allowed_options":["off","low","high"],"default":"low"}}},
              {"type":"llm","key":"other","max_context_length":32768,"loaded_instances":[],
               "capabilities":{"vision":false,"reasoning":{"allowed_options":["off","on"],"default":"on"}}}
            ]}
            """
        let models = try await detect(["/v1/models": bare, "/api/v1/models": native]).models
        #expect(models.map(\.contextLength) == [65_535, 32_768])
        #expect(models.map(\.acceptsImages) == [true, false])
        #expect(models.map(\.reasoningEfforts) == [[.off, .low, .high], [.off, "on"]])
        #expect(models.map(\.defaultReasoningEffort) == [.low, "on"])
    }

    @Test func olderLMStudioIsAskedAnotherWay() async throws {
        let beta = """
            {"data":[
              {"id":"google/gemma-4-12b","type":"vlm","max_context_length":262144,"loaded_context_length":4096},
              {"id":"other","type":"llm","max_context_length":8192}
            ]}
            """
        let models = try await detect(["/v1/models": bare, "/api/v0/models": beta]).models
        #expect(models.map(\.contextLength) == [4096, 8192])
        #expect(models.map(\.acceptsImages) == [true, false])
    }

    @Test func llamaCppIsAskedAboutImages() async throws {
        let list = #"{"data":[{"id":"qwen","meta":{"n_ctx":131072}}]}"#
        let (models, paths) = try await detect([
            "/v1/models": list, "/props": #"{"modalities":{"vision":true}}"#, "/api/v1/models": #"{"models":[]}"#,
        ])
        #expect(models == [.init(id: "qwen", contextLength: 131_072, acceptsImages: true)])
        #expect(paths == ["/v1/models", "/props"])
    }

    @Test func otherServersLeaveThingsUnknown() async throws {
        #expect(try await detect(["/v1/models": bare]).models == [.init(id: "google/gemma-4-12b"), .init(id: "other")])
        await #expect(throws: OpenAIError.self) { try await detect(["/v1/models": #"{"ok":true}"#]) }
        await #expect(throws: OpenAIError.self) { try await detect([:]) }
    }
}

@Suite struct ResponsesMissingTests {
    @Test(arguments: [
        (404, "404 page not found", true),
        (405, "", true),
        (404, #"{"error":{"message":"Not Found"}}"#, true),
        (400, #"{"error":{"message":"This model is only supported in v1/chat/completions."}}"#, true),
        (404, #"{"error":{"message":"The model 'x' does not exist","code":"model_not_found"}}"#, false),
        (400, #"{"error":{"message":"Invalid value for 'input'."}}"#, false),
        (401, #"{"error":{"message":"Incorrect API key"}}"#, false),
        (500, "Oops, see v1/chat/completions", false),
    ])
    func isToldFromOtherErrors(status: Int, body: String, isMissing: Bool) {
        #expect(APIStatusError(status: status, headers: [:], body: Data(body.utf8)).saysResponsesIsMissing == isMissing)
    }
}
