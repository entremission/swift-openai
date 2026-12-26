import Foundation
import Testing

@testable import OpenAI

func testClient(
    _ transport: MockTransport, key: String? = "k", base: String = "https://x.test/v1",
    sleeps: Recorder<Duration>? = nil
) throws -> OpenAIClient {
    var client = try OpenAIClient(apiKey: key, baseURL: URL(string: base)!, transport: transport)
    client.sleep = { sleeps?.add($0) }
    return client
}

func statusError(_ body: () async throws -> Void) async throws -> APIStatusError {
    do {
        try await body()
    } catch OpenAIError.status(let error) {
        return error
    }
    throw OpenAIError.configuration("Nothing was thrown")
}

@Suite struct ClientTests {
    let sleeps = Recorder<Duration>()

    @Test func requestIsBuilt() async throws {
        let transport = MockTransport(.response(200, [:], ["{\"ok\":", "true}"]))
        var client = try testClient(transport, base: "https://x.test/base/")
        client.headers = ["X-One": "client", "x-two": "client"]
        let body: JSONValue = ["model": "m", "b": [1, 2.5, nil], "a": "é/"]
        let options = OpenAIClient.RequestOptions(
            headers: ["x-two": "call"], query: [.init(name: "q", value: "a+b &c")], timeout: .seconds(5))
        let response: JSONValue = try await client.send("POST", "/embeddings", body: body, options: options)

        #expect(response == ["ok": true])
        let request = try #require(transport.requests.first)
        #expect(request.url.absoluteString == "https://x.test/base/embeddings?q=a%2Bb%20%26c")
        #expect(request.method == "POST")
        #expect(request.timeout == .seconds(5))
        #expect(request.headers["Authorization"] == "Bearer k")
        #expect(request.headers["content-type"] == "application/json")
        #expect(request.headers["user-agent"] == OpenAIClient.defaultUserAgent)
        #expect(request.headers["x-one"] == "client")
        #expect(request.headers["x-two"] == "call")
        #expect(String(decoding: request.body ?? Data(), as: UTF8.self) == #"{"a":"é/","b":[1,2.5,null],"model":"m"}"#)
    }

    @Test(arguments: [nil, ""]) func noKeyMeansNoAuthorization(key: String?) async throws {
        let transport = MockTransport(.response(200, [:], ["{}"]))
        var client = try testClient(transport, key: key)
        client.userAgent = nil
        let _: JSONValue = try await client.send("GET", "/models")
        #expect(transport.requests.first?.headers.map(\.name) == [])
    }

    @Test(arguments: [
        ("/models?limit=1", "https://x.test/v1/models?limit=1&q=a%2Bb"),
        ("/files/a b", "https://x.test/v1/files/a%20b?q=a%2Bb"),
        ("/files/a%20b", "https://x.test/v1/files/a%20b?q=a%2Bb"),
        ("/files/100%", "https://x.test/v1/files/100%25?q=a%2Bb"),
        ("/files/é", "https://x.test/v1/files/%C3%A9?q=a%2Bb"),
    ])
    func unusualPathsAreEncoded(path: String, expected: String) async throws {
        let transport = MockTransport(.response(200, [:], ["{}"]))
        let options = OpenAIClient.RequestOptions(query: [.init(name: "q", value: "a+b")])
        let _: JSONValue = try await testClient(transport).send("GET", path, options: options)
        #expect(transport.requests.first?.url.absoluteString == expected)
    }

    @Test(arguments: ["models", "", "//other.test/models", "https://other.test/models"])
    func pathsThatLeaveTheBaseURLThrow(path: String) async throws {
        let transport = MockTransport(.response(200, [:], ["{}"]))
        await #expect(throws: OpenAIError.self) {
            let _: JSONValue = try await testClient(transport).send("GET", path)
        }
        #expect(transport.requests.isEmpty)
    }

    @Test func baseURLsAreReadAsPeopleTypeThem() throws {
        func read(_ text: String) throws -> String { try OpenAIClient.baseURL(from: text).absoluteString }
        #expect(try read("https://api.openai.com/v1/") == "https://api.openai.com/v1")
        #expect(try read(" http://host:8000 ") == "http://host:8000/v1")
        #expect(try read("https://x.test/api/openai") == "https://x.test/api/openai")
        for text in ["not a url", "", "localhost:8000", "http://"] {
            #expect(throws: OpenAIError.self) { try OpenAIClient.baseURL(from: text) }
        }
    }

    @Test func environment() async throws {
        func sent(_ environment: [String: String]) async throws -> HTTPRequest? {
            let transport = MockTransport(.response(200, [:], ["{}"]))
            let _: JSONValue = try await OpenAIClient.fromEnvironment(environment, transport: transport)
                .send("GET", "/models")
            return transport.requests.first
        }
        let both = try await sent(["OPENAI_API_KEY": "key", "OPENAI_BASE_URL": "http://localhost:1234"])
        #expect(both?.headers["authorization"] == "Bearer key")
        #expect(both?.url.absoluteString == "http://localhost:1234/v1/models")
        #expect(try await sent(["OPENAI_API_KEY": "key"])?.url.absoluteString == "https://api.openai.com/v1/models")
        #expect(try await sent(["OPENAI_BASE_URL": "http://localhost:1234"])?.headers["authorization"] == nil)
        await #expect(throws: OpenAIError.self) { try await sent(["OPENAI_API_KEY": ""]) }
    }

    @Test func invalidSettingsThrow() {
        for key in ["a\nb", "a b", "é"] {
            #expect(throws: OpenAIError.self) { try OpenAIClient(apiKey: key, transport: MockTransport()) }
        }
        for base in ["x.test", "ftp://x.test", "/v1"] {
            #expect(throws: OpenAIError.self) {
                try OpenAIClient(apiKey: nil, baseURL: URL(string: base)!, transport: MockTransport())
            }
        }
    }

    @Test func keyIsNotPrinted() throws {
        let client = try OpenAIClient(apiKey: "secret-key", transport: MockTransport())
        var dumped = ""
        dump(client, to: &dumped)
        #expect(!dumped.contains("secret-key"))
        #expect(!"\(client) \(String(reflecting: client))".contains("secret-key"))
    }

    @Test func retriesThenSucceeds() async throws {
        let transport = MockTransport(
            .response(503, ["retry-after": "3"]), .failure(.timeout),
            .response(200, [:], ["{\"cut"], failure: .connection("reset")), .response(200, [:], ["1"]))
        var client = try testClient(transport, sleeps: sleeps)
        client.maxRetries = 3
        #expect(try await client.send("GET", "/", as: JSONValue.self) == 1)
        #expect(transport.requests.count == 4)
        #expect(sleeps.values.count == 3)
        #expect(sleeps.values.first == .seconds(3))
    }

    @Test func givesUpAfterMaxRetries() async throws {
        let transport = MockTransport(.response(500), .response(500), .response(503))
        let error = try await statusError { _ = try await testClient(transport).send("GET", "/", as: JSONValue.self) }
        #expect(error.kind == .overloaded)
        #expect(transport.requests.count == 3)
    }

    @Test func retriesCanBeOff() async throws {
        let transport = MockTransport(.response(500), .response(200, [:], ["1"]))
        let options = OpenAIClient.RequestOptions(maxRetries: 0)
        _ = try await statusError {
            _ = try await testClient(transport).send("GET", "/", options: options, as: JSONValue.self)
        }
        #expect(transport.requests.count == 1)
    }

    @Test func otherErrorsOfATransportArePassedOn() async throws {
        struct Broken: HTTPTransport {
            func send(_ request: HTTPRequest) async throws -> HTTPResponse { throw URLError(.networkConnectionLost) }
        }
        let client = try OpenAIClient(apiKey: nil, transport: Broken())
        await #expect(throws: URLError.self) { try await client.send("GET", "/", as: JSONValue.self) }
    }

    @Test func retryDecision() {
        func retries(_ status: Int, _ headers: HTTPHeaders = [:], _ body: String = "") -> Bool {
            RetryPolicy.shouldRetry(APIStatusError(status: status, headers: headers, body: Data(body.utf8)))
        }
        #expect([408, 409, 429, 500, 529].allSatisfy { retries($0) })
        #expect([301, 400, 401, 404, 413, 422].allSatisfy { !retries($0) })
        #expect(retries(400, ["x-should-retry": "true"]))
        #expect(!retries(500, ["x-should-retry": "false"]))
        #expect(!retries(429, [:], #"{"error":{"message":"No","code":"insufficient_quota"}}"#))
    }

    @Test func retryDelay() {
        func delay(_ retry: Int, _ requested: TimeInterval?) -> Duration {
            RetryPolicy.delay(retry: retry, requested: requested, jitter: 1)
        }
        #expect([0, 1, 4, 5, 2000].map { delay($0, nil) } == [0.5, 1, 8, 8, 8].map { .seconds($0) })
        #expect(delay(0, 1.5) == .milliseconds(1500))
        #expect(delay(0, 0) == .milliseconds(500))
    }

    @Test func rateLimitsAreRead() throws {
        let now = Date(timeIntervalSince1970: 0)
        let limits = try #require(
            RateLimits(
                headers: [
                    "X-RateLimit-Remaining-Requests": "0", "x-ratelimit-reset-requests": "6m0s",
                    "x-ratelimit-remaining-tokens": "1500", "x-ratelimit-reset-tokens": "20ms",
                ], now: now))
        #expect(limits.remainingRequests == 0)
        #expect(limits.remainingTokens == 1500)
        #expect(limits.requestsResetAt == now.addingTimeInterval(360))
        #expect(limits.tokensResetAt == now.addingTimeInterval(0.02))
        #expect(limits.exhaustedResetAt == now.addingTimeInterval(360))
        #expect(
            RateLimits(headers: ["x-ratelimit-remaining": "0", "x-ratelimit-reset": "2"], now: now)?
                .exhaustedResetAt == now.addingTimeInterval(2))
        #expect(RateLimits(headers: ["content-type": "text/plain"], now: now) == nil)

        #expect(RateLimits.duration("1h2m3.5s") == 3723.5)
        #expect(RateLimits.duration("soon") == nil)
        #expect(RateLimits.resetDate("12", now: now) == now.addingTimeInterval(12))
        #expect(RateLimits.resetDate("1700000000", now: now) == Date(timeIntervalSince1970: 1_700_000_000))
        #expect(RateLimits.resetDate("1700000000000", now: now) == Date(timeIntervalSince1970: 1_700_000_000))
        #expect(RateLimits.resetDate("-1", now: now) == nil)
    }
}
