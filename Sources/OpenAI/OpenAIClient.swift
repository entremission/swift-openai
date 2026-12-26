import Foundation

/// A client for the OpenAI API, and for servers that speak it.
public struct OpenAIClient: Sendable {
    /// OpenAI's own address.
    public static let defaultBaseURL = URL(string: "https://api.openai.com/v1")!
    /// How the client introduces itself unless told otherwise.
    public static let defaultUserAgent = "swift-openai/0.1.0"

    /// Settings for one request, which take precedence over the client's.
    public struct RequestOptions: Sendable {
        public var headers: HTTPHeaders
        public var query: [URLQueryItem]
        /// The longest time to wait without receiving any data.
        public var timeout: Duration?
        public var maxRetries: Int?

        public init(
            headers: HTTPHeaders = [:], query: [URLQueryItem] = [], timeout: Duration? = nil, maxRetries: Int? = nil
        ) {
            self.headers = headers
            self.query = query
            self.timeout = timeout
            self.maxRetries = maxRetries
        }
    }

    public let baseURL: URL
    public var timeout: Duration
    public var maxRetries: Int
    public var headers: HTTPHeaders
    /// Sent as `User-Agent`. Nil leaves it to the transport.
    public var userAgent: String?
    private let credential: Credential?
    private let transport: any HTTPTransport
    /// Waits before a retry. Tests replace it.
    var sleep: @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }

    /// Creates a client.
    ///
    /// - Parameters:
    ///   - apiKey: Nil or empty for a server that needs none, and then no `Authorization` header is sent.
    ///   - baseURL: The address that paths such as `/chat/completions` are added to, used as it is. It usually ends in
    ///     `/v1`. `baseURL(from:)` makes one from what a person typed.
    ///   - timeout: The longest time to wait without receiving any data.
    ///   - maxRetries: How often to retry a request that failed for a temporary reason.
    ///   - headers: Extra headers for every request. They take precedence over the client's own.
    public init(
        apiKey: String?, baseURL: URL = Self.defaultBaseURL, timeout: Duration = .seconds(600), maxRetries: Int = 2,
        headers: HTTPHeaders = [:], userAgent: String? = Self.defaultUserAgent,
        transport: any HTTPTransport = URLSessionTransport()
    ) throws {
        if let apiKey, !apiKey.utf8.allSatisfy({ (0x21...0x7E).contains($0) }) {
            throw OpenAIError.configuration("The API key has spaces, line breaks or non-ASCII characters.")
        }
        guard ["http", "https"].contains(baseURL.scheme?.lowercased()), baseURL.host != nil else {
            throw OpenAIError.configuration("The base URL must be an http or https URL with a host.")
        }
        credential = apiKey.flatMap { $0.isEmpty ? nil : Credential(value: $0) }
        self.baseURL = baseURL
        self.timeout = timeout
        self.maxRetries = maxRetries
        self.headers = headers
        self.userAgent = userAgent
        self.transport = transport
    }

    /// Creates a client from `OPENAI_API_KEY` and, when it is set, `OPENAI_BASE_URL`.
    public static func fromEnvironment(transport: any HTTPTransport = URLSessionTransport()) throws -> Self {
        try fromEnvironment(ProcessInfo.processInfo.environment, transport: transport)
    }

    static func fromEnvironment(_ environment: [String: String], transport: any HTTPTransport) throws -> Self {
        func variable(_ name: String) -> String? { environment[name].flatMap { $0.isEmpty ? nil : $0 } }
        let address = try variable("OPENAI_BASE_URL").map(baseURL(from:))
        guard let key = variable("OPENAI_API_KEY") else {
            // A server of one's own may need no key. OpenAI does.
            guard let address else { throw OpenAIError.configuration("OPENAI_API_KEY is not set.") }
            return try Self(apiKey: nil, baseURL: address, transport: transport)
        }
        return try Self(apiKey: key, baseURL: address ?? defaultBaseURL, transport: transport)
    }

    /// Makes a base URL from an address as people write it: spaces and slashes at the end are dropped, and a bare host
    /// such as `http://localhost:8000` gets the usual `/v1`.
    public static func baseURL(from text: String) throws -> URL {
        var address = text.trimmingCharacters(in: .whitespacesAndNewlines)
        while address.hasSuffix("/") { address.removeLast() }
        guard var components = URLComponents(string: address), components.scheme != nil,
            components.host?.isEmpty == false
        else { throw OpenAIError.configuration("\(text) is not a valid URL.") }
        if components.path.isEmpty { components.path = "/v1" }
        guard let url = components.url else { throw OpenAIError.configuration("\(text) is not a valid URL.") }
        return url
    }

    /// Sends a request and decodes its JSON response. Use it for endpoints that have no method of their own.
    ///
    /// `path` is added to the base URL, as in `/embeddings`.
    public func send<Response: Decodable>(
        _ method: String, _ path: String, body: (any Encodable & Sendable)? = nil, options: RequestOptions = .init(),
        as type: Response.Type = Response.self
    ) async throws -> Response {
        let request = try makeRequest(method, path, body: body, options: options)
        let data = try await perform(request, options: options) { try await $0.body.collect() }
        return try JSON.decode(type, from: data)
    }

    /// Sends a request and returns the events of its response as they arrive.
    ///
    /// Only the start of the response is covered by retries: a failure partway through a stream is thrown.
    public func stream<Event: Decodable>(
        _ method: String, _ path: String, body: (any Encodable & Sendable)? = nil, options: RequestOptions = .init(),
        of type: Event.Type = Event.self
    ) async throws -> EventStream<Event> {
        var request = try makeRequest(method, path, body: body, options: options)
        if options.headers["accept"] == nil, headers["accept"] == nil {
            request.headers["accept"] = "text/event-stream"
        }
        return EventStream(response: try await perform(request, options: options) { $0 })
    }

    private func makeRequest(
        _ method: String, _ path: String, body: (any Encodable & Sendable)?, options: RequestOptions
    ) throws -> HTTPRequest {
        guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: true) else {
            throw OpenAIError.configuration("The base URL is not valid.")
        }
        // Parsing encodes what a path can't hold. Setting such a path directly would stop the process.
        guard let target = URLComponents(string: path), target.scheme == nil, target.host == nil,
            target.percentEncodedPath.hasPrefix("/")
        else { throw OpenAIError.configuration("The path \(path) is not valid. It must start with a slash.") }
        let basePath = components.percentEncodedPath
        components.percentEncodedPath =
            (basePath.hasSuffix("/") ? String(basePath.dropLast()) : basePath) + target.percentEncodedPath

        var extra = URLComponents()
        extra.queryItems = options.query.isEmpty ? nil : options.query
        // Left as it is by URLComponents, but servers read it as a space.
        let items = extra.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        let queries = [components.percentEncodedQuery, target.percentEncodedQuery, items].compactMap { $0 }
        if !queries.isEmpty { components.percentEncodedQuery = queries.joined(separator: "&") }
        guard let url = components.url else { throw OpenAIError.configuration("The path \(path) is not valid.") }
        return try makeRequest(method, url, body: body, options: options)
    }

    private func makeRequest(
        _ method: String, _ url: URL, body: (any Encodable & Sendable)?, options: RequestOptions
    ) throws -> HTTPRequest {
        var fields = HTTPHeaders()
        if let credential { fields["authorization"] = "Bearer \(credential.value)" }
        if let userAgent { fields["user-agent"] = userAgent }
        if body != nil { fields["content-type"] = "application/json" }
        fields.merge(headers)
        fields.merge(options.headers)
        return HTTPRequest(
            method: method, url: url, headers: fields, body: try body.map { try JSON.encode($0) },
            timeout: options.timeout ?? timeout)
    }

    /// Asks the server for a path of its own, outside the API. Nil unless it answers with JSON and status 200.
    func native(_ path: String, options: RequestOptions) async throws -> JSONValue? {
        guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: true) else { return nil }
        components.path = path
        components.query = nil
        guard let url = components.url else { return nil }
        let request = try makeRequest("GET", url, body: nil, options: options)
        guard let response = try? await transport.send(request), response.status == 200,
            let data = try? await response.body.collect()
        else {
            try Task.checkCancellation()
            return nil
        }
        return try? JSON.decode(JSONValue.self, from: data)
    }

    /// Sends a request once and returns whatever comes back, error statuses included.
    func exchange(
        _ method: String, _ path: String, body: (any Encodable & Sendable)?, options: RequestOptions
    ) async throws -> (response: HTTPResponse, body: Data) {
        let response = try await transport.send(makeRequest(method, path, body: body, options: options))
        return (response, try await response.body.collect(upTo: 16_384))
    }

    /// Sends a request, with retries, and passes a successful response to `read`, whose failures are retried too.
    private func perform<Result>(
        _ request: HTTPRequest, options: RequestOptions, read: (HTTPResponse) async throws -> Result
    ) async throws -> Result {
        let maxRetries = options.maxRetries ?? maxRetries
        var retry = 0
        while true {
            var requested: TimeInterval?
            do {
                let response = try await transport.send(request)
                if (200..<300).contains(response.status) { return try await read(response) }
                // The status matters more than a failure to read the rest of the error.
                let body = (try? await response.body.collect(upTo: 16_384)) ?? Data()
                try Task.checkCancellation()
                let error = APIStatusError(status: response.status, headers: response.headers, body: body)
                requested = error.retryAfter
                throw OpenAIError.status(error)
            } catch let error as OpenAIError {
                let isTemporary =
                    switch error {
                    case .status(let error): RetryPolicy.shouldRetry(error)
                    case .connection, .timeout: true
                    case .configuration, .decoding: false
                    }
                guard isTemporary, retry < maxRetries else { throw error }
            }
            try await sleep(RetryPolicy.delay(retry: retry, requested: requested))
            retry += 1
        }
    }
}

/// Keeps the key out of logs that print or dump a client.
private struct Credential: Sendable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    let value: String
    var description: String { "<redacted>" }
    var debugDescription: String { description }
    var customMirror: Mirror { Mirror(self, children: []) }
}

extension HTTPResponse.Body {
    /// Reads the body, or its beginning if there is more than `limit`.
    func collect(upTo limit: Int = .max) async throws -> Data {
        var data = Data()
        for try await chunk in self {
            data += chunk
            if data.count >= limit { return data.prefix(limit) }
        }
        // A cancelled AsyncThrowingStream ends as if it were complete.
        try Task.checkCancellation()
        return data
    }
}
