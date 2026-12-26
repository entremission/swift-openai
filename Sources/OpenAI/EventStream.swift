import Foundation

/// Splits a server-sent event stream into the text of its `data:` lines.
///
/// OpenAI and the servers that copy it put each event's JSON on one line, and its type inside the JSON. So each line is
/// an event by itself, which also reads streams that leave out blank lines, event names or the end of the last event.
/// It works on bytes, so chunks may split a line ending or a UTF-8 character.
struct DataLineDecoder {
    private var line: [UInt8] = []

    mutating func decode(_ chunk: Data) -> [String] {
        var events: [String] = []
        for byte in chunk {
            if byte == 0x0A || byte == 0x0D {
                if let event = endLine() { events.append(event) }
            } else {
                line.append(byte)
            }
        }
        return events
    }

    /// The last line, when the stream ended without a line ending.
    mutating func finish() -> [String] {
        endLine().map { [$0] } ?? []
    }

    private mutating func endLine() -> String? {
        defer { line.removeAll(keepingCapacity: true) }
        let prefix = Array("data:".utf8)
        guard line.starts(with: prefix) else { return nil }
        let text = String(decoding: line[prefix.count...], as: UTF8.self).trimmingCharacters(in: .whitespaces)
        return text.isEmpty ? nil : text
    }
}

/// The events of a streaming response, decoded as they arrive.
///
/// Iterate it once. Stopping early, or cancelling the task that reads it, closes the connection. An event that can't be
/// decoded throws, as does an error that the server sends.
public struct EventStream<Event: Decodable>: AsyncSequence, Sendable {
    /// The headers of the response.
    public var headers: HTTPHeaders { response.headers }
    /// The ID to quote to OpenAI support.
    public var requestID: String? { headers["x-request-id"] }
    /// What the server said is left of its rate limits.
    public var rateLimits: RateLimits? { RateLimits(headers: headers) }
    let response: HTTPResponse

    public func makeAsyncIterator() -> Iterator {
        Iterator(lines: DataLines(response: response))
    }

    public struct Iterator: AsyncIteratorProtocol {
        var lines: DataLines

        public mutating func next() async throws -> Event? {
            try await next(isolation: #isolation)
        }

        public mutating func next(isolation actor: isolated (any Actor)?) async throws -> Event? {
            guard let data = try await lines.next(isolation: actor) else { return nil }
            if let error = lines.error(in: data) { throw error }
            return try JSON.decode(Event.self, from: data)
        }
    }
}

/// The JSON of each event in a streaming response, up to `[DONE]` or the end.
struct DataLines {
    private let response: HTTPResponse
    private var chunks: HTTPResponse.Body.Iterator
    private var decoder = DataLineDecoder()
    private var pending: ArraySlice<String> = []
    private var isAtEnd = false

    init(response: HTTPResponse) {
        self.response = response
        chunks = response.body.makeAsyncIterator()
    }

    mutating func next(isolation actor: isolated (any Actor)?) async throws -> Data? {
        while true {
            if let text = pending.popFirst() {
                if text != "[DONE]" { return Data(text.utf8) }
                isAtEnd = true
                pending = []
            }
            if isAtEnd { return nil }
            if let chunk = try await chunks.next(isolation: actor) {
                pending = decoder.decode(chunk)[...]
            } else {
                // A cancelled AsyncThrowingStream ends as if it were complete.
                try Task.checkCancellation()
                pending = decoder.finish()[...]
                isAtEnd = pending.isEmpty
                if !isAtEnd, pending.first == "[DONE]" { return nil }
            }
        }
    }

    /// The error that an event is, if it is one.
    func error(in data: Data) -> OpenAIError? {
        // Quick to rule out, since nearly every event is something else.
        guard data.range(of: Data(#""error""#.utf8)) != nil,
            let json = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        let isError = json["type"] == "error" || (json["error"].map { $0 != .null } ?? false)
        return isError ? .status(self.error(data)) : nil
    }

    func error(_ body: Data) -> APIStatusError {
        APIStatusError(status: response.status, headers: response.headers, body: body)
    }
}
