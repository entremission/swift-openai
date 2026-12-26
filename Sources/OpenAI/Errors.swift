import Foundation

public enum OpenAIError: Error, Sendable {
    /// The client was set up with missing or invalid values.
    case configuration(String)
    /// The server returned an error, in its response or partway through a stream.
    case status(APIStatusError)
    /// The request or response failed in transit.
    case connection(String)
    /// No data arrived within the timeout.
    case timeout
    /// A response didn't have the expected shape.
    case decoding(String, body: Data)
}

extension OpenAIError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .configuration(let message): message
        case .status(let error): error.description
        case .connection(let message): "Connection error: \(message)"
        case .timeout: "The request timed out."
        case .decoding(let message, _): "The response could not be decoded: \(message)"
        }
    }
}

/// An error that a server reported.
public struct APIStatusError: Error, Sendable, CustomStringConvertible {
    public enum Kind: Sendable, Hashable {
        case badRequest, authentication, permissionDenied, notFound, requestTimeout, conflict, unprocessableEntity
        /// Too many requests for now. `retryAfter` may say how long to wait.
        case rateLimit
        /// The account's quota or credit is used up, which waiting doesn't change.
        case quotaExceeded
        /// The request is longer than the model's context.
        case contextLengthExceeded
        case internalServer
        /// The server is busy or briefly unavailable.
        case overloaded
        case other
    }

    /// The HTTP status. It is 200 for an error sent partway through a stream; use `kind` to tell errors apart.
    public let status: Int
    public let headers: HTTPHeaders
    public let body: Data
    /// What went wrong, or the body itself when it has no message.
    public let message: String
    /// The server's name for the error, such as `insufficient_quota`. Some servers send a number.
    public let code: String?
    /// The kind of error in the server's words, such as `invalid_request_error`.
    public let type: String?
    /// The request parameter that the error is about.
    public let param: String?
    public let kind: Kind
    /// How many seconds the server asks to be left alone, from the headers or the body.
    public let retryAfter: TimeInterval?
    /// The ID to quote to OpenAI support.
    public var requestID: String? { headers["x-request-id"] }

    /// Reads an error response. `now` is what a `retry-after` date is counted from.
    public init(status: Int, headers: HTTPHeaders, body: Data, now: Date = Date()) {
        self.status = status
        self.headers = headers
        self.body = body

        var json = try? JSONDecoder().decode(JSONValue.self, from: body)
        // Gemini wraps the same body in a list.
        if case .array(let list)? = json { json = list.first }
        // A failed response holds its error, and an `error` event of a stream is one.
        let inner = json?["response"]?["error"] ?? json?["error"]
        let error = inner?.objectValue == nil && json?["type"] == "error" ? json : inner
        let text = String(decoding: body, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        message = error?["message"]?.stringValue ?? error?.stringValue ?? text
        code = error?["code"].flatMap { $0.stringValue ?? $0.integerValue.map(String.init) }
        type = error?["type"]?.stringValue
        param = error?["param"]?.stringValue

        let bodyDelay = error?["details"]?.arrayValue?.lazy.compactMap { Self.seconds($0["retryDelay"]) }.first
        // Without `retry-after`, the rate limits may say when the one that is used up resets.
        retryAfter =
            RetryAfter.seconds(from: headers, now: now)
            ?? RateLimits(headers: headers, now: now)?.exhaustedResetAt.map { max(0, $0.timeIntervalSince(now)) }
            // Written in whole seconds, rounded down, so one more is needed not to be early.
            ?? bodyDelay.map { $0 + 1 }
        // Some servers put the status of an error sent in a stream in its code.
        let effective = (200..<300).contains(status) ? code.flatMap(Int.init) ?? status : status
        kind = Self.kind(status: effective, code: code, type: type, message: message, bodyDelay: bodyDelay)
    }

    public var description: String {
        var text = "\(status) \(message.prefix(500))"
        if let code { text += " (code: \(code))" }
        if let requestID { text += " (request ID: \(requestID))" }
        return text
    }

    /// A duration written as `17s`, from Google's `RetryInfo`.
    private static func seconds(_ value: JSONValue?) -> TimeInterval? {
        guard let text = value?.stringValue, text.hasSuffix("s"), let seconds = Double(text.dropLast()),
            seconds.isFinite, seconds >= 0
        else { return nil }
        return seconds
    }
}

// MARK: - Telling errors apart

extension APIStatusError {
    /// Codes and types that mean the account has run out, not that it is sending too fast.
    private static let quotaMarkers: Set<String> = [
        "insufficient_quota", "billing_hard_limit_reached", "billing_not_active", "insufficient_credits",
        "insufficient_balance", "credits_exhausted",
    ]

    /// How servers say that a request is longer than the model's context. There is no one code for it, so this has
    /// the wordings of OpenAI, OpenRouter, vLLM, llama.cpp, LM Studio, Ollama, Gemini, Groq, Mistral, xAI and others.
    private static let contextMarkers = [
        "context_length_exceeded", "context length exceeded", "model_context_window_exceeded",
        "maximum context length", "exceeds the context window", "exceeds the available context size",
        "greater than the context length", "exceeds the context length", "context length is only",
        "exceeded context length", "exceeded max context length", "context window exceeds limit",
        "exceeded model token limit", "prompt is too long", "input is too long", "maximum prompt length",
        "reduce the length of the messages", "request entity too large",
    ]

    /// The longest wait in an error's body that still means a limit on the rate. Gemini words every 429 as a spent
    /// quota, and only the wait tells a limit per minute from one per day.
    private static let longestRateLimit: TimeInterval = 3600

    private static func kind(
        status: Int, code: String?, type: String?, message: String, bodyDelay: TimeInterval?
    ) -> Kind {
        let names = [code, type].compactMap { $0?.lowercased() }
        let text = message.lowercased()
        let passesSoon = status == 429 && bodyDelay.map { $0 <= longestRateLimit } == true
        if status == 402 || names.contains(where: quotaMarkers.contains) || (!passesSoon && soundsLikeQuota(text)) {
            return .quotaExceeded
        }
        if status == 413 || (status != 429 && saysContextIsFull(names, text)) { return .contextLengthExceeded }

        switch status {
        case 400: return .badRequest
        case 401: return .authentication
        case 403: return .permissionDenied
        case 404: return .notFound
        case 408: return .requestTimeout
        case 409: return .conflict
        case 422: return .unprocessableEntity
        case 429: return .rateLimit
        case 502, 503, 504, 529: return .overloaded
        case 500...: return .internalServer
        case 200..<300: return kindFromNames(names)
        default: return .other
        }
    }

    /// Some servers say so only in words. "Quota" alone isn't enough: limits per minute use it too.
    private static func soundsLikeQuota(_ text: String) -> Bool {
        ["insufficient_quota", "billing", "credit balance", "insufficient credits"].contains(where: text.contains)
    }

    private static func saysContextIsFull(_ names: [String], _ text: String) -> Bool {
        if (names + [text]).contains(where: { text in contextMarkers.contains(where: text.contains) }) { return true }
        // Gemini: "The input token count (…) exceeds the maximum number of tokens allowed (…)."
        return text.contains("input token count") && text.contains("exceeds the maximum")
    }

    /// For errors sent in a stream, whose status says nothing.
    private static func kindFromNames(_ names: [String]) -> Kind {
        for name in names {
            switch name {
            case "rate_limit_exceeded", "rate_limit_error", "too_many_requests": return .rateLimit
            case "server_is_overloaded", "overloaded", "overloaded_error", "slow_down": return .overloaded
            case "server_error", "internal_error", "model_error": return .internalServer
            case "invalid_request_error", "invalid_request", "invalid_prompt": return .badRequest
            case "not_found", "not_found_error": return .notFound
            default: continue
            }
        }
        return .other
    }
}
