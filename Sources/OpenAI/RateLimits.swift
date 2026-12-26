import Foundation

/// How much of a server's rate limits is left, as the `x-ratelimit-*` headers of a response say.
public struct RateLimits: Sendable, Hashable {
    public var remainingRequests: Int?
    public var remainingTokens: Int?
    public var requestsResetAt: Date?
    public var tokensResetAt: Date?

    public init(
        remainingRequests: Int? = nil, remainingTokens: Int? = nil, requestsResetAt: Date? = nil,
        tokensResetAt: Date? = nil
    ) {
        self.remainingRequests = remainingRequests
        self.remainingTokens = remainingTokens
        self.requestsResetAt = requestsResetAt
        self.tokensResetAt = tokensResetAt
    }

    /// Reads `x-ratelimit-remaining-requests`, `-tokens` and their `x-ratelimit-reset-*` partners. Plain
    /// `x-ratelimit-remaining` and `x-ratelimit-reset` are taken as requests. Nil when there are none of them.
    public init?(headers: HTTPHeaders, now: Date = Date()) {
        func value(_ name: String) -> String? { headers[name]?.trimmingCharacters(in: .whitespaces) }
        remainingRequests = (value("x-ratelimit-remaining-requests") ?? value("x-ratelimit-remaining"))
            .flatMap(Self.count)
        remainingTokens = value("x-ratelimit-remaining-tokens").flatMap(Self.count)
        requestsResetAt = (value("x-ratelimit-reset-requests") ?? value("x-ratelimit-reset"))
            .flatMap { Self.resetDate($0, now: now) }
        tokensResetAt = value("x-ratelimit-reset-tokens").flatMap { Self.resetDate($0, now: now) }
        if remainingRequests == nil, remainingTokens == nil, requestsResetAt == nil, tokensResetAt == nil {
            return nil
        }
    }

    /// When a limit that is used up resets, if one is: the later of the two.
    public var exhaustedResetAt: Date? {
        [remainingRequests == 0 ? requestsResetAt : nil, remainingTokens == 0 ? tokensResetAt : nil]
            .compactMap(\.self).max()
    }

    private static func count(_ text: String) -> Int? {
        Int(text) ?? Double(text).flatMap { Int(exactly: $0.rounded(.towardZero)) }
    }

    /// A reset given as a duration ("6m0s", "20ms"), as seconds, or as a Unix time.
    static func resetDate(_ text: String, now: Date) -> Date? {
        if let number = Double(text) {
            guard number.isFinite, number >= 0 else { return nil }
            // Nothing waits 30 years: a number this large is a moment. OpenRouter gives it in milliseconds.
            if number > 100_000_000_000 { return Date(timeIntervalSince1970: number / 1000) }
            return number > 1_000_000_000 ? Date(timeIntervalSince1970: number) : now.addingTimeInterval(number)
        }
        return duration(text).map(now.addingTimeInterval)
    }

    /// Reads a duration such as "1h2m3.5s".
    static func duration(_ text: String) -> TimeInterval? {
        let units = ["h": 3600, "m": 60, "s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9]
        var total: TimeInterval = 0
        var rest = Substring(text.lowercased())
        guard !rest.isEmpty else { return nil }
        while !rest.isEmpty {
            let digits = rest.prefix { $0.isNumber || $0 == "." }
            rest = rest.dropFirst(digits.count)
            let unit = rest.prefix(while: \.isLetter)
            rest = rest.dropFirst(unit.count)
            guard let number = Double(digits), let scale = units[String(unit)] else { return nil }
            total += number * scale
        }
        return total
    }
}
