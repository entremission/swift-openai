import Foundation

enum RetryPolicy {
    /// Whether to retry a response with an error status.
    static func shouldRetry(_ error: APIStatusError) -> Bool {
        switch error.headers["x-should-retry"] {
        case "true": return true
        case "false": return false
        default: break
        }
        // A spent quota is a 429 too, and waiting doesn't bring it back.
        if error.kind == .quotaExceeded || error.kind == .contextLengthExceeded { return false }
        return error.status == 408 || error.status == 409 || error.status == 429 || error.status >= 500
    }

    /// How long to wait before retry number `retry`, counting from 0.
    static func delay(retry: Int, requested: TimeInterval?, jitter: Double = .random(in: 0.75...1)) -> Duration {
        if let requested, requested > 0 { return .seconds(min(requested, 4_294_967)) }
        return .seconds(min(0.5 * pow(2, Double(retry)), 8) * jitter)
    }
}

/// Reads how long a server asks to be left alone, from `retry-after-ms` or `retry-after` (seconds or a date).
enum RetryAfter {
    static func seconds(from headers: HTTPHeaders, now: Date) -> TimeInterval? {
        if let milliseconds = headers["retry-after-ms"].flatMap(number) { return milliseconds / 1000 }
        guard let value = headers["retry-after"]?.trimmingCharacters(in: .whitespaces) else { return nil }
        if let seconds = number(value) { return seconds }

        // Made each time: a formatter isn't safe to share, and this is read rarely.
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "EEE, dd MMM yyyy HH:mm:ss zzz"
        return formatter.date(from: value).map { max(0, $0.timeIntervalSince(now)) }
    }

    private static func number(_ text: String) -> Double? {
        Double(text.trimmingCharacters(in: .whitespaces)).flatMap { $0.isFinite && $0 >= 0 ? $0 : nil }
    }
}
