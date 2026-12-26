import Foundation

/// Separates thinking from the answer in streamed text, for servers that leave a reasoning model's thinking in it as
/// `<think>…</think>`.
///
/// Only a `<think>` at the start opens thinking; one later in the answer is text, and so is any `</think>` after it.
/// Some chat templates open the tag in the prompt, so the output has only the closing tag. When that arrives first,
/// all the text so far was thinking, which `.textWasReasoning` says. Tags split across chunks are held back until they
/// can be told apart.
struct ThinkTagSplitter {
    private enum State {
        /// Nothing but white space yet.
        case start
        case thinking
        case text
    }

    private static let open = "<think>"
    private static let close = "</think>"

    private var state = State.start
    /// Text held back because it may be the start of a tag.
    private var pending = ""
    /// Whether a `</think>` with no `<think>` before it would still mean that the text so far was thinking.
    private var closeMayBeOrphan = true
    /// Drops the white space that a model puts between its thinking and its answer.
    private var dropsLeadingWhitespace = false

    /// Once a tool call has been made, a stray `</think>` is ordinary text.
    mutating func noteToolCall() {
        closeMayBeOrphan = false
    }

    mutating func consume(_ chunk: String) -> [ChatCompletionStreamEvent] {
        var buffer = pending + chunk
        pending = ""
        var events: [ChatCompletionStreamEvent] = []
        while !buffer.isEmpty {
            let isDone =
                switch state {
                case .start: start(&buffer)
                case .thinking: think(&buffer, &events)
                case .text: answer(&buffer, &events)
                }
            if isDone { break }
        }
        return events.filter { $0 != .text("") && $0 != .reasoning("") }
    }

    /// Releases whatever was held back. Call once the stream ends.
    mutating func finish() -> [ChatCompletionStreamEvent] {
        defer { pending = "" }
        switch state {
        case .start: return pending.allSatisfy(\.isWhitespace) ? [] : [.text(pending)]
        case .thinking: return pending.isEmpty ? [] : [.reasoning(pending)]
        case .text: return pending.isEmpty ? [] : [.text(pending)]
        }
    }

    // Each of these reads part of the buffer, and returns true when the rest has to wait for more.

    private mutating func start(_ buffer: inout String) -> Bool {
        let trimmed = buffer.drop(while: \.isWhitespace)
        if trimmed.isEmpty || (Self.open.hasPrefix(trimmed) && trimmed.count < Self.open.count) {
            pending = buffer
            return true
        }
        if trimmed.hasPrefix(Self.open) {
            buffer = String(trimmed.dropFirst(Self.open.count))
            state = .thinking
            closeMayBeOrphan = false
        } else {
            state = .text
        }
        return false
    }

    private mutating func think(_ buffer: inout String, _ events: inout [ChatCompletionStreamEvent]) -> Bool {
        guard let close = buffer.range(of: Self.close) else {
            let held = Self.partialTagLength(at: buffer, tag: Self.close)
            events.append(.reasoning(String(buffer.dropLast(held))))
            pending = String(buffer.suffix(held))
            return true
        }
        events.append(.reasoning(String(buffer[..<close.lowerBound])))
        buffer = String(buffer[close.upperBound...])
        state = .text
        dropsLeadingWhitespace = true
        return false
    }

    private mutating func answer(_ buffer: inout String, _ events: inout [ChatCompletionStreamEvent]) -> Bool {
        if dropsLeadingWhitespace {
            buffer = String(buffer.drop(while: \.isWhitespace))
            if buffer.isEmpty { return true }
            dropsLeadingWhitespace = false
        }
        guard closeMayBeOrphan else {
            events.append(.text(buffer))
            return true
        }
        let close = buffer.range(of: Self.close)
        if let open = buffer.range(of: Self.open), open.lowerBound < (close?.lowerBound ?? buffer.endIndex) {
            // The answer talks about the tags; a later closing tag is part of it too.
            closeMayBeOrphan = false
            return false
        }
        guard let close else {
            let held = max(
                Self.partialTagLength(at: buffer, tag: Self.close), Self.partialTagLength(at: buffer, tag: Self.open))
            events.append(.text(String(buffer.dropLast(held))))
            pending = String(buffer.suffix(held))
            return true
        }
        events += [.text(String(buffer[..<close.lowerBound])), .textWasReasoning]
        buffer = String(buffer[close.upperBound...])
        closeMayBeOrphan = false
        dropsLeadingWhitespace = true
        return false
    }

    /// How many characters at the end of `text` could be the beginning of `tag`.
    private static func partialTagLength(at text: String, tag: String) -> Int {
        for length in stride(from: min(tag.count - 1, text.count), to: 0, by: -1)
        where tag.hasPrefix(text.suffix(length)) {
            return length
        }
        return 0
    }
}
