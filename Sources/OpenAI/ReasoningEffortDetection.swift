import Foundation

/// What is known of the effort levels that a model takes.
public enum ReasoningEffortSupport: Sendable, Hashable {
    /// The levels, in the server's order.
    case levels([ReasoningEffort])
    /// The model takes no effort level.
    case unsupported
    /// The server's answer didn't tell, for example because it ignores the setting.
    case unknown
}

extension Responses {
    /// Finds out which effort levels a model takes with this API, for a server that doesn't list them.
    ///
    /// It asks for a level that doesn't exist, and goes by the refusal, which often names those that do. Nothing runs
    /// then. A server that ignores the setting writes a reply, which is limited to 16 tokens. A model may take other
    /// levels with Chat Completions.
    public func reasoningEfforts(
        of model: String, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ReasoningEffortSupport {
        try await client.probeEfforts("/responses", options: options) { effort in
            [
                "model": .string(model), "input": "Hi", "max_output_tokens": 16, "store": false,
                "reasoning": ["effort": .string(effort.rawValue)],
            ]
        }
    }
}

extension ChatCompletions {
    /// Finds out which effort levels a model takes with this API, for a server that doesn't list them. See
    /// `Responses.reasoningEfforts(of:options:)`.
    public func reasoningEfforts(
        of model: String, options: OpenAIClient.RequestOptions = .init()
    ) async throws -> ReasoningEffortSupport {
        try await client.probeEfforts("/chat/completions", options: options) { effort in
            [
                "model": .string(model), "messages": [["role": "user", "content": "Hi"]], "max_completion_tokens": 16,
                "reasoning_effort": .string(effort.rawValue),
            ]
        }
    }
}

extension OpenAIClient {
    fileprivate func probeEfforts(
        _ path: String, options: RequestOptions, body: (ReasoningEffort) -> JSONValue
    ) async throws -> ReasoningEffortSupport {
        var options = options
        options.timeout = options.timeout ?? .seconds(15)
        // A level that no API knows may be refused with all that the API knows, whichever model is asked. One that it
        // knows and few models have is refused for the model.
        for effort in ["unknown", .minimal] as [ReasoningEffort] {
            let (response, data) = try await exchange("POST", path, body: body(effort), options: options)
            guard !(200..<300).contains(response.status) else { return .unknown }
            let error = APIStatusError(status: response.status, headers: response.headers, body: data)
            if effort != .minimal, error.refusesReasoningEffort, error.code == "invalid_value" { continue }
            return error.effortSupport(refusing: effort)
        }
        return .unknown
    }
}

extension APIStatusError {
    /// Whether the server refused the request for its effort level, or for having one.
    ///
    /// Only true of requests that set one: without it, a model that needs an effort for something else may be refused in
    /// similar words.
    public var refusesReasoningEffort: Bool {
        guard [400, 422].contains(status) else { return false }
        if let param = param?.lowercased(), !param.isEmpty, param != "reasoning" { return param.contains("effort") }
        let text = message.lowercased()
        // Some models refuse tools together with an effort, which another level doesn't change.
        return text.contains("effort") && !text.contains("tool")
    }

    /// The effort levels that a refusal names, leaving out the one that was refused. Empty when it names none.
    public func reasoningEfforts(besides refused: ReasoningEffort) -> [ReasoningEffort] {
        guard refusesReasoningEffort else { return [] }
        let json = try? JSONDecoder().decode(JSONValue.self, from: body)
        if let listed = json?["error"]?["supported"]?.arrayValue, !listed.isEmpty {
            return listed.compactMap { $0.stringValue.map(ReasoningEffort.init(rawValue:)) }.filter { $0 != refused }
        }
        let known: [ReasoningEffort] = [.off, .minimal, .low, .medium, .high, .xhigh, .max]
        let quoted = message.matches(of: /['"`‘“]([a-z]+)['"`’”]/).map {
            ReasoningEffort(rawValue: String($0.output.1))
        }
        var levels = quoted.filter(known.contains)
        if levels.allSatisfy({ $0 == refused }) {
            levels = message.matches(of: /[a-z]+/).map { ReasoningEffort(rawValue: String($0.output)) }.filter(
                known.contains)
        }
        var seen: Set<ReasoningEffort> = [refused]
        return levels.filter { seen.insert($0).inserted }
    }

    func effortSupport(refusing refused: ReasoningEffort) -> ReasoningEffortSupport {
        guard refusesReasoningEffort else { return .unknown }
        let levels = reasoningEfforts(besides: refused)
        if !levels.isEmpty { return .levels(levels) }
        let text = message.lowercased()
        let isSettingRefused =
            ["unsupported_parameter", "unknown_parameter"].contains(code)
            || ["unsupported parameter", "unknown parameter", "unrecognized", "does not support", "extra inputs"]
                .contains { text.contains($0) }
        return isSettingRefused ? .unsupported : .unknown
    }
}
