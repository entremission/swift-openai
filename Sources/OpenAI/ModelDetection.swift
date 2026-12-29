import Foundation

extension OpenAIClient {
    /// The models that the server has.
    public var models: Models { Models(client: self) }
}

/// Lists models. Get it from `OpenAIClient.models`.
public struct Models: Sendable {
    let client: OpenAIClient

    /// Lists the models as the server describes them.
    public func list(options: OpenAIClient.RequestOptions = .init()) async throws -> ModelList {
        try await client.send("GET", "/models", options: options)
    }

    /// Lists the models with what can be found out about each.
    ///
    /// OpenAI's list has little more than names. Other servers add to it, each in its own way. When it says nothing of
    /// a model's context or images, this also asks the APIs of LM Studio and llama.cpp on the same host.
    public func detect(options: OpenAIClient.RequestOptions = .init()) async throws -> [DetectedModel] {
        var listOptions = options
        listOptions.timeout = options.timeout ?? .seconds(20)
        let body: JSONValue = try await client.send("GET", "/models", options: listOptions)
        guard let entries = body["data"]?.arrayValue else {
            throw OpenAIError.decoding(
                "The response is not a list of models.", body: (try? JSON.encode(body)) ?? Data())
        }
        var models = entries.compactMap { DetectedModel($0) }

        var nativeOptions = options
        nativeOptions.timeout = options.timeout ?? .seconds(10)
        // LM Studio lists only names here. Its own API has the context a model is loaded with.
        if models.contains(where: { $0.contextLength == nil }), let hints = try await lmStudio(nativeOptions) {
            for index in models.indices { hints[models[index].id].map { models[index].fill(from: $0) } }
        }
        // llama.cpp says whether it has loaded what a model needs to see images.
        if models.contains(where: { $0.acceptsImages == nil }),
            let vision = try await client.native("/props", options: nativeOptions)?["modalities"]?["vision"]?.boolValue
        {
            for index in models.indices where models[index].acceptsImages == nil {
                models[index].acceptsImages = vision
            }
        }
        return models
    }

    /// What LM Studio says of its models, by the name that `/models` uses. Nil for any other server.
    private func lmStudio(_ options: OpenAIClient.RequestOptions) async throws -> [String: DetectedModel]? {
        if let entries = try await client.native("/api/v1/models", options: options)?["models"]?.arrayValue {
            return Dictionary(entries.compactMap { DetectedModel(lmStudio: $0) }.map { ($0.id, $0) }) { $1 }
        }
        // Older versions.
        if let entries = try await client.native("/api/v0/models", options: options)?["data"]?.arrayValue {
            return Dictionary(entries.compactMap { DetectedModel(olderLMStudio: $0) }.map { ($0.id, $0) }) { $1 }
        }
        return nil
    }
}

/// A model, with what its server says of it. Nil means that the server didn't say.
public struct DetectedModel: Sendable, Hashable, Identifiable {
    public var id: String
    /// How many tokens fit in the model's context, as it is loaded now where the server says that.
    public var contextLength: Int?
    public var acceptsImages: Bool?
    /// The levels of reasoning effort that the model takes, in the server's order. Levels differ between models, and a
    /// server may refuse one that isn't listed.
    ///
    /// LM Studio lists a model that can only think or not as `off` (`none`) and `on`. The second is its own word for
    /// what the model does by default, so leave the effort out for it.
    public var reasoningEfforts: [ReasoningEffort]?
    /// The level that the model uses when a request sets none.
    public var defaultReasoningEffort: ReasoningEffort?

    public init(
        id: String, contextLength: Int? = nil, acceptsImages: Bool? = nil, reasoningEfforts: [ReasoningEffort]? = nil,
        defaultReasoningEffort: ReasoningEffort? = nil
    ) {
        self.id = id
        self.contextLength = contextLength
        self.acceptsImages = acceptsImages
        self.reasoningEfforts = reasoningEfforts
        self.defaultReasoningEffort = defaultReasoningEffort
    }

    /// An entry of `/models`.
    init?(_ entry: JSONValue) {
        guard let id = entry["id"]?.stringValue else { return nil }
        self.init(
            id: id,
            contextLength: Self.length([
                entry["context_length"], entry["context_window"], entry["max_context_length"], entry["meta"]?["n_ctx"],
                entry["max_model_len"],
            ]),
            acceptsImages: Self.images(entry),
            // OpenRouter's way, then Radiance's.
            reasoningEfforts: Self.efforts(
                entry["reasoning"]?["supported_efforts"] ?? entry["capabilities"]?["reasoning_efforts"]),
            defaultReasoningEffort: Self.effort(entry["reasoning"]?["default_effort"]))
    }

    init?(lmStudio entry: JSONValue) {
        guard let id = entry["key"]?.stringValue else { return nil }
        let loaded = entry["loaded_instances"]?.arrayValue?.map { $0["config"]?["context_length"] } ?? []
        let capabilities = entry["capabilities"]
        self.init(
            id: id, contextLength: Self.length(loaded + [entry["max_context_length"]]),
            acceptsImages: capabilities?["vision"]?.boolValue,
            reasoningEfforts: Self.efforts(capabilities?["reasoning"]?["allowed_options"]),
            defaultReasoningEffort: Self.effort(capabilities?["reasoning"]?["default"]))
    }

    init?(olderLMStudio entry: JSONValue) {
        guard let id = entry["id"]?.stringValue else { return nil }
        let images: Bool? =
            switch entry["type"]?.stringValue {
            case "vlm": true
            case "llm": false
            default: nil
            }
        self.init(
            id: id, contextLength: Self.length([entry["loaded_context_length"], entry["max_context_length"]]),
            acceptsImages: images)
    }

    /// Takes what this model lacks from another description of it.
    mutating func fill(from other: Self) {
        contextLength = contextLength ?? other.contextLength
        acceptsImages = acceptsImages ?? other.acceptsImages
        reasoningEfforts = reasoningEfforts ?? other.reasoningEfforts
        defaultReasoningEffort = defaultReasoningEffort ?? other.defaultReasoningEffort
    }

    private static func length(_ candidates: [JSONValue?]) -> Int? {
        candidates.lazy.compactMap { $0?.integerValue ?? $0?.stringValue.flatMap(Int.init) }.first { $0 > 0 }
    }

    private static func images(_ entry: JSONValue) -> Bool? {
        func mentionsImages(_ list: [JSONValue]) -> Bool {
            list.contains { ["image", "vision", "multimodal"].contains($0.stringValue?.lowercased()) }
        }
        let modalities = entry["architecture"]?["input_modalities"] ?? entry["input_modalities"]
        if let modalities = modalities?.arrayValue { return mentionsImages(modalities) }
        // A list of abilities that leaves images out doesn't say that there are none.
        return entry["capabilities"]?.arrayValue.map(mentionsImages) == true ? true : nil
    }

    private static func efforts(_ list: JSONValue?) -> [ReasoningEffort]? {
        list?.arrayValue?.compactMap(effort)
    }

    private static func effort(_ value: JSONValue?) -> ReasoningEffort? {
        value?.stringValue.map { $0 == "off" ? .off : ReasoningEffort(rawValue: $0) }
    }
}

/// Whether a server has the Responses API.
public enum ResponsesSupport: String, Sendable, Hashable, Codable {
    case supported
    case unsupported
    /// The server's answer didn't tell, for example because the API key was refused.
    case unknown
}

extension APIStatusError {
    /// Whether the server says that it has no Responses API, or not for this model. The same request may then work with
    /// Chat Completions.
    public var saysResponsesIsMissing: Bool {
        if Responses.support(status: status, body: body) == .unsupported { return true }
        let text = message.lowercased()
        return [.badRequest, .notFound].contains(kind)
            && (text.contains("chat/completions") || text.contains("not supported with the responses api"))
    }
}

extension Responses {
    /// Finds out whether the server has the Responses API, with a request too empty for any model to run.
    ///
    /// No server advertises this. One that has the API complains about what the request lacks, and one that doesn't
    /// complains about the path.
    public func support(options: OpenAIClient.RequestOptions = .init()) async throws -> ResponsesSupport {
        var options = options
        options.timeout = options.timeout ?? .seconds(10)
        let empty: [String: JSONValue] = [:]
        let (response, body) = try await client.exchange("POST", "/responses", body: empty, options: options)
        return Self.support(status: response.status, body: body)
    }

    static func support(status: Int, body: Data) -> ResponsesSupport {
        let json = try? JSONDecoder().decode(JSONValue.self, from: body)
        switch status {
        case 400, 422:
            return json?.objectValue == nil ? .unknown : .supported
        case 404:
            // Ollama may look for the model, which has no name here, before anything else.
            let error = APIStatusError(status: status, headers: [:], body: body)
            return json != nil && error.message.lowercased().contains("model") ? .supported : .unsupported
        case 405, 501:
            return .unsupported
        case 200..<300:
            // LM Studio answers unknown paths this way.
            return json?["error"].map { $0 != .null } == true ? .unsupported : .unknown
        default:
            return .unknown
        }
    }
}
