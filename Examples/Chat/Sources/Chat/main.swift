// A terminal chat with streaming, visible thinking and one tool, over whichever API the server has.
//
//     OPENAI_API_KEY=... swift run Chat gpt-6-luna
//     OPENAI_BASE_URL=http://localhost:1234/v1 swift run Chat

import Foundation
import OpenAI

struct TimeInput: Decodable {
    var timeZone: String

    enum CodingKeys: String, CodingKey { case timeZone = "time_zone" }
}

struct ChatError: LocalizedError {
    var message: String
    var errorDescription: String? { message }
}

let toolName = "get_time"
let toolDescription = "Returns the current date and time in a time zone."
let toolParameters: [String: JSONValue] = [
    "type": "object",
    "properties": ["time_zone": ["type": "string", "description": "An IANA name, such as America/Montreal"]],
    "required": ["time_zone"],
    "additionalProperties": false,
]

/// Runs a call, and tells the model what went wrong if it can't be.
func result(of name: String, arguments: () throws -> TimeInput) -> String {
    do {
        guard name == toolName else { throw ChatError(message: "There is no tool named \(name).") }
        let input = try arguments()
        guard let timeZone = TimeZone(identifier: input.timeZone) else {
            throw ChatError(message: "\(input.timeZone) is not a known time zone.")
        }
        write("\n[tool] \(name) \(input.timeZone)")
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = timeZone
        formatter.dateFormat = "EEEE yyyy-MM-dd HH:mm"
        return formatter.string(from: Date())
    } catch {
        return "Error: \(error.localizedDescription)"
    }
}

func write(_ text: String) {
    FileHandle.standardOutput.write(Data(text.utf8))
}

/// Writes thinking and the answer as they arrive, with a heading where one turns into the other.
struct Printer {
    private var isThinking: Bool?

    mutating func write(_ text: String, thinking: Bool) {
        if thinking != isThinking { Chat.write(thinking ? "\n[thinking] " : "\n") }
        isThinking = thinking
        Chat.write(text)
    }
}

/// A conversation over the Responses API. The server is asked to store nothing, so all of it is sent each time.
struct ResponsesChat {
    let client: OpenAIClient
    let model: ModelID
    private(set) var input: [InputItem] = []

    init(client: OpenAIClient, model: ModelID) {
        self.client = client
        self.model = model
    }

    mutating func send(_ text: String) async throws {
        var input = input + [.user(text: text)]
        while true {
            let params = ResponseCreateParams(
                model: model,
                tools: [
                    .function(name: toolName, description: toolDescription, parameters: toolParameters, strict: true)
                ],
                include: [.reasoningEncryptedContent], store: false, input: .items(input))
            let reply = try await reply(to: params)
            guard reply.status == .completed || reply.functionCalls.isEmpty else {
                throw ChatError(message: "The reply was cut off in a tool call.")
            }
            input += try reply.output.map { try InputItem($0) }
            if reply.functionCalls.isEmpty { break }
            for call in reply.functionCalls {
                let output = result(of: call.name) { try call.decodedArguments() }
                input.append(.functionResult(id: call.callID, output: output))
            }
        }
        // Kept only now, so that a failed turn leaves the conversation as it was.
        self.input = input
    }

    private func reply(to params: ResponseCreateParams) async throws -> Response {
        var printer = Printer()
        for try await event in try await client.responses.stream(params) {
            switch event {
            case .reasoningSummaryTextDelta(let delta): printer.write(delta.delta, thinking: true)
            case .reasoningTextDelta(let delta): printer.write(delta.delta, thinking: true)
            case .outputTextDelta(let delta): printer.write(delta.delta, thinking: false)
            case .completed(let event): return event.response
            case .incomplete(let event): return event.response
            default: break
            }
        }
        throw CancellationError()
    }
}

/// The same over Chat Completions.
struct CompletionsChat {
    let client: OpenAIClient
    let model: ModelID
    private(set) var messages: [ChatCompletionMessageParam] = []

    init(client: OpenAIClient, model: ModelID) {
        self.client = client
        self.model = model
    }

    mutating func send(_ text: String) async throws {
        var messages = messages + [.user(text: text)]
        var isAnswered = false
        while !isAnswered {
            let params = ChatCompletionCreateParams(
                messages: messages, model: model,
                tools: [.function(name: toolName, description: toolDescription, parameters: toolParameters)])
            var printer = Printer()
            var text = ""
            var calls: [ChatCompletionMessageToolCall] = []
            for try await event in try await client.chat.completions.stream(params) {
                switch event {
                case .reasoning(let piece): printer.write(piece, thinking: true)
                case .text(let piece):
                    text += piece
                    printer.write(piece, thinking: false)
                case .textWasReasoning: text = ""
                case .toolCall(let call): calls.append(call)
                case .finished(.length?) where !calls.isEmpty:
                    throw ChatError(message: "The reply was cut off in a tool call.")
                default: break
                }
            }
            messages.append(.assistant(text: text, toolCalls: calls))
            for call in calls {
                let output = result(of: call.function?.name ?? "") { try call.decodedArguments() }
                messages.append(.toolResult(id: call.id ?? "", content: output))
            }
            isAnswered = calls.isEmpty
        }
        self.messages = messages
    }
}

func chat() async throws {
    let client = try OpenAIClient.fromEnvironment()
    let first = CommandLine.arguments.dropFirst().first
    guard let name = if let first { first } else { try await client.models.list().data.first?.id } else {
        throw ChatError(message: "The server lists no models.")
    }
    let model = ModelID(rawValue: name)
    let hasResponses = try await client.responses.support() == .supported
    var responses = ResponsesChat(client: client, model: model)
    var completions = CompletionsChat(client: client, model: model)

    write("Talking to \(name) over \(hasResponses ? "Responses" : "Chat Completions"). Press Control-D to quit.\n> ")
    while let line = readLine() {
        do {
            if hasResponses, !line.isEmpty {
                try await responses.send(line)
            } else if !line.isEmpty {
                try await completions.send(line)
            }
        } catch {
            write("\nError: \(error.localizedDescription)")
        }
        write("\n> ")
    }
}

try await chat()
