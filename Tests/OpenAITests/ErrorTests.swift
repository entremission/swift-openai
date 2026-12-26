import Foundation
import Testing

@testable import OpenAI

@Suite struct ErrorTests {
    private func error(_ status: Int, _ body: String, headers: HTTPHeaders = [:]) -> APIStatusError {
        APIStatusError(status: status, headers: headers, body: Data(body.utf8), now: Date(timeIntervalSince1970: 0))
    }

    @Test func fieldsAreRead() {
        let body =
            #"{"error":{"message":"Bad","type":"invalid_request_error","param":"model","code":"model_not_found"}}"#
        let error = error(400, body, headers: ["X-Request-ID": "req_1"])
        #expect(error.kind == .badRequest)
        #expect(error.message == "Bad")
        #expect(error.type == "invalid_request_error")
        #expect(error.param == "model")
        #expect(error.description == "400 Bad (code: model_not_found) (request ID: req_1)")
    }

    @Test func otherShapesOfBodyAreRead() {
        // Gemini wraps the same body in a list, and gives a number as the code.
        let gemini = error(400, #"[{"error":{"code":400,"message":"Corrupted thought signature."}}]"#)
        #expect(gemini.message == "Corrupted thought signature.")
        #expect(gemini.code == "400")
        #expect(error(500, #"{"error":"Just words"}"#).message == "Just words")
        #expect(error(500, "<html>").message == "<html>")
        #expect(error(400, "[]").message == "[]")
        #expect(error(400, "").message == "")
    }

    @Test func statusesHaveKinds() {
        let expected: [Int: APIStatusError.Kind] = [
            400: .badRequest, 401: .authentication, 403: .permissionDenied, 404: .notFound, 408: .requestTimeout,
            409: .conflict, 418: .other, 422: .unprocessableEntity, 429: .rateLimit, 500: .internalServer,
            503: .overloaded, 529: .overloaded,
        ]
        for (status, kind) in expected { #expect(error(status, "Oops").kind == kind) }
    }

    @Test(arguments: [
        "This model's maximum context length is 8192 tokens. However, your messages resulted in 9000 tokens.",
        "the request exceeds the available context size, try increasing it",
        "The number of tokens to keep from the initial prompt is greater than the context length.",
        "prompt too long; exceeded max context length by 400 tokens",
        "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
        "Please reduce the length of the messages or completion.",
        "Your input exceeds the context window of this model.",
    ])
    func requestsThatAreTooLongAreKnownByTheirWords(message: String) {
        let body = #"{"error":{"message":"\#(message)"}}"#
        #expect(error(400, body).kind == .contextLengthExceeded)
        #expect(error(500, body).kind == .contextLengthExceeded)
        #expect(error(200, body).kind == .contextLengthExceeded)
        // A limit on the rate is never taken for this.
        #expect(error(429, body).kind == .rateLimit)
    }

    @Test func requestsThatAreTooLongAreKnownByCodeAndStatus() {
        let body = #"{"error":{"message":"Too many tokens.","code":"context_length_exceeded"}}"#
        #expect(error(400, body).kind == .contextLengthExceeded)
        #expect(error(413, "<html>Request Entity Too Large</html>").kind == .contextLengthExceeded)
        #expect(error(400, #"{"error":{"message":"Unknown parameter: foo"}}"#).kind == .badRequest)
    }

    @Test func aSpentQuotaIsNotARateLimit() {
        let rate = #"{"error":{"message":"Rate limit reached","type":"requests","code":"rate_limit_exceeded"}}"#
        #expect(error(429, rate, headers: ["Retry-After": "12"]).kind == .rateLimit)
        #expect(error(429, rate, headers: ["Retry-After": "12"]).retryAfter == 12)
        let quota = #"{"error":{"message":"You exceeded your current quota","code":"insufficient_quota"}}"#
        #expect(error(429, quota).kind == .quotaExceeded)
        #expect(error(402, #"{"error":{"message":"Add credits"}}"#).kind == .quotaExceeded)
        // Limits per minute mention quotas too, so the word alone doesn't decide.
        let perMinute = #"{"error":{"message":"Quota exceeded for requests per minute"}}"#
        #expect(error(429, perMinute).kind == .rateLimit)
    }

    /// Gemini words both the same way. Only the wait differs.
    @Test func geminisLimitPerMinuteIsNotItsLimitPerDay() {
        func body(_ delay: String) -> String {
            """
            [{"error":{"code":429,"message":"You exceeded your current quota, please check your billing details.",
            "details":[{"@type":"type.googleapis.com/google.rpc.Help","links":[]},
            {"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"\(delay)"}]}}]
            """
        }
        #expect(error(429, body("17s")).kind == .rateLimit)
        #expect(error(429, body("17s")).retryAfter == 18)
        #expect(error(429, body("17s"), headers: ["Retry-After": "5"]).retryAfter == 5)
        #expect(error(429, body("53297s")).kind == .quotaExceeded)
        #expect(error(429, body("soon")).kind == .quotaExceeded)
        #expect(error(429, #"{"error":{"message":"Check billing","details":"none"}}"#).kind == .quotaExceeded)
    }

    @Test func everyFormOfRetryAfterIsRead() {
        #expect(error(503, "", headers: ["retry-after-ms": "1500", "retry-after": "9"]).retryAfter == 1.5)
        #expect(error(429, "", headers: ["Retry-After": "Thu, 01 Jan 1970 00:00:30 GMT"]).retryAfter == 30)
        #expect(error(429, "", headers: ["Retry-After": "soon"]).retryAfter == nil)
        #expect(error(429, "", headers: ["Retry-After": "-1"]).retryAfter == nil)
        // Without it, the limits may still say when the one that is used up resets.
        let limits: HTTPHeaders = ["x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "7s"]
        #expect(error(429, "", headers: limits).retryAfter == 7)
    }

    @Test(arguments: [
        (#"{"error":{"message":"Busy","code":503}}"#, APIStatusError.Kind.overloaded),
        (#"{"error":{"message":"Slow","code":429}}"#, .rateLimit),
        (#"{"error":{"message":"Slow","type":"rate_limit_error"}}"#, .rateLimit),
        (#"{"type":"error","code":"server_error","message":"Oops"}"#, .internalServer),
        (#"{"type":"error","error":{"code":"insufficient_quota","message":"No"}}"#, .quotaExceeded),
        (#"{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"x"}}}"#, .rateLimit),
        (#"{"type":"response.failed","response":{"error":{"code":"invalid_prompt","message":"x"}}}"#, .badRequest),
        (#"{"error":{"message":"model gave up"}}"#, .other),
    ])
    func errorsInAStreamHaveKinds(body: String, kind: APIStatusError.Kind) {
        #expect(error(200, body).kind == kind)
        #expect(error(200, body).status == 200)
    }
}
