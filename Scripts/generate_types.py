#!/usr/bin/env python3
"""Generates the Swift types of Chat Completions, Responses and Models from OpenAI's OpenAPI spec.

Usage: python3 Scripts/generate_types.py path/to/openapi.json COMMIT

The spec is openapi.json in https://github.com/openai/openai-openapi, and COMMIT the commit it was taken from. Run
`swift format` afterwards. Only the schemas that OUTPUTS and INPUTS refer to are generated.

Servers that copy OpenAI's API leave fields out and add their own, so types that a server sends are read leniently:
only the fields in ESSENTIAL can make decoding fail. A missing list is empty, and any other field is optional.
"""

import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

# What servers send, and what clients send, by the file their types go in.
OUTPUTS = {
    "Chat": ["CreateChatCompletionResponse", "CreateChatCompletionStreamResponse"],
    "Responses": ["Response", "ResponseStreamEvent", "ResponseItemList", "TokenCountsResource", "CompactResource"],
    "Models": ["ListModelsResponse"],
}
INPUTS = {
    "Chat": ["CreateChatCompletionRequest"],
    "Responses": ["CreateResponse", "TokenCountsBody", "CompactResponseMethodPublicBody"],
}
OUTPUT = Path(__file__).resolve().parent.parent / "Sources/OpenAI/Generated"

RENAMES = {
    "CreateResponse": "ResponseCreateParams",
    "TokenCountsBody": "InputTokenCountParams",
    "TokenCountsResource": "InputTokenCount",
    "CompactResponseMethodPublicBody": "ResponseCompactParams",
    "CompactResource": "CompactedResponse",
    "CreateChatCompletionRequest": "ChatCompletionCreateParams",
    "CreateChatCompletionResponse": "ChatCompletion",
    "CreateChatCompletionStreamResponse": "ChatCompletionChunk",
    "ChatCompletionStreamResponseDelta": "ChatCompletionDelta",
    "ChatCompletionResponseMessage": "ChatCompletionMessage",
    "ListModelsResponse": "ModelList",
    "ReasoningEffortEnum": "ReasoningEffort",
    "ConversationParam-2": "ConversationReference",
}

# Schemas with one meaning and several lists of values. Their values are gathered in one type.
MODEL_IDS = {"ModelIdsShared", "ModelIdsResponses", "ModelIdsCompaction"}

# The fields that servers must send for a value to be of any use, wherever they appear.
ESSENTIAL = {"arguments", "call_id", "delta", "input_tokens", "item", "name", "output_tokens", "prompt_tokens"}
ESSENTIAL |= {"refusal", "response", "role", "text"}
ESSENTIAL_FIELDS = {("Model", "id")}
NOT_ESSENTIAL = {("ChatCompletionMessageToolCallChunkFunction", "name"), ("ChatCompletionMessage", "role")}
NOT_ESSENTIAL |= {("ChatCompletionMessage", "refusal"), ("OutputMessage", "role")}
NOT_ESSENTIAL |= {("ChatCompletionChunkChoice", "delta")}
# Lists that a server may leave out. Sending an item back must not add them.
OPTIONAL_LISTS = {"bytes", "logprobs", "top_logprobs"}

# Left out because the method called decides them.
OMITTED_FIELDS = {("CreateResponse", "stream"), ("CreateChatCompletionRequest", "stream")}
# Not sent by the API: the package works it out, as OpenAI's own SDKs do.
OMITTED_FIELDS |= {("Response", "output_text")}

# Alternatives of a union that another one covers, or that can't be told from it.
OMITTED_ALTERNATIVES = {("InputItem", "InputMessage")}

# One name for enums that the spec defines in several places, by their values.
ENUM_NAMES = {
    ("12h", "30m"): "PromptCacheTTL",
    ("24h", "in_memory"): "PromptCacheRetention",
    ("auto", "concise", "detailed"): "ReasoningSummary",
    ("auto", "disabled"): "Truncation",
    ("auto", "high", "low"): "FileDetail",
    ("auto", "high", "low", "original"): "ImageDetail",
    ("auto", "none", "required"): "ToolChoiceOptions",
    ("auto", "required"): "ToolChoiceAllowedMode",
    ("client", "server"): "ToolExecution",
    ("commentary", "final_answer"): "MessagePhase",
    ("completed", "in_progress", "incomplete"): "ItemStatus",
    ("content_filter", "function_call", "length", "stop", "tool_calls"): "FinishReason",
    ("developer", "system", "user"): "InputMessageRole",
    ("lark", "regex"): "GrammarSyntax",
}

# Names for types that the spec defines inside another, where the name made from their place reads badly.
PATH_NAMES = {
    "ChatCompletionMessageToolCallsItem": "ChatCompletionToolCall",
    "ChatCompletionCreateParamsToolsItem": "ChatCompletionToolUnion",
}
# Cases that can't be named after their value. `none` would be read as `Optional.none`.
CASE_NAMES = {
    ("ChatCompletionCreateParamsFunctionCallOption", "none"): "noFunction",
    ("ImageGenToolCallModerationDetailsModerationStage", "unknown"): "unknownStage",
    ("MessageRole", "unknown"): "unknownRole",
    ("ReasoningEffort", "none"): "off",
    ("ToolChoiceOptions", "none"): "noTools",
}
# The same for the cases of unions, by the type they hold.
UNION_CASE_NAMES = {
    ("ConversationParam", "ConversationReference"): "reference",
    ("ConversationParam", "String"): "id",
    ("Filters", "ComparisonFilter"): "comparison",
    ("Filters", "CompoundFilter"): "compound",
    ("InputItem", "EasyInputMessage"): "message",
    ("InputParam", "[InputItem]"): "items",
    ("ToolChoiceParam", "ToolChoiceTypes"): "hosted",
}
STRING_LITERAL_ENUMS = {"ModelID", "ReasoningEffort"}

KEYWORDS = {"as", "case", "class", "default", "do", "else", "enum", "extension", "false", "for", "func", "if", "import"}
KEYWORDS |= {"in", "init", "internal", "is", "let", "nil", "operator", "private", "protocol", "public", "repeat"}
KEYWORDS |= {"return", "self", "static", "struct", "switch", "throw", "throws", "true", "try", "var", "where", "while"}
ACRONYMS = {"id": "ID", "ids": "IDs", "url": "URL", "urls": "URLs", "json": "JSON", "mcp": "MCP"}


def words(text):
    return [word for word in re.split(r"[^A-Za-z0-9]+", text) if word]


def pascal(text):
    return "".join(ACRONYMS.get(word, word[0].upper() + word[1:]) for word in words(text))


def camel(text):
    first, *rest = words(text)
    name = first.lower() if first.isupper() or not first[1:].isalnum() else first[0].lower() + first[1:]
    for word in rest:
        # Keeps gpt-5.5 from reading as "gpt 55".
        name += "_" if name[-1].isdigit() and word[0].isdigit() else ""
        name += ACRONYMS.get(word, word[0].upper() + word[1:])
    return "value" + name if name[0].isdigit() else name


def quoted(name):
    return f"`{name}`" if name in KEYWORDS else name


def literal(value):
    return json.dumps(value, ensure_ascii=False)


def doc(text):
    lines, in_code = [], False
    for line in (text or "").strip().splitlines():
        line = line.rstrip()
        if line.lstrip().startswith("```"):
            in_code = not in_code
            lines.append(line)
        elif in_code or not line:
            lines.append(line)
        else:
            indent = re.match(r"\s*(?:[-*] )?", line).group()
            lines += textwrap.wrap(
                line, 105, subsequent_indent=" " * len(indent), break_long_words=False, break_on_hyphens=False
            )
    return [f"/// {line}".rstrip() for line in lines]


class Generator:
    def __init__(self, schemas):
        self.schemas = schemas
        self.code = {}  # Swift name -> source, or None while it is being made
        self.made_from = {}  # Swift name -> signature
        self.names = {self.swift_name(name) for name in schemas}
        self.raw = []  # Unions left as JSON
        self.sent_by_servers = self.reach([root for roots in OUTPUTS.values() for root in roots])

    def reach(self, roots):
        seen, queue = set(), list(roots)
        while queue:
            name = queue.pop()
            if name not in seen and name in self.schemas:
                seen.add(name)
                queue += re.findall(r'#/components/schemas/([^"]+)', json.dumps(self.schemas[name]))
        return seen

    # Reading schemas

    @staticmethod
    def is_null(schema):
        return schema.get("type") == "null" or schema.get("enum") == [None]

    def alternatives(self, schema):
        if "properties" in schema:
            return []  # its anyOf only adds conditions
        return [a for a in schema.get("oneOf") or schema.get("anyOf") or [] if not self.is_null(a)]

    def resolve(self, schema):
        """The schema without references, null and unions of one, and the name of the last schema that had one."""
        source = None
        while True:
            if "$ref" in schema:
                source = schema["$ref"].rsplit("/", 1)[1]
                schema = self.schemas[source]
            elif "allOf" in schema:
                return self.merged(schema), source
            else:
                alternatives = self.alternatives(schema)
                if len(alternatives) != 1:
                    break
                schema = {"description": schema.get("description")} | alternatives[0]
        kind = schema.get("type")
        if isinstance(kind, list):
            kinds = [k for k in kind if k != "null"]
            schema = schema | {"type": kinds[0]} if len(kinds) == 1 else {"anyOf": [schema | {"type": k} for k in kinds]}
        return schema, source

    def merged(self, schema):
        result = {k: v for k, v in schema.items() if k != "allOf"} | {"type": "object", "properties": {}, "required": []}
        for part in schema["allOf"]:
            part, _ = self.resolve(part)
            result["properties"] |= part.get("properties", {})
            result["required"] += part.get("required", [])
            result.setdefault("description", part.get("description"))
        result["properties"] |= schema.get("properties", {})
        result["required"] += schema.get("required", [])
        return result

    def is_nullable(self, schema):
        if isinstance(schema.get("type"), list) and "null" in schema["type"]:
            return True
        if any(self.is_null(a) or self.is_nullable(a) for a in schema.get("anyOf", []) + schema.get("oneOf", [])):
            return True
        return "$ref" in schema and self.is_nullable(self.schemas[schema["$ref"].rsplit("/", 1)[1]])

    def enum_values(self, schema):
        """The values of a string enum, or None. Alternatives that are any string add nothing."""
        schema, _ = self.resolve(schema)
        if schema.get("type", "string") == "string" and "enum" in schema:
            return [value for value in schema["enum"] if value is not None]
        alternatives = [self.resolve(a)[0] for a in self.alternatives(schema)]
        if not alternatives or any(a.get("type") != "string" and not self.alternatives(a) for a in alternatives):
            return None
        values = []
        for alternative in alternatives:
            inner = [alternative["const"]] if "const" in alternative else self.enum_values(alternative)
            if inner is None and self.alternatives(alternative):
                return None
            values += [value for value in inner or [] if value not in values]
        return values or None

    def constant(self, schema):
        """The one value a field can have, or None."""
        schema, _ = self.resolve(schema)
        if "const" in schema:
            return schema["const"]
        return schema["enum"][0] if len(schema.get("enum", [])) == 1 else None

    # Names

    def swift_name(self, name):
        if name in RENAMES:
            return RENAMES[name]
        if match := re.fullmatch(r"ChatCompletionRequest(\w*?)Message", name):
            return f"ChatCompletion{match[1]}MessageParam"
        name = name.replace("ChatCompletionRequestMessageContentPart", "ChatCompletionContentPart")
        name = re.sub(r"Url(?![a-z])", "URL", pascal(name))
        return re.sub(r"Mcp(?![a-z])", "MCP", name)

    def case_name(self, type_name, value):
        name = CASE_NAMES.get((type_name, value)) or camel(value)
        if name in ("none", "unknown", "some"):
            sys.exit(f"{type_name}.{name} is ambiguous: add it to CASE_NAMES")
        return name

    # Types

    def reference(self, name):
        return self.swift_type({"$ref": f"#/components/schemas/{name}"}, name)

    def swift_type(self, schema, path, lenient=False):
        """The Swift type of a schema. `path` names it if it is defined inside another."""
        schema, source = self.resolve(schema)
        if source in MODEL_IDS:
            path, schema = "ModelID", {"enum": sorted(set().union(*(self.enum_values(self.schemas[m]) for m in MODEL_IDS)))}
        elif source:
            path, lenient = self.swift_name(source), source in self.sent_by_servers
        if (values := self.enum_values(schema)) is not None:
            name = ENUM_NAMES.get(tuple(sorted(values)), path)
            return self.add(name, schema, lambda n: self.enum(n, values, schema), signature=str(sorted(values)))
        if len(self.alternatives(schema)) > 1:
            return self.union_type(path, schema, lenient)
        kind = schema.get("type")
        if schema.get("properties"):
            return self.add(path, schema, lambda n: self.model(n, schema, source, lenient))
        if kind == "array":
            single = re.sub(r"ie$", "y", path.removesuffix("s"))
            name = PATH_NAMES.get(path + "Item") or (path + "Item" if single == path or single in self.names else single)
            item = self.swift_type(schema["items"], name, lenient) if schema.get("items") else "JSONValue"
            return f"[{item}]"
        if kind == "object":
            values = schema.get("additionalProperties")
            values = self.swift_type(values, path + "Value", lenient) if isinstance(values, dict) and values else "JSONValue"
            return f"[String: {values}]"
        simple = {"string": "String", "integer": "Int", "number": "Double", "boolean": "Bool"}
        return simple.get(kind, "JSONValue")

    def add(self, name, schema, make, signature=None):
        signature = signature or json.dumps(self.stripped(schema), sort_keys=True)
        if name in self.code:
            if self.made_from[name] != signature:
                sys.exit(f"{name} is two different types")
            return name
        self.made_from[name] = signature
        self.code[name] = None
        self.code[name] = "\n".join(make(name))
        return name

    @classmethod
    def stripped(cls, schema):
        """A schema without what doesn't change its type."""
        if isinstance(schema, list):
            return [cls.stripped(s) for s in schema]
        if not isinstance(schema, dict):
            return schema
        ignored = {"description", "title", "example", "default", "deprecated"}
        return {k: cls.stripped(v) for k, v in schema.items() if k not in ignored or isinstance(v, dict)}

    def enum(self, name, values, schema):
        literal_too = ", ExpressibleByStringLiteral" if name in STRING_LITERAL_ENUMS else ""
        out = doc(schema.get("description"))
        out += [f"public struct {name}: RawRepresentable, Codable, Hashable, Sendable{literal_too} {{"]
        out += ["public let rawValue: String", "", "public init(rawValue: String) { self.rawValue = rawValue }"]
        if literal_too:
            out += ["public init(stringLiteral value: String) { rawValue = value }"]
        out += [""]
        for value in values:
            out += [f"public static let {quoted(self.case_name(name, value))} = Self(rawValue: {literal(value)})"]
        return out + ["}"]

    # Unions

    def members(self, schema):
        """The alternatives of a union, with those of unions inside it."""
        for alternative in self.alternatives(schema):
            inner, source = self.resolve(alternative)
            if len(self.alternatives(inner)) > 1 and self.enum_values(inner) is None:
                yield from self.members(inner)
            else:
                yield alternative, inner, source

    def union_type(self, path, schema, lenient):
        cases, seen = [], set()
        for alternative, inner, source in self.members(schema):
            is_object = bool(inner.get("properties"))
            tag = self.constant(inner["properties"].get("type", {})) if is_object else None
            is_array = inner.get("type") == "array"
            suffix = pascal(tag) if tag else "Object" if is_object else "Parts" if is_array else "Option"
            swift = self.swift_type(alternative, path + suffix, lenient)
            if swift in seen or (path, swift) in OMITTED_ALTERNATIVES:
                continue
            seen.add(swift)
            cases.append(dict(type=swift, schema=inner, is_object=is_object))
        if len(cases) == 1:
            return cases[0]["type"]
        rules = self.rules(path, cases)
        if rules is False:
            self.raw.append(path)
            return "JSONValue"
        return self.add(path, schema, lambda n: self.union(n, schema, cases, rules, lenient))

    def rules(self, path, cases):
        """The field that tells the cases apart, None when their kinds or fields do, or False when nothing can."""
        objects = [c for c in cases if c["is_object"]]
        others = [c for c in cases if not c["is_object"]]
        kinds = []
        for case in others:
            swift = case["type"]
            kind = "object" if swift.startswith("[String:") else "array" if swift[0] == "[" else "scalar"
            kind = {"Int": "Int", "Double": "Double", "Bool": "Bool"}.get(swift, "string" if kind == "scalar" else kind)
            if swift == "JSONValue" or kind == "object" or kind in kinds:
                return False
            kinds.append(kind)
            case["kind"] = kind
            case["name"] = {"string": "string", "array": "array", "Int": "integer", "Double": "number", "Bool": "bool"}[kind]
            if kind == "string" and swift != "String":
                case["name"] = "option"
        for key in ("type", "role", "execution"):
            tags = [self.tags(c["schema"], key) for c in objects]
            if objects and all(tags):
                break
        else:
            key, tags = None, [[] for _ in objects]
        by_tag = {}
        for case, values in zip(objects, tags):
            case["tags"], case["key"] = values, key
            case["name"] = camel(values[0].removeprefix("response.")) if len(values) == 1 else self.short_name(path, case["type"])
            for value in values or [None]:
                by_tag.setdefault(value, []).append(case)
        for same in by_tag.values():
            if len(same) == 1:
                continue
            required = [frozenset(c["schema"].get("required", [])) - {key} for c in same]
            if len(set(required)) != len(required):
                return False
            for case, fields in zip(same, required):
                case["requires"] = sorted(fields)
                case["name"] = self.short_name(path, case["type"])
        for case in cases:
            case["name"] = UNION_CASE_NAMES.get((path, case["type"]), case["name"])
        names = [c["name"] for c in cases]
        for case in objects:
            if names.count(case["name"]) > 1 or case["name"] in ("none", "unknown", "some"):
                case["name"] = self.short_name(path, case["type"])
        if len({c["name"] for c in cases}) != len(cases):
            sys.exit(f"The cases of {path} have the same names: {[c['name'] for c in cases]}")
        return key

    @staticmethod
    def short_name(path, swift):
        name = swift.removeprefix(path) if len(swift) > len(path) + 2 else swift
        name = re.sub(r"(Param|Resource)$", "", name)
        return re.sub(r"^[A-Z]+(?=[A-Z][a-z])|^[A-Z]+", lambda m: m.group().lower(), name)

    def tags(self, schema, key):
        field = schema["properties"].get(key)
        if field is None:
            return []
        value = self.constant(field)
        return [value] if value is not None else self.enum_values(field) or []

    def union(self, name, schema, cases, key, lenient):
        by_kind = {c["kind"]: c for c in cases if not c["is_object"]}
        objects = [c for c in cases if c["is_object"]]
        text = by_kind.get("string")
        literal_too = ", ExpressibleByStringLiteral" if text and text["type"] == "String" else ""
        out = doc(schema.get("description"))
        # Large cases are boxed, which keeps the enum small to move around.
        indirect = "indirect " if len(cases) > 8 or name in ("Filters", "CompoundFilterFiltersItem") else ""
        out += [f"public {indirect}enum {name}: Codable, Hashable, Sendable{literal_too} {{"]
        out += [f"case {quoted(c['name'])}({c['type']})" for c in cases]
        out += ["/// A value that this version of the package doesn't know, or can't read.", "case unknown(JSONValue)", ""]
        if literal_too:
            out += [f"public init(stringLiteral value: String) {{ self = .{text['name']}(value) }}", ""]
        out += ["public init(from decoder: any Decoder) throws {"]
        for kind, case in by_kind.items():
            call = f"self = .{quoted(case['name'])}(try .init(from: decoder))"
            condition = {"string": "decoder.string != nil", "array": "decoder.isArray"}.get(kind, f"decoder.holds({kind}.self)")
            out += [f"if {condition} {{", call, "return", "}"]
        out += self.decoding(objects, key, lenient)
        out += ["}", "", "public func encode(to encoder: any Encoder) throws {", "switch self {"]
        out += [f"case .{quoted(c['name'])}(let value): try value.encode(to: encoder)" for c in cases]
        return out + ["case .unknown(let value): try value.encode(to: encoder)", "}", "}", "}"]

    def decoding(self, objects, key, lenient):
        unknown = "self = .unknown(try .init(from: decoder))"
        if not objects:
            return [unknown]

        def read(case):
            name = quoted(case["name"])
            if lenient:
                return f"self = try decoder.value({case['type']}.self).map(Self.{name}) ?? .unknown(.init(from: decoder))"
            return f"self = .{name}(try .init(from: decoder))"

        def choose(group):
            for case in group if len(group) > 1 else []:
                case.setdefault("requires", sorted(set(case["schema"].get("required", [])) - {key}))
            group = sorted(group, key=lambda c: (-len(c.get("requires", [])), c["name"]))
            if len(group) == 1:
                return [read(group[0])]
            lines = []
            for number, case in enumerate(group):
                opening = "if" if number == 0 else "} else if"
                lines += [f"{opening} decoder.has({literal(case['requires'])}) {{", read(case)]
            return lines + ["} else {", unknown, "}"]

        if key is None:
            return choose(objects)
        groups = {}
        for case in objects:
            for tag in case["tags"]:
                groups.setdefault(tag, []).append(case)
        together = {}
        for tag, group in sorted(groups.items()):
            together.setdefault(tuple(c["name"] for c in group), ([], group))[0].append(tag)
        out = [f"switch decoder.tag({literal(key)}) {{"]
        # Some may leave the tag out. Their fields tell these apart.
        untagged = [c for c in objects if key not in c["schema"].get("required", [])]
        for tags, group in together.values():
            pattern = ", ".join(map(literal, tags))
            if untagged and group == untagged:
                pattern, untagged = "nil, " + pattern, []
            out += [f"case {pattern}:"] + choose(group)
        if untagged:
            out += ["case nil:"] + choose(untagged)
        return out + ["default: " + unknown, "}"]

    # Models

    def model(self, name, schema, source, lenient):
        required = set(schema.get("required", []))
        constants, fields = [], []
        for key, field in schema["properties"].items():
            if (source, key) in OMITTED_FIELDS:
                continue
            if (constant := self.constant(field)) is not None:
                constants.append((key, constant, key in required))
                continue
            swift = self.swift_type(field, name + pascal(key), lenient)
            is_optional = key not in required or self.is_nullable(field)
            essential = (key in ESSENTIAL or (name, key) in ESSENTIAL_FIELDS) and (name, key) not in NOT_ESSENTIAL
            is_empty_when_missing = False
            if lenient and not is_optional and not essential:
                is_empty_when_missing = swift[0] == "[" and key not in OPTIONAL_LISTS
                is_optional = not is_empty_when_missing
            description = field.get("description") or self.resolve(field)[0].get("description")
            fields.append((key, camel(key), swift, is_optional, is_empty_when_missing, description))

        out = doc(schema.get("description")) + [f"public struct {name}: Codable, Hashable, Sendable {{"]
        for _, prop, swift, is_optional, _, description in fields:
            out += doc(description) + [f"public var {quoted(prop)}: {swift}" + ("?" if is_optional else "")]
        out += [
            "/// Fields that have no property here. They are sent as they are, in place of a property for the same field.",
            "public var additionalFields: [String: JSONValue]",
            "",
        ]
        parameters = [f"{quoted(f[1])}: {f[2]}" for f in fields if not f[3]]
        parameters += [f"{quoted(f[1])}: {f[2]}? = nil" for f in fields if f[3]]
        parameters += ["additionalFields: [String: JSONValue] = [:]"]
        out += [f"public init({', '.join(parameters)}) {{"]
        out += [f"self.{f[1]} = {quoted(f[1])}" for f in fields]
        out += ["self.additionalFields = additionalFields", "}", ""]

        out += ["public init(from decoder: any Decoder) throws {"]
        out += [f"{'var' if any(f[3] or f[4] for f in fields) else 'let'} fields = try FieldDecoder(decoder)"]
        for key, prop, _, is_optional, is_empty, _ in fields:
            if is_optional:
                out += [f"{quoted(prop)} = fields.optional({literal(key)})"]
            elif is_empty:
                out += [f"{quoted(prop)} = fields.optional({literal(key)}) ?? [{':' if fields and _is_map(fields, key) else ''}]"]
            else:
                out += [f"{quoted(prop)} = try fields.required({literal(key)})"]
        known = [c[0] for c in constants] + [f[0] for f in fields]
        listed = f"[{', '.join(map(literal, known))}]"
        out += [f"additionalFields = try fields.others(than: {listed})", "}", ""]

        out += ["public func encode(to encoder: any Encoder) throws {"]
        # A constant that isn't required is still sent when it tells this type from others.
        sent = [c for c in constants if c[2] or c[0] in ("type", "role")]
        declaration = "var fields" if fields or sent else "_"
        out += [f"{declaration} = try FieldEncoder(encoder, additionalFields: additionalFields)"]
        out += [f"try fields.encode({literal(value)}, for: {literal(key)})" for key, value, _ in sent]
        out += [f"try fields.encode({quoted(f[1])}, for: {literal(f[0])})" for f in fields]
        return out + ["}", "}"]


def _is_map(fields, key):
    return next(f[2].startswith("[String:") for f in fields if f[0] == key)


def simplified(schemas):
    """The schemas without the variants of an input that only audio and video requests use. Those can be sent as JSON."""
    schemas["InputParam"]["anyOf"] = schemas["InputParam"]["anyOf"][:2]
    schemas["TokenCountsBody"]["properties"]["input"] = {"$ref": "#/components/schemas/InputParam"}
    for alternative in schemas["Item"]["oneOf"]:
        # A reference with a condition on it.
        if len(alternative.get("allOf", [])) == 1:
            alternative.update(alternative.pop("allOf")[0])
            alternative.pop("not", None)
    return schemas


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    data = Path(sys.argv[1]).read_bytes()
    generator = Generator(simplified(json.loads(data)["components"]["schemas"]))
    header = "// Generated by Scripts/generate_types.py. Do not edit.\n"
    # Version numbers need underscores: gpt5_5.
    header += "// swift-format-ignore-file: AlwaysUseLowerCamelCase\n"
    header += f"// From openai/openai-openapi at {sys.argv[2]}, SHA-256 {hashlib.sha256(data).hexdigest()}\n"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT.glob("*.swift"):
        old.unlink()
    written = set()
    for area in ("Models", "Chat", "Responses"):
        for root in INPUTS.get(area, []) + OUTPUTS.get(area, []):
            generator.reference(root)
        names = sorted(set(generator.code) - written)
        written |= set(names)
        # Several files, since one large file is slow to compile.
        for number in range(0, len(names), 60):
            part = names[number:number + 60]
            suffix = str(number // 60 + 1) if len(names) > 60 else ""
            body = "\n\n".join(generator.code[name] for name in part)
            (OUTPUT / f"{area}{suffix}.swift").write_text(f"{header}\n{body}\n", encoding="utf-8")
        print(f"{area}: {len(names)} types")
    print("Left as JSON:", ", ".join(sorted(set(generator.raw))) or "nothing")


if __name__ == "__main__":
    main()
