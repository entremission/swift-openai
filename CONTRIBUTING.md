# Contributing

You need Swift 6.2 or later. There is nothing else to install.

```sh
swift build
swift test
swift format --in-place --recursive Package.swift Sources Tests Examples
swift format lint --strict --recursive Package.swift Sources Tests Examples
```

Before opening a pull request:

- Run the formatter, the linter and the tests. All must pass without warnings.
- Add tests for changed behaviour. They must not need a key or a network.
- Add a line to `CHANGELOG.md` if users will notice the change.
- Don't edit `Sources/OpenAI/Generated` by hand. Change `Scripts/generate_types.py` and run it, which needs Python 3 and OpenAI's `openapi.json`.
- Don't add dependencies without discussing it in an issue first.

Code must build on Linux and Apple platforms. Say in the pull request which ones you tested. With Docker, this runs the tests on Linux from a Mac:

```sh
docker run --rm -v "$PWD":/src:ro -w /src swift:6.4 swift test --scratch-path /tmp/build
```

## Testing with a real server

The live tests are skipped unless you name a server. They send a few short requests, so they cost very little, but they do cost something.

```sh
SWIFT_OPENAI_LIVE_URL=https://api.openai.com/v1 SWIFT_OPENAI_LIVE_KEY=... SWIFT_OPENAI_LIVE_MODEL=gpt-6-luna \
    swift test --filter Live
```

`_KEY` can be left out for a server that needs none, and `_MODEL` to use the first one it lists. The model must be able to call tools. The Responses tests are skipped on a server without that API. Add `--no-parallel` for expensive models on OpenRouter, which reserves the cost of the longest reply for each request at once.

Contributions are licensed under the Apache License 2.0.
