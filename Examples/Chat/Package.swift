// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "Chat",
    platforms: [.macOS(.v26)],
    dependencies: [.package(name: "swift-openai", path: "../..")],
    targets: [
        .executableTarget(name: "Chat", dependencies: [.product(name: "OpenAI", package: "swift-openai")])
    ]
)
