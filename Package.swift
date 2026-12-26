// swift-tools-version: 6.2

import PackageDescription

let settings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
]

let package = Package(
    name: "swift-openai",
    platforms: [.macOS(.v26), .iOS(.v26)],
    products: [
        .library(name: "OpenAI", targets: ["OpenAI"])
    ],
    targets: [
        .target(name: "OpenAI", swiftSettings: settings),
        .testTarget(name: "OpenAITests", dependencies: ["OpenAI"], swiftSettings: settings),
    ]
)
