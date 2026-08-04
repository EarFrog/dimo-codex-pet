import AppKit
import AVFoundation
import Foundation

guard CommandLine.arguments.count == 5 else {
    fputs(
        "usage: extract_video_samples.swift <input.mp4> <output-dir> <fps> <max-width>\n",
        stderr
    )
    exit(2)
}

let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(
    fileURLWithPath: CommandLine.arguments[2],
    isDirectory: true
)
guard
    let fps = Double(CommandLine.arguments[3]),
    fps > 0,
    let maximumWidth = Double(CommandLine.arguments[4]),
    maximumWidth > 0
else {
    fatalError("fps and max-width must be positive numbers")
}

try FileManager.default.createDirectory(
    at: outputURL,
    withIntermediateDirectories: true
)

let asset = AVURLAsset(url: videoURL)
let duration = try await asset.load(.duration)
let durationSeconds = CMTimeGetSeconds(duration)
guard durationSeconds.isFinite, durationSeconds > 0 else {
    fatalError("Reference video has no finite duration")
}

let tracks = try await asset.loadTracks(withMediaType: .video)
guard let track = tracks.first else {
    fatalError("Reference video has no video track")
}
let naturalSize = try await track.load(.naturalSize)
let preferredTransform = try await track.load(.preferredTransform)
let transformedSize = naturalSize.applying(preferredTransform)
let sourceWidth = abs(transformedSize.width)
let sourceHeight = abs(transformedSize.height)
let outputWidth = min(maximumWidth, sourceWidth)
let outputHeight = outputWidth * sourceHeight / sourceWidth

let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.maximumSize = CGSize(width: outputWidth, height: outputHeight)
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero

let frameCount = Int(floor(durationSeconds * fps))
var samples: [[String: Any]] = []
for index in 0..<frameCount {
    let requestedSeconds = Double(index) / fps
    let requested = CMTime(seconds: requestedSeconds, preferredTimescale: 6000)
    let result = try await generator.image(at: requested)
    let bitmap = NSBitmapImageRep(cgImage: result.image)
    guard let png = bitmap.representation(using: .png, properties: [:]) else {
        fatalError("Could not encode frame \(index)")
    }
    let filename = String(format: "frame-%04d.png", index)
    try png.write(to: outputURL.appendingPathComponent(filename))
    samples.append([
        "index": index,
        "requestedTimeSeconds": requestedSeconds,
        "actualTimeSeconds": CMTimeGetSeconds(result.actualTime),
        "file": filename,
    ])
}

let report: [String: Any] = [
    "ok": true,
    "video": videoURL.path,
    "fps": fps,
    "frameCount": frameCount,
    "durationSeconds": durationSeconds,
    "sourceSize": [Int(sourceWidth.rounded()), Int(sourceHeight.rounded())],
    "workingSize": [Int(outputWidth.rounded()), Int(outputHeight.rounded())],
    "samples": samples,
]
let reportData = try JSONSerialization.data(
    withJSONObject: report,
    options: [.prettyPrinted, .sortedKeys]
)
try reportData.write(to: outputURL.appendingPathComponent("metadata.json"))
print(
    """
    {
      "ok": true,
      "fps": \(fps),
      "frameCount": \(frameCount),
      "durationSeconds": \(durationSeconds),
      "sourceSize": [\(Int(sourceWidth.rounded())), \(Int(sourceHeight.rounded()))],
      "workingSize": [\(Int(outputWidth.rounded())), \(Int(outputHeight.rounded()))]
    }
    """
)
