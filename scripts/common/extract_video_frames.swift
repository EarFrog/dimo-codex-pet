import AppKit
import AVFoundation
import Foundation

guard CommandLine.arguments.count == 4 else {
    fputs("usage: extract_video_frames.swift <video> <output-dir> <frame-count>\n", stderr)
    exit(2)
}

let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
guard let frameCount = Int(CommandLine.arguments[3]), frameCount > 0 else {
    fputs("frame-count must be a positive integer\n", stderr)
    exit(2)
}

try FileManager.default.createDirectory(
    at: outputURL,
    withIntermediateDirectories: true
)

let asset = AVURLAsset(url: videoURL)
let duration = CMTimeGetSeconds(asset.duration)
guard duration.isFinite, duration > 0 else {
    fputs("unable to read video duration\n", stderr)
    exit(1)
}

let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero

let start = min(0.35, duration * 0.05)
let end = max(start, duration - min(0.35, duration * 0.05))

for index in 0..<frameCount {
    let fraction = frameCount == 1 ? 0.5 : Double(index) / Double(frameCount - 1)
    let seconds = start + (end - start) * fraction
    let requested = CMTime(seconds: seconds, preferredTimescale: 600)
    var actual = CMTime.zero
    let image = try generator.copyCGImage(at: requested, actualTime: &actual)
    let bitmap = NSBitmapImageRep(cgImage: image)
    guard let data = bitmap.representation(using: .png, properties: [:]) else {
        fputs("unable to encode frame \(index + 1)\n", stderr)
        exit(1)
    }
    let name = String(format: "frame-%02d.png", index + 1)
    let destination = outputURL.appendingPathComponent(name)
    try data.write(to: destination, options: .atomic)
    let actualSeconds = CMTimeGetSeconds(actual)
    print("\(name)\t\(image.width)x\(image.height)\t\(String(format: "%.3f", actualSeconds))s")
}
