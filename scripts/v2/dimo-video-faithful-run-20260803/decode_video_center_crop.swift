import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Foundation

guard CommandLine.arguments.count == 3 else {
    fputs(
        "usage: decode_video_center_crop.swift <input.mp4> <output-dir>\n",
        stderr
    )
    exit(2)
}

let videoURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(
    fileURLWithPath: CommandLine.arguments[2],
    isDirectory: true
)
try FileManager.default.createDirectory(
    at: outputURL,
    withIntermediateDirectories: true
)

let targetWidth = 1200
let targetHeight = 900
let asset = AVURLAsset(url: videoURL)
guard let track = asset.tracks(withMediaType: .video).first else {
    fatalError("Reference video has no video track")
}

let transformedSize = track.naturalSize.applying(track.preferredTransform)
let sourceWidth = Int(abs(transformedSize.width).rounded())
let sourceHeight = Int(abs(transformedSize.height).rounded())
let targetAspect = CGFloat(targetWidth) / CGFloat(targetHeight)
let sourceAspect = CGFloat(sourceWidth) / CGFloat(sourceHeight)

let cropWidth: CGFloat
let cropHeight: CGFloat
if sourceAspect > targetAspect {
    cropHeight = CGFloat(sourceHeight)
    cropWidth = cropHeight * targetAspect
} else {
    cropWidth = CGFloat(sourceWidth)
    cropHeight = cropWidth / targetAspect
}
let cropX = (CGFloat(sourceWidth) - cropWidth) / 2.0
let cropY = (CGFloat(sourceHeight) - cropHeight) / 2.0

let context = CIContext(options: [
    .cacheIntermediates: false,
    .useSoftwareRenderer: false,
])
let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
let cropRect = CGRect(x: cropX, y: cropY, width: cropWidth, height: cropHeight)
let scaleX = CGFloat(targetWidth) / cropWidth
let scaleY = CGFloat(targetHeight) / cropHeight
let durationSeconds = CMTimeGetSeconds(asset.duration)
guard durationSeconds.isFinite, durationSeconds > 0 else {
    fatalError("Reference video has no finite duration")
}
let targetFPS = 30
let frameCount = Int(floor(durationSeconds * Double(targetFPS)))
let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero

var timestamps: [Double] = []
for frameIndex in 0..<frameCount {
    let requestedSeconds = Double(frameIndex) / Double(targetFPS)
    let requested = CMTime(seconds: requestedSeconds, preferredTimescale: 600)
    let result = try await generator.image(at: requested)
    let presentationSeconds = CMTimeGetSeconds(result.actualTime)
    let sourceImage = CIImage(cgImage: result.image)
    let cropped = sourceImage.cropped(to: cropRect)
    let translated = cropped.transformed(
        by: CGAffineTransform(translationX: -cropX, y: -cropY)
    )
    let resized = translated.transformed(
        by: CGAffineTransform(scaleX: scaleX, y: scaleY)
    )
    let filename = String(format: "frame-%04d.png", frameIndex)
    let destination = outputURL.appendingPathComponent(filename)
    try context.writePNGRepresentation(
        of: resized,
        to: destination,
        format: .BGRA8,
        colorSpace: colorSpace
    )
    timestamps.append(presentationSeconds)
}

let report: [String: Any] = [
    "ok": timestamps.count == frameCount,
    "video": videoURL.path,
    "decodedFrameCount": timestamps.count,
    "targetFPS": targetFPS,
    "durationSeconds": durationSeconds,
    "sourceSize": [sourceWidth, sourceHeight],
    "centerCrop": [Int(cropX.rounded()), Int(cropY.rounded()), Int(cropWidth.rounded()), Int(cropHeight.rounded())],
    "workingSize": [targetWidth, targetHeight],
    "timestampsSeconds": timestamps,
]
let reportData = try JSONSerialization.data(
    withJSONObject: report,
    options: [.prettyPrinted, .sortedKeys]
)
try reportData.write(to: outputURL.appendingPathComponent("metadata.json"))
print(
    "decoded=\(timestamps.count) duration=\(String(format: "%.3f", durationSeconds)) size=\(targetWidth)x\(targetHeight)"
)
