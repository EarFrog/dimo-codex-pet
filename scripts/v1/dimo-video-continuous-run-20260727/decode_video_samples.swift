import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Foundation

guard CommandLine.arguments.count == 5 else {
    fputs(
        "usage: decode_video_samples.swift <input.mp4> <output-dir> <sample-fps> <max-width>\n",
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
    let sampleFps = Double(CommandLine.arguments[3]),
    sampleFps > 0,
    let maximumWidth = Double(CommandLine.arguments[4]),
    maximumWidth > 0
else {
    fatalError("sample-fps and max-width must be positive numbers")
}
try FileManager.default.createDirectory(
    at: outputURL,
    withIntermediateDirectories: true
)

let asset = AVURLAsset(url: videoURL)
guard let track = asset.tracks(withMediaType: .video).first else {
    fatalError("Reference video has no video track")
}
let transformedSize = track.naturalSize.applying(track.preferredTransform)
let sourceWidth = abs(transformedSize.width)
let sourceHeight = abs(transformedSize.height)
let outputWidth = Int(min(maximumWidth, sourceWidth).rounded())
let outputHeight = Int(
    (Double(outputWidth) * Double(sourceHeight / sourceWidth)).rounded()
)

let reader = try AVAssetReader(asset: asset)
let settings: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: outputWidth,
    kCVPixelBufferHeightKey as String: outputHeight,
]
let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
output.alwaysCopiesSampleData = false
guard reader.canAdd(output) else {
    fatalError("Cannot add decoded video track output")
}
reader.add(output)
guard reader.startReading() else {
    fatalError(
        "Cannot start reader: \(reader.error?.localizedDescription ?? "unknown")"
    )
}

let context = CIContext(options: [
    .cacheIntermediates: false,
    .useSoftwareRenderer: false,
])
let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
let sampleInterval = 1.0 / sampleFps
var nextSampleTime = 0.0
var decodedFrameCount = 0
var savedFrameCount = 0
var samples: [[String: Any]] = []

while let sampleBuffer = output.copyNextSampleBuffer() {
    decodedFrameCount += 1
    let presentation = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
    let presentationSeconds = CMTimeGetSeconds(presentation)
    guard
        presentationSeconds.isFinite,
        presentationSeconds + 0.000_001 >= nextSampleTime,
        let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer)
    else {
        continue
    }

    let image = CIImage(cvPixelBuffer: pixelBuffer)
    let filename = String(format: "frame-%04d.png", savedFrameCount)
    let frameURL = outputURL.appendingPathComponent(filename)
    try context.writePNGRepresentation(
        of: image,
        to: frameURL,
        format: .BGRA8,
        colorSpace: colorSpace
    )
    samples.append([
        "index": savedFrameCount,
        "presentationTimeSeconds": presentationSeconds,
        "file": filename,
    ])
    savedFrameCount += 1
    nextSampleTime += sampleInterval
}

let report: [String: Any] = [
    "ok": reader.status == .completed,
    "video": videoURL.path,
    "requestedSampleFps": sampleFps,
    "decodedFrameCount": decodedFrameCount,
    "savedFrameCount": savedFrameCount,
    "sourceSize": [Int(sourceWidth.rounded()), Int(sourceHeight.rounded())],
    "workingSize": [outputWidth, outputHeight],
    "readerStatus": "\(reader.status)",
    "readerError": reader.error?.localizedDescription as Any,
    "samples": samples,
]
let data = try JSONSerialization.data(
    withJSONObject: report,
    options: [.prettyPrinted, .sortedKeys]
)
try data.write(to: outputURL.appendingPathComponent("metadata.json"))
FileHandle.standardOutput.write(data)
FileHandle.standardOutput.write(Data([0x0a]))
