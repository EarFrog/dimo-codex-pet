import AVFoundation
import CoreMedia
import Foundation

struct VideoFrameReport: Codable {
    let path: String
    let codec: String
    let width: Int
    let height: Int
    let durationSeconds: Double
    let nominalFrameRate: Float
    let minFrameDurationSeconds: Double
    let countedSamples: Int
    let firstPresentationSeconds: Double?
    let lastPresentationSeconds: Double?
    let presentationSpanSeconds: Double?
    let averagePresentationFps: Double?
    let uniquePresentationStepMilliseconds: [Double]
    let readerStatus: String
    let readerError: String?
}

func fourCCString(_ value: FourCharCode) -> String {
    let bytes: [UInt8] = [
        UInt8((value >> 24) & 0xff),
        UInt8((value >> 16) & 0xff),
        UInt8((value >> 8) & 0xff),
        UInt8(value & 0xff),
    ]
    return String(bytes: bytes, encoding: .macOSRoman) ?? "\(value)"
}

func rounded(_ value: Double, places: Int) -> Double {
    let scale = pow(10.0, Double(places))
    return (value * scale).rounded() / scale
}

guard CommandLine.arguments.count == 2 else {
    fputs("usage: inspect_video_frames.swift /absolute/path/video.mp4\n", stderr)
    exit(2)
}

let path = CommandLine.arguments[1]
let asset = AVURLAsset(url: URL(fileURLWithPath: path))
guard let track = asset.tracks(withMediaType: .video).first else {
    fputs("video track not found\n", stderr)
    exit(1)
}

let reader = try AVAssetReader(asset: asset)
let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
output.alwaysCopiesSampleData = false
guard reader.canAdd(output) else {
    fputs("cannot add compressed track output\n", stderr)
    exit(1)
}
reader.add(output)
guard reader.startReading() else {
    fputs("cannot start reader: \(reader.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}

var sampleCount = 0
var presentationTimes: [Double] = []
while let sample = output.copyNextSampleBuffer() {
    let presentation = CMSampleBufferGetPresentationTimeStamp(sample)
    if presentation.isValid && !presentation.isIndefinite {
        presentationTimes.append(CMTimeGetSeconds(presentation))
    }
    sampleCount += max(1, CMSampleBufferGetNumSamples(sample))
}

let sortedTimes = presentationTimes.sorted()
let firstTime = sortedTimes.first
let lastTime = sortedTimes.last
let span = (firstTime != nil && lastTime != nil) ? lastTime! - firstTime! : nil
let averageFps = (span != nil && span! > 0 && sampleCount > 1)
    ? Double(sampleCount - 1) / span!
    : nil
let steps = zip(sortedTimes, sortedTimes.dropFirst())
    .map { rounded(($1 - $0) * 1000.0, places: 6) }
let uniqueSteps = Array(Set(steps)).sorted()

var codec = "unknown"
if let description = track.formatDescriptions.first {
    codec = fourCCString(CMFormatDescriptionGetMediaSubType(description as! CMFormatDescription))
}
let transformedSize = track.naturalSize.applying(track.preferredTransform)
let report = VideoFrameReport(
    path: path,
    codec: codec,
    width: Int(abs(transformedSize.width).rounded()),
    height: Int(abs(transformedSize.height).rounded()),
    durationSeconds: CMTimeGetSeconds(asset.duration),
    nominalFrameRate: track.nominalFrameRate,
    minFrameDurationSeconds: CMTimeGetSeconds(track.minFrameDuration),
    countedSamples: sampleCount,
    firstPresentationSeconds: firstTime,
    lastPresentationSeconds: lastTime,
    presentationSpanSeconds: span,
    averagePresentationFps: averageFps,
    uniquePresentationStepMilliseconds: uniqueSteps,
    readerStatus: "\(reader.status)",
    readerError: reader.error?.localizedDescription
)

let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
let data = try encoder.encode(report)
FileHandle.standardOutput.write(data)
FileHandle.standardOutput.write(Data([0x0a]))
