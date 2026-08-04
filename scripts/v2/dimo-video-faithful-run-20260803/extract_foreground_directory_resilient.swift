import AppKit
import CoreImage
import Foundation
import Vision

guard CommandLine.arguments.count == 3 else {
    fputs("usage: extract_foreground_directory_resilient.swift <input-dir> <output-dir>\n", stderr)
    exit(2)
}

let inputURL = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)

let sourceFiles = try FileManager.default.contentsOfDirectory(
    at: inputURL,
    includingPropertiesForKeys: nil
).filter { $0.pathExtension.lowercased() == "png" }.sorted {
    $0.lastPathComponent < $1.lastPathComponent
}
guard !sourceFiles.isEmpty else { fatalError("No PNG frames found") }

let context = CIContext(options: [.useSoftwareRenderer: false])
var processed: [[String: Any]] = []
var failed: [String] = []
var skipped = 0

for sourceURL in sourceFiles {
    let stem = sourceURL.deletingPathExtension().lastPathComponent
    let existing = try FileManager.default.contentsOfDirectory(
        at: outputURL,
        includingPropertiesForKeys: nil
    ).filter { $0.lastPathComponent.hasPrefix("\(stem)-instance-") }
    if !existing.isEmpty {
        skipped += 1
        continue
    }
    guard let sourceImage = CIImage(contentsOf: sourceURL) else {
        failed.append(sourceURL.lastPathComponent)
        continue
    }

    var observation: VNInstanceMaskObservation?
    var successfulHandler: VNImageRequestHandler?
    for _ in 0..<2 where observation == nil {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(url: sourceURL, orientation: .up, options: [:])
        do {
            try handler.perform([request])
            if let result = request.results?.first {
                observation = result
                successfulHandler = handler
            }
        } catch {
            // Retry once. Individual failure is reported and the sequence continues.
        }
    }
    guard let observation, let handler = successfulHandler else {
        failed.append(sourceURL.lastPathComponent)
        continue
    }

    let clearBackground = CIImage(color: .clear).cropped(to: sourceImage.extent)
    var outputFiles: [String] = []
    do {
        for instance in observation.allInstances {
            let maskBuffer = try observation.generateScaledMaskForImage(
                forInstances: IndexSet(integer: instance),
                from: handler
            )
            let maskImage = CIImage(cvPixelBuffer: maskBuffer)
            let cutout = sourceImage.applyingFilter(
                "CIBlendWithMask",
                parameters: [
                    kCIInputBackgroundImageKey: clearBackground,
                    kCIInputMaskImageKey: maskImage,
                ]
            )
            guard let cgImage = context.createCGImage(cutout, from: sourceImage.extent) else {
                throw NSError(domain: "DimoSegmentation", code: 1)
            }
            let bitmap = NSBitmapImageRep(cgImage: cgImage)
            guard let data = bitmap.representation(using: .png, properties: [:]) else {
                throw NSError(domain: "DimoSegmentation", code: 2)
            }
            let filename = String(format: "%@-instance-%02d.png", stem, instance)
            try data.write(to: outputURL.appendingPathComponent(filename))
            outputFiles.append(filename)
        }
        processed.append([
            "file": sourceURL.lastPathComponent,
            "instances": Array(observation.allInstances),
            "outputs": outputFiles,
        ])
    } catch {
        failed.append(sourceURL.lastPathComponent)
    }
}

let report: [String: Any] = [
    "ok": failed.isEmpty,
    "inputFrameCount": sourceFiles.count,
    "skippedExistingFrameCount": skipped,
    "newlyProcessedFrameCount": processed.count,
    "failedFrames": failed,
    "frames": processed,
]
let reportData = try JSONSerialization.data(
    withJSONObject: report,
    options: [.prettyPrinted, .sortedKeys]
)
try reportData.write(to: outputURL.appendingPathComponent("segmentation-resume.json"))
print(String(data: reportData, encoding: .utf8)!)
