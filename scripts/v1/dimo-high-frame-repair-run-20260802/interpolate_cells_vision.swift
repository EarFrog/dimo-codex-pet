import AppKit
import CoreGraphics
import CoreVideo
import Foundation
import Vision

struct FloatFlow {
    let width: Int
    let height: Int
    var values: [Float]

    func vector(x: Int, y: Int) -> (Float, Float) {
        let clampedX = min(max(x, 0), width - 1)
        let clampedY = min(max(y, 0), height - 1)
        let offset = (clampedY * width + clampedX) * 2
        return (values[offset], values[offset + 1])
    }
}

struct Raster {
    let width: Int
    let height: Int
    // Premultiplied RGBA in the range 0...1.
    var pixels: [Float]

    func alphaCentroid() -> (Float, Float) {
        var sum: Float = 0
        var sumX: Float = 0
        var sumY: Float = 0
        for y in 0..<height {
            for x in 0..<width {
                let alpha = pixels[(y * width + x) * 4 + 3]
                if alpha > 0.03 {
                    sum += alpha
                    sumX += Float(x) * alpha
                    sumY += Float(y) * alpha
                }
            }
        }
        guard sum > 0 else { return (0, 0) }
        return (sumX / sum, sumY / sum)
    }
}

func loadCGImage(_ url: URL) throws -> CGImage {
    guard let image = NSImage(contentsOf: url) else {
        throw NSError(domain: "DimoInterpolation", code: 1, userInfo: [
            NSLocalizedDescriptionKey: "Unable to read \(url.path)"
        ])
    }
    var rect = CGRect(origin: .zero, size: image.size)
    guard let cgImage = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
        throw NSError(domain: "DimoInterpolation", code: 2, userInfo: [
            NSLocalizedDescriptionKey: "Unable to decode \(url.path)"
        ])
    }
    return cgImage
}

func rasterize(_ image: CGImage) throws -> Raster {
    let width = image.width
    let height = image.height
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue |
        CGImageAlphaInfo.premultipliedLast.rawValue
    guard let context = CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        throw NSError(domain: "DimoInterpolation", code: 3, userInfo: [
            NSLocalizedDescriptionKey: "Unable to create RGBA context"
        ])
    }
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    let pixels = bytes.map { Float($0) / 255.0 }
    return Raster(width: width, height: height, pixels: pixels)
}

func makeCGImage(_ raster: Raster) throws -> CGImage {
    var bytes = [UInt8](repeating: 0, count: raster.width * raster.height * 4)
    for index in 0..<bytes.count {
        bytes[index] = UInt8(min(255, max(0, Int((raster.pixels[index] * 255).rounded()))))
    }
    let data = Data(bytes)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw NSError(domain: "DimoInterpolation", code: 4, userInfo: [
            NSLocalizedDescriptionKey: "Unable to create image data provider"
        ])
    }
    let bitmapInfo = CGBitmapInfo(rawValue:
        CGBitmapInfo.byteOrder32Big.rawValue |
        CGImageAlphaInfo.premultipliedLast.rawValue
    )
    guard let image = CGImage(
        width: raster.width,
        height: raster.height,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: raster.width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw NSError(domain: "DimoInterpolation", code: 5, userInfo: [
            NSLocalizedDescriptionKey: "Unable to create output image"
        ])
    }
    return image
}

func savePNG(_ raster: Raster, to url: URL) throws {
    let cgImage = try makeCGImage(raster)
    let bitmap = NSBitmapImageRep(cgImage: cgImage)
    guard let data = bitmap.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "DimoInterpolation", code: 6, userInfo: [
            NSLocalizedDescriptionKey: "Unable to encode PNG"
        ])
    }
    try data.write(to: url, options: .atomic)
}

func opticalFlow(from source: CGImage, to target: CGImage) throws -> FloatFlow {
    let request = VNGenerateOpticalFlowRequest(targetedCGImage: target, options: [:])
    request.computationAccuracy = .high
    request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
    let handler = VNImageRequestHandler(cgImage: source, orientation: .up, options: [:])
    try handler.perform([request])
    guard let observation = request.results?.first else {
        throw NSError(domain: "DimoInterpolation", code: 7, userInfo: [
            NSLocalizedDescriptionKey: "Vision returned no optical flow"
        ])
    }
    let buffer = observation.pixelBuffer
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    let stride = CVPixelBufferGetBytesPerRow(buffer) / MemoryLayout<Float>.stride
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
        throw NSError(domain: "DimoInterpolation", code: 8, userInfo: [
            NSLocalizedDescriptionKey: "Vision flow buffer has no base address"
        ])
    }
    let pointer = base.assumingMemoryBound(to: Float.self)
    var values = [Float](repeating: 0, count: width * height * 2)
    for y in 0..<height {
        let row = pointer.advanced(by: y * stride)
        for x in 0..<width {
            let outputOffset = (y * width + x) * 2
            values[outputOffset] = row[x * 2]
            values[outputOffset + 1] = row[x * 2 + 1]
        }
    }
    return FloatFlow(width: width, height: height, values: values)
}

func adjustedFlow(
    _ flow: FloatFlow,
    source: Raster,
    target: Raster
) -> (FloatFlow, [String: Any]) {
    let sourceCenter = source.alphaCentroid()
    let targetCenter = target.alphaCentroid()
    let expectedDX = targetCenter.0 - sourceCenter.0
    let expectedDY = targetCenter.1 - sourceCenter.1

    var sumX: Float = 0
    var sumY: Float = 0
    var weight: Float = 0
    for y in 0..<source.height {
        for x in 0..<source.width {
            let alpha = source.pixels[(y * source.width + x) * 4 + 3]
            if alpha > 0.2 {
                let vector = flow.vector(x: x, y: y)
                sumX += vector.0 * alpha
                sumY += vector.1 * alpha
                weight += alpha
            }
        }
    }
    let meanX = weight > 0 ? sumX / weight : 0
    let meanY = weight > 0 ? sumY / weight : 0
    var flipX: Float = 1
    var flipY: Float = 1
    if abs(expectedDX) > 0.35 && meanX * expectedDX < 0 { flipX = -1 }
    if abs(expectedDY) > 0.35 && meanY * expectedDY < 0 { flipY = -1 }
    var adjusted = flow
    for index in stride(from: 0, to: adjusted.values.count, by: 2) {
        adjusted.values[index] *= flipX
        adjusted.values[index + 1] *= flipY
    }
    let report: [String: Any] = [
        "sourceCentroid": [sourceCenter.0, sourceCenter.1],
        "targetCentroid": [targetCenter.0, targetCenter.1],
        "expectedDelta": [expectedDX, expectedDY],
        "meanFlowBeforeSignCorrection": [meanX, meanY],
        "flowSign": [flipX, flipY],
    ]
    return (adjusted, report)
}

func bilinearPixel(_ raster: Raster, x: Float, y: Float) -> [Float] {
    if x < -1 || y < -1 || x > Float(raster.width) || y > Float(raster.height) {
        return [0, 0, 0, 0]
    }
    let x0 = Int(floor(x))
    let y0 = Int(floor(y))
    let fractionX = x - Float(x0)
    let fractionY = y - Float(y0)
    var result = [Float](repeating: 0, count: 4)
    for (sampleX, weightX) in [(x0, 1 - fractionX), (x0 + 1, fractionX)] {
        if sampleX < 0 || sampleX >= raster.width { continue }
        for (sampleY, weightY) in [(y0, 1 - fractionY), (y0 + 1, fractionY)] {
            if sampleY < 0 || sampleY >= raster.height { continue }
            let weight = weightX * weightY
            let offset = (sampleY * raster.width + sampleX) * 4
            for channel in 0..<4 {
                result[channel] += raster.pixels[offset + channel] * weight
            }
        }
    }
    return result
}

func bilinearFlow(_ flow: FloatFlow, x: Float, y: Float) -> (Float, Float) {
    let x0 = Int(floor(x))
    let y0 = Int(floor(y))
    let fractionX = x - Float(x0)
    let fractionY = y - Float(y0)
    var resultX: Float = 0
    var resultY: Float = 0
    var totalWeight: Float = 0
    for (sampleX, weightX) in [(x0, 1 - fractionX), (x0 + 1, fractionX)] {
        if sampleX < 0 || sampleX >= flow.width { continue }
        for (sampleY, weightY) in [(y0, 1 - fractionY), (y0 + 1, fractionY)] {
            if sampleY < 0 || sampleY >= flow.height { continue }
            let weight = weightX * weightY
            let vector = flow.vector(x: sampleX, y: sampleY)
            resultX += vector.0 * weight
            resultY += vector.1 * weight
            totalWeight += weight
        }
    }
    if totalWeight > 0 {
        resultX /= totalWeight
        resultY /= totalWeight
    }
    return (resultX, resultY)
}

func interpolate(
    first: Raster,
    second: Raster,
    forward: FloatFlow,
    backward: FloatFlow,
    fraction: Float
) -> Raster {
    let pixelCount = first.width * first.height
    var sums = [Float](repeating: 0, count: pixelCount * 4)
    var weights = [Float](repeating: 0, count: pixelCount)

    func splat(
        raster: Raster,
        flow: FloatFlow,
        distance: Float,
        temporalWeight: Float,
        sums: inout [Float],
        weights: inout [Float]
    ) {
        for y in 0..<raster.height {
            for x in 0..<raster.width {
                let vector = flow.vector(x: x, y: y)
                let destinationX = Float(x) + distance * vector.0
                let destinationY = Float(y) + distance * vector.1
                let baseX = Int(floor(destinationX))
                let baseY = Int(floor(destinationY))
                let fractionX = destinationX - Float(baseX)
                let fractionY = destinationY - Float(baseY)
                let sourceOffset = (y * raster.width + x) * 4
                for (targetX, weightX) in [(baseX, 1 - fractionX), (baseX + 1, fractionX)] {
                    if targetX < 0 || targetX >= raster.width { continue }
                    for (targetY, weightY) in [(baseY, 1 - fractionY), (baseY + 1, fractionY)] {
                        if targetY < 0 || targetY >= raster.height { continue }
                        let weight = temporalWeight * weightX * weightY
                        if weight <= 0 { continue }
                        let targetPixel = targetY * raster.width + targetX
                        let targetOffset = targetPixel * 4
                        weights[targetPixel] += weight
                        for channel in 0..<4 {
                            sums[targetOffset + channel] += raster.pixels[sourceOffset + channel] * weight
                        }
                    }
                }
            }
        }
    }

    // Move both endpoint images toward the requested time. Forward splatting
    // uses Vision's flow in its native direction and avoids the inverse-flow
    // approximation that produced doubled heads on large pose changes.
    splat(
        raster: first,
        flow: forward,
        distance: fraction,
        temporalWeight: 1 - fraction,
        sums: &sums,
        weights: &weights
    )
    splat(
        raster: second,
        flow: backward,
        distance: 1 - fraction,
        temporalWeight: fraction,
        sums: &sums,
        weights: &weights
    )

    var output = [Float](repeating: 0, count: pixelCount * 4)
    for pixel in 0..<pixelCount {
        let weight = weights[pixel]
        let offset = pixel * 4
        if weight > 0.0001 {
            for channel in 0..<4 {
                output[offset + channel] = sums[offset + channel] / weight
            }
            if output[offset + 3] < 0.02 {
                output[offset] = 0
                output[offset + 1] = 0
                output[offset + 2] = 0
                output[offset + 3] = 0
            }
        }
    }
    return Raster(width: first.width, height: first.height, pixels: output)
}

func usage() -> Never {
    fputs("usage: interpolate_cells_vision <input-dir> <output-dir> <factor> <report.json>\n", stderr)
    exit(2)
}

guard CommandLine.arguments.count == 5 else { usage() }
let inputURL = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
guard let factor = Int(CommandLine.arguments[3]), factor >= 2 else { usage() }
let reportURL = URL(fileURLWithPath: CommandLine.arguments[4])

let inputFiles = try FileManager.default.contentsOfDirectory(
    at: inputURL,
    includingPropertiesForKeys: nil
).filter { $0.pathExtension.lowercased() == "png" }.sorted {
    $0.lastPathComponent < $1.lastPathComponent
}
guard inputFiles.count >= 2 else {
    throw NSError(domain: "DimoInterpolation", code: 9, userInfo: [
        NSLocalizedDescriptionKey: "Need at least two PNG frames in \(inputURL.path)"
    ])
}
try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
try FileManager.default.createDirectory(
    at: reportURL.deletingLastPathComponent(),
    withIntermediateDirectories: true
)

let cgImages = try inputFiles.map(loadCGImage)
guard Set(cgImages.map { "\($0.width)x\($0.height)" }).count == 1 else {
    throw NSError(domain: "DimoInterpolation", code: 10, userInfo: [
        NSLocalizedDescriptionKey: "All input frames must have matching dimensions"
    ])
}
let rasters = try cgImages.map(rasterize)
var pairReports: [[String: Any]] = []
var outputIndex = 0

for index in 0..<rasters.count {
    let nextIndex = (index + 1) % rasters.count
    let first = rasters[index]
    let second = rasters[nextIndex]
    let rawForward = try opticalFlow(from: cgImages[index], to: cgImages[nextIndex])
    let rawBackward = try opticalFlow(from: cgImages[nextIndex], to: cgImages[index])
    let (forward, forwardReport) = adjustedFlow(rawForward, source: first, target: second)
    let (backward, backwardReport) = adjustedFlow(rawBackward, source: second, target: first)

    let originalName = String(format: "frame-%03d.png", outputIndex)
    try savePNG(first, to: outputURL.appendingPathComponent(originalName))
    outputIndex += 1
    for step in 1..<factor {
        let fraction = Float(step) / Float(factor)
        let inbetween = interpolate(
            first: first,
            second: second,
            forward: forward,
            backward: backward,
            fraction: fraction
        )
        let filename = String(format: "frame-%03d.png", outputIndex)
        try savePNG(inbetween, to: outputURL.appendingPathComponent(filename))
        outputIndex += 1
    }
    pairReports.append([
        "from": inputFiles[index].lastPathComponent,
        "to": inputFiles[nextIndex].lastPathComponent,
        "forward": forwardReport,
        "backward": backwardReport,
    ])
}

let report: [String: Any] = [
    "ok": outputIndex == rasters.count * factor,
    "method": "Vision high-accuracy bidirectional optical flow with native-direction premultiplied-RGBA forward splatting",
    "inputDirectory": inputURL.path,
    "outputDirectory": outputURL.path,
    "inputFrameCount": rasters.count,
    "factor": factor,
    "outputFrameCount": outputIndex,
    "loopClosureInterpolated": true,
    "pairs": pairReports,
]
let reportData = try JSONSerialization.data(
    withJSONObject: report,
    options: [.prettyPrinted, .sortedKeys]
)
try reportData.write(to: reportURL, options: .atomic)
print(String(data: reportData, encoding: .utf8)!)
