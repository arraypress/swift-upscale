//
//  FaceRestorer.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  Faces in old or damaged photographs, restored by a face model and put
//  back. Apple Vision finds each face and its outline; five points from the
//  outline align it to the FFHQ template in a 512 × 512 frame (FaceAlignment);
//  the model redraws the frame; the result goes back under a soft square cut
//  to Vision's person matte (FaceWarp), so the backdrop keeps its own grain.
//  Measured on 40 damaged CelebA-HQ faces, LPIPS 0.627 → 0.355 (0.322 with
//  the whole square, which there also cleans the synthetic damage around the
//  head — in a real print it left the square visible against the grain).
//

import CoreAI
import CoreGraphics
import CoreImage
import Foundation
import Vision

/// Restores the faces in a picture with GFPGAN or CodeFormer on Core AI.
public actor FaceRestorer {

    /// Which model this runs.
    public nonisolated let model: FaceModel

    private let function: InferenceFunction

    /// Loads `model`'s asset from `url` onto the GPU.
    ///
    /// - Throws: ``RestoreError/modelUnavailable(_:)`` when it will not load.
    public init(model: FaceModel, url: URL) async throws(RestoreError) {
        guard FileManager.default.fileExists(atPath: url.path) else { throw .modelUnavailable("no model at \(url.path)") }
        do {
            let loaded = try await AIModel(contentsOf: url, options: SpecializationOptions(preferredComputeUnitKind: .gpu))
            guard let function = try loaded.loadFunction(named: "main") else {
                throw RestoreError.modelUnavailable("\(url.lastPathComponent) has no main function")
            }
            self.function = function
        } catch let error as RestoreError {
            throw error
        } catch {
            throw .modelUnavailable("\(url.lastPathComponent): \(error)")
        }
        self.model = model
    }

    /// The faces Vision finds, as five alignment points each (top-left
    /// origin) with their boxes, largest first.
    public static func faces(in image: CGImage) throws(RestoreError) -> [(box: CGRect, points: [CGPoint])] {
        let request = VNDetectFaceLandmarksRequest()
        do { try VNImageRequestHandler(cgImage: image).perform([request]) } catch {
            throw .inference("face detection: \(error.localizedDescription)")
        }
        let size = CGSize(width: image.width, height: image.height)
        func points(_ region: VNFaceLandmarkRegion2D?) -> [CGPoint] {
            (region?.pointsInImage(imageSize: size) ?? []).map { CGPoint(x: $0.x, y: size.height - $0.y) }
        }
        var found: [(box: CGRect, points: [CGPoint])] = []
        for face in request.results ?? [] {
            guard let marks = face.landmarks,
                  let five = FaceAlignment.fivePoints(leftEye: points(marks.leftEye), rightEye: points(marks.rightEye),
                                                      nose: points(marks.nose), outerLips: points(marks.outerLips))
            else { continue }
            let b = face.boundingBox
            found.append((CGRect(x: b.minX * size.width, y: (1 - b.maxY) * size.height,
                                 width: b.width * size.width, height: b.height * size.height), five))
        }
        return found.sorted { $0.box.width * $0.box.height > $1.box.width * $1.box.height }
    }

    /// `image` with every face Vision finds restored.
    ///
    /// - Parameters:
    ///   - fidelity: CodeFormer's weight, 0…1 (0 = the codebook's face, 1 =
    ///     closest to the input); GFPGAN has none and ignores it.
    ///   - monochrome: Keep each pixel's tint and change only lightness — for
    ///     black-and-white and toned photographs, which GFPGAN would colour.
    ///   - canvas: The picture to paint the faces into, the same size as
    ///     `image` — say, `image` after deblurring, while the faces are read
    ///     from `image` itself (measured: GFPGAN given Restormer's output
    ///     scored LPIPS 0.338 against 0.316 given the original). `image` when nil.
    /// - Returns: The picture (unchanged where there is no face) and the faces.
    public func restore(_ image: CGImage, fidelity: Double = 0.7, monochrome: Bool = false,
                        into canvas: CGImage? = nil) async throws(RestoreError) -> FaceRestoration {
        if let canvas, canvas.width != image.width || canvas.height != image.height {
            throw .image("the canvas is \(canvas.width)×\(canvas.height), the picture \(image.width)×\(image.height)")
        }
        let found = try Self.faces(in: image)
        guard !found.isEmpty else { return FaceRestoration(image: canvas ?? image, faces: []) }
        let source = try RGBAImage(image)   // every face is cropped from here, never from an earlier paste
        var picture = try canvas.map { c throws(RestoreError) in try RGBAImage(c) } ?? source
        let person = Self.personMask(image)
        // Smallest first, so the largest face is painted last and wins any overlap.
        for face in found.reversed() {
            let transform = FaceAlignment.similarity(from: face.points, to: FaceAlignment.template)
            let crop = FaceWarp.crop(source, transform: transform)
            let restored = FaceWarp.keepTone(try await run(crop, fidelity: fidelity), from: crop, radius: Self.toneRadius)
            FaceWarp.paste(restored, into: &picture, transform: transform, monochrome: monochrome, within: person)
        }
        return FaceRestoration(image: try picture.cgImage(), faces: found.map(\.box))
    }

    /// The restored face keeps the original's light and colour at scales
    /// wider than this many frame pixels. On 40 damaged CelebA-HQ faces it
    /// cost nothing (LPIPS 0.3219 → 0.3215, 24.34 → 24.45 dB); in a print it
    /// stops GFPGAN re-lighting the backdrop around the head.
    static let toneRadius = 32

    /// Vision's person matte at the picture's size, one byte a pixel (255 =
    /// person), top row first; nil when Vision finds no one.
    static func personMask(_ image: CGImage) -> [UInt8]? {
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .accurate
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        guard (try? VNImageRequestHandler(cgImage: image).perform([request])) != nil,
              let buffer = request.results?.first?.pixelBuffer else { return nil }
        let matte = CIImage(cvPixelBuffer: buffer)
        let w = image.width, h = image.height
        let scaled = matte.transformed(by: CGAffineTransform(scaleX: CGFloat(w) / matte.extent.width,
                                                             y: CGFloat(h) / matte.extent.height))
        var out = [UInt8](repeating: 0, count: w * h)
        let context = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
        out.withUnsafeMutableBytes { raw in
            context.render(scaled, toBitmap: raw.baseAddress!, rowBytes: w, bounds: CGRect(x: 0, y: 0, width: w, height: h),
                           format: .L8, colorSpace: nil)
        }
        return out.contains { $0 > 127 } ? out : nil
    }

    /// One aligned 512² RGBA8 frame through the model.
    func run(_ frame: [UInt8], fidelity: Double) async throws(RestoreError) -> [UInt8] {
        let side = FaceAlignment.side, count = side * side
        let values = TileTensor.planar(rgba: frame, count: count, signed: false)
        var inputs: [String: NDArray] = ["x": NDArray(scalars: values.map { Float16($0) }, shape: [1, 3, side, side])]
        if model == .codeformer {
            inputs["w"] = NDArray(scalars: [Float16(Float(max(0, min(1, fidelity))))], shape: [1])
        }
        do {
            var outputs = try await function.run(inputs: inputs)
            guard let array = outputs.remove("output")?.ndArray else { throw RestoreError.inference("the model returned no output") }
            guard let values = TileTensor.floats(array, count: 3 * count) else {
                throw RestoreError.inference("unexpected output precision \(array.scalarType)")
            }
            return TileTensor.rgba(planar: values, count: count, signed: false)
        } catch let error as RestoreError {
            throw error
        } catch {
            throw .inference("\(error)")
        }
    }
}
