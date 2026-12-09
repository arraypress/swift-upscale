//
//  Deblurrer.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  Out-of-focus and soft pictures sharpened at their own size — Restormer's
//  single-image defocus model (Zamir et al., CVPR 2022; MIT), trained on real
//  defocus (DPDD). Run over 512-px tiles that share 64 px: its attention
//  spans the whole tile, and against the whole-picture network a 512 tile
//  scored 46.0 dB (384: 41.1, 256: 36.9, 128: 33.7) on six defocused Kodak
//  pictures.
//
//  Measured on 12 Kodak pictures (LPIPS, lower is better): Gaussian blur σ 1.5
//  0.346 → 0.253, σ 3 0.537 → 0.402; defocus disc r 3 0.359 → 0.225, r 6 0.539
//  → 0.313 (PSNR 23.5 → 24.8 dB). It also sharpens what was already sharp —
//  a clean picture came back at 28.7 dB of itself — so ``BlurMeasure`` decides
//  when it is worth running (``blurThreshold``).
//

import CoreAI
import CoreGraphics
import CoreImage
import Foundation

/// Removes defocus blur with Restormer on Core AI.
public actor Deblurrer {

    /// The Core AI asset's file name.
    public static let assetName = "restore-restormer-defocus-512-float16.aimodel"

    /// The ``BlurMeasure`` score from which a picture counts as blurred.
    /// On 12 Kodak pictures the sharp originals scored 0.18–0.30 and every
    /// blurred copy (σ 1.5 and 3, discs 3 and 6) 0.36–0.70: deblurring only
    /// from 0.32 gave LPIPS 0.239 over all 60, against 0.245 always and
    /// 0.356 never. Seven scanned old prints scored 0.13–0.30.
    public static let blurThreshold = 0.32

    static let tile = 512
    static let overlap = 64

    private let function: InferenceFunction
    private let context = CIContext(options: [.cacheIntermediates: false])

    /// Loads the asset at `url` onto the GPU.
    public init(url: URL) async throws(RestoreError) {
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
    }

    /// `image` deblurred, the same size; `nil` when cancelled between tiles.
    public func deblur(_ image: CGImage, isCancelled: (@Sendable () -> Bool)? = nil,
                       progress: (@Sendable (Double) -> Void)? = nil) async throws(RestoreError) -> CGImage? {
        guard let (source, width, height) = Tiling.normalised(CIImage(cgImage: image)) else {
            throw .image("an empty picture")
        }
        let painted: TileCanvas?
        do {
            painted = try await Tiling.paint(source, width: width, height: height, tile: Self.tile, scale: 1,
                                             overlap: Self.overlap, isCancelled: isCancelled, progress: progress) {
                try await self.run($0)
            }
        } catch let error as RestoreError {
            throw error
        } catch {
            throw .inference("\(error)")
        }
        guard let canvas = painted else { return nil }
        let picture = canvas.image(colorSpace: RGBAImage.space)
        guard let out = context.createCGImage(picture, from: CGRect(x: 0, y: 0, width: width, height: height),
                                              format: .RGBA8, colorSpace: RGBAImage.space) else {
            throw .image("could not render the deblurred picture")
        }
        return out
    }

    /// One tile through the model, RGBA8 out, top row first.
    private func run(_ crop: CIImage) async throws(RestoreError) -> [UInt8] {
        let tile = Self.tile, count = tile * tile
        var bytes = [UInt8](repeating: 0, count: count * 4)
        bytes.withUnsafeMutableBytes {
            context.render(crop, toBitmap: $0.baseAddress!, rowBytes: tile * 4,
                           bounds: CGRect(x: 0, y: 0, width: tile, height: tile), format: .RGBA8, colorSpace: RGBAImage.space)
        }
        let values = TileTensor.planar(rgba: bytes, count: count, signed: false)
        do {
            var outputs = try await function.run(inputs: ["x": NDArray(scalars: values.map { Float16($0) }, shape: [1, 3, tile, tile])])
            guard let array = outputs.remove("output")?.ndArray,
                  let result = TileTensor.floats(array, count: 3 * count) else {
                throw RestoreError.inference("the model returned no usable output")
            }
            return TileTensor.rgba(planar: result, count: count, signed: false)
        } catch let error as RestoreError {
            throw error
        } catch {
            throw .inference("\(error)")
        }
    }
}
