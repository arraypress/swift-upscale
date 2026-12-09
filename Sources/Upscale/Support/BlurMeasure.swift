//
//  BlurMeasure.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  How blurred a picture is, without a sharp copy to compare with: Crété-
//  Roffet et al.'s "blur effect" (SPIE 2007). Blur the picture again with a
//  9-pixel box; a sharp picture loses much of its pixel-to-pixel variation,
//  a blurred one little. 0 is sharp, 1 is as blurred as it can get; the
//  larger of the horizontal and vertical scores counts. Measured on the
//  greyscale picture at no more than 1024 px on the long side.
//

import CoreGraphics
import Foundation

/// A no-reference blur score.
public enum BlurMeasure {

    /// The long side the score is measured at.
    public static let measuredSide = 1024

    /// The blur score of `image`, 0 (sharp) … 1.
    public static func score(of image: CGImage) -> Double? {
        guard let (grey, width, height) = greyscale(image) else { return nil }
        return score(grey: grey, width: width, height: height)
    }

    /// The blur score of a greyscale picture, row-major.
    public static func score(grey: [Float], width: Int, height: Int) -> Double {
        guard width > 10, height > 10 else { return 0 }
        func axis(horizontal: Bool) -> Double {
            let (outer, inner) = horizontal ? (height, width) : (width, height)
            var sharp = 0.0, variation = 0.0
            var line = [Float](repeating: 0, count: inner), box = [Float](repeating: 0, count: inner)
            for o in 0..<outer {
                for i in 0..<inner { line[i] = horizontal ? grey[o * width + i] : grey[i * width + o] }
                // 9-tap box, edges clamped
                for i in 0..<inner {
                    var sum: Float = 0
                    for k in -4...4 { sum += line[min(inner - 1, max(0, i + k))] }
                    box[i] = sum / 9
                }
                // differences between neighbours, skipping the first and last (the authors' [1:-1])
                for i in 1..<(inner - 2) {
                    let dF = abs(line[i + 1] - line[i]), dB = abs(box[i + 1] - box[i])
                    sharp += Double(dF)
                    variation += Double(max(0, dF - dB))
                }
            }
            return sharp > 0 ? (sharp - variation) / sharp : 0
        }
        return max(axis(horizontal: true), axis(horizontal: false))
    }

    /// The picture as luma (ITU-R 601), scaled down to ``measuredSide``.
    static func greyscale(_ image: CGImage) -> ([Float], Int, Int)? {
        let s = min(1, Double(measuredSide) / Double(max(image.width, image.height)))
        let width = max(1, Int((Double(image.width) * s).rounded())), height = max(1, Int((Double(image.height) * s).rounded()))
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let ok = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: RGBAImage.space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard ok else { return nil }
        var grey = [Float](repeating: 0, count: width * height)
        for i in 0..<(width * height) {
            grey[i] = 0.299 * Float(bytes[i * 4]) + 0.587 * Float(bytes[i * 4 + 1]) + 0.114 * Float(bytes[i * 4 + 2])
        }
        return (grey, width, height)
    }
}
