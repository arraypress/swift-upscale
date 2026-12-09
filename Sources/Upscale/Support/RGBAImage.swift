//
//  RGBAImage.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  A picture as interleaved sRGB RGBA bytes, top row first — what the face
//  and deblur passes read and write — and back to a CGImage.
//

import CoreGraphics
import Foundation

/// Interleaved RGBA8 pixels in sRGB, top row first.
struct RGBAImage {

    let width: Int
    let height: Int
    var pixels: [UInt8]

    static let space = CGColorSpace(name: CGColorSpace.sRGB)!

    init(width: Int, height: Int, pixels: [UInt8]) {
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    /// `image` drawn into sRGB RGBA8 (alpha premultiplied onto opaque).
    init(_ image: CGImage) throws(RestoreError) {
        width = image.width
        height = image.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: image.width, height: image.height,
                                          bitsPerComponent: 8, bytesPerRow: image.width * 4, space: Self.space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard drawn else { throw .image("could not draw a \(image.width)×\(image.height) picture as RGBA") }
        pixels = bytes
    }

    /// The pixels as an opaque sRGB CGImage.
    func cgImage() throws(RestoreError) -> CGImage {
        var opaque = pixels
        for i in stride(from: 3, to: opaque.count, by: 4) { opaque[i] = 255 }
        guard let provider = CGDataProvider(data: Data(opaque) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: width * 4, space: Self.space,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw .image("could not make a \(width)×\(height) picture") }
        return image
    }
}
