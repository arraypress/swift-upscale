//
//  FaceWarp.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  Moving a face into the model's frame and back. The crop is OpenCV's
//  warpAffine (bilinear, integer pixel centres, a constant grey border
//  outside the picture — facexlib's (135, 133, 132)); the paste-back is
//  facexlib's soft square without a parsing model: full strength more than
//  w = side/20 picture pixels inside the frame's edge, falling to nothing at
//  the edge along a Gaussian edge (σ = 0.3·(w − 1) + 0.8, the blur
//  facexlib's kernel of 2w + 1 gets). The square is cut down to Vision's
//  person matte: GFPGAN smooths everything in its frame, and in a grainy
//  print the square showed against the backdrop's grain.
//

import CoreGraphics
import Foundation

/// The crop and paste-back around a face model.
enum FaceWarp {

    /// facexlib's border colour for the parts of the frame outside the picture.
    static let border: (Float, Float, Float) = (135, 133, 132)

    /// The `side`² frame `transform` (picture → frame) maps the face into,
    /// as RGBA8, top row first.
    static func crop(_ image: RGBAImage, transform: CGAffineTransform, side: Int = FaceAlignment.side) -> [UInt8] {
        let inverse = transform.inverted()
        var out = [UInt8](repeating: 255, count: side * side * 4)
        image.pixels.withUnsafeBufferPointer { src in
            for v in 0..<side {
                for u in 0..<side {
                    let p = CGPoint(x: u, y: v).applying(inverse)
                    let (r, g, b) = sample(src, width: image.width, height: image.height, x: Float(p.x), y: Float(p.y))
                    let o = (v * side + u) * 4
                    out[o] = byte(r); out[o + 1] = byte(g); out[o + 2] = byte(b)
                }
            }
        }
        return out
    }

    /// Paints the restored `face` (a `side`² RGBA8 frame) back into `image`
    /// through `transform`'s inverse with facexlib's soft square, and only
    /// as far as `matte` (one byte a picture pixel, 255 = all) allows. With
    /// `monochrome`, only the face's lightness moves: each pixel keeps its
    /// own tint (sepia stays sepia) and gains the difference in luma.
    static func paste(_ face: [UInt8], into image: inout RGBAImage, transform: CGAffineTransform,
                      monochrome: Bool, within matte: [UInt8]? = nil, side: Int = FaceAlignment.side) {
        let s = Float(FaceAlignment.scale(of: transform))
        guard s > 0 else { return }
        let edge = Float(side) / s / 20                      // w, in picture pixels
        let sigma = max(0.3, 0.3 * (edge - 1) + 0.8)
        let inverse = transform.inverted()
        let corners = [CGPoint(x: 0, y: 0), CGPoint(x: side - 1, y: 0), CGPoint(x: 0, y: side - 1),
                       CGPoint(x: side - 1, y: side - 1)].map { $0.applying(inverse) }
        let x0 = max(0, Int(floor(corners.map(\.x).min()!))), x1 = min(image.width - 1, Int(ceil(corners.map(\.x).max()!)))
        let y0 = max(0, Int(floor(corners.map(\.y).min()!))), y1 = min(image.height - 1, Int(ceil(corners.map(\.y).max()!)))
        guard x0 <= x1, y0 <= y1 else { return }
        let last = Float(side - 1), width = image.width
        face.withUnsafeBufferPointer { src in
            image.pixels.withUnsafeMutableBufferPointer { dst in
                for y in y0...y1 {
                    for x in x0...x1 {
                        let q = CGPoint(x: x, y: y).applying(transform)
                        let u = Float(q.x), v = Float(q.y)
                        guard u >= 0, v >= 0, u <= last, v <= last else { continue }
                        let inside = min(min(u, last - u), min(v, last - v)) / s
                        var alpha = 0.5 * (1 + erf((inside - edge) / (sigma * 1.41421356)))
                        if let matte { alpha *= Float(matte[y * width + x]) / 255 }
                        guard alpha > 0.001 else { continue }
                        let (r, g, b) = sample(src, width: side, height: side, x: u, y: v)
                        let o = (y * width + x) * 4
                        let or = Float(dst[o]), og = Float(dst[o + 1]), ob = Float(dst[o + 2])
                        if monochrome {
                            let lift = alpha * ((0.299 * r + 0.587 * g + 0.114 * b) - (0.299 * or + 0.587 * og + 0.114 * ob))
                            dst[o] = byte(or + lift); dst[o + 1] = byte(og + lift); dst[o + 2] = byte(ob + lift)
                        } else {
                            dst[o] = byte(or + alpha * (r - or)); dst[o + 1] = byte(og + alpha * (g - og))
                            dst[o + 2] = byte(ob + alpha * (b - ob))
                        }
                    }
                }
            }
        }
    }

    /// `face` with the broad tone of `crop`: the restored face's detail over
    /// the original's light and colour at scales wider than `radius` frame
    /// pixels (three box blurs, about a Gaussian of σ ≈ radius). GFPGAN
    /// re-lights the whole frame — background included — and without this
    /// the frame's square shows in a plain backdrop.
    static func keepTone(_ face: [UInt8], from crop: [UInt8], radius: Int, side: Int = FaceAlignment.side) -> [UInt8] {
        guard radius > 0 else { return face }
        var out = face
        for channel in 0..<3 {
            var a = [Float](repeating: 0, count: side * side), b = a
            for i in 0..<(side * side) { a[i] = Float(face[i * 4 + channel]); b[i] = Float(crop[i * 4 + channel]) }
            let la = lowPass(a, side: side, radius: radius), lb = lowPass(b, side: side, radius: radius)
            for i in 0..<(side * side) { out[i * 4 + channel] = byte(a[i] - la[i] + lb[i]) }
        }
        return out
    }

    /// Three passes of a box blur, edges clamped.
    static func lowPass(_ values: [Float], side: Int, radius: Int) -> [Float] {
        var v = values, tmp = values
        let n = Float(2 * radius + 1)
        for _ in 0..<3 {
            for horizontal in [true, false] {
                for line in 0..<side {
                    @inline(__always) func at(_ k: Int) -> Int {
                        let c = min(side - 1, max(0, k))
                        return horizontal ? line * side + c : c * side + line
                    }
                    var sum: Float = 0
                    for k in -radius...radius { sum += v[at(k)] }
                    for k in 0..<side {
                        tmp[at(k)] = sum / n
                        sum += v[at(k + radius + 1)] - v[at(k - radius)]
                    }
                }
                swap(&v, &tmp)
            }
        }
        return v
    }

    /// Bilinear RGB at (`x`, `y`) in pixel-centre coordinates; neighbours
    /// outside the picture read as ``border``.
    @inline(__always)
    static func sample(_ p: UnsafeBufferPointer<UInt8>, width: Int, height: Int, x: Float, y: Float) -> (Float, Float, Float) {
        let fx = floor(x), fy = floor(y)
        let ix = Int(fx), iy = Int(fy)
        let ax = x - fx, ay = y - fy
        @inline(__always) func tap(_ px: Int, _ py: Int) -> (Float, Float, Float) {
            if px < 0 || py < 0 || px >= width || py >= height { return border }
            let o = (py * width + px) * 4
            return (Float(p[o]), Float(p[o + 1]), Float(p[o + 2]))
        }
        let t00 = tap(ix, iy), t10 = tap(ix + 1, iy), t01 = tap(ix, iy + 1), t11 = tap(ix + 1, iy + 1)
        let w00 = (1 - ax) * (1 - ay), w10 = ax * (1 - ay), w01 = (1 - ax) * ay, w11 = ax * ay
        let r = w00 * t00.0 + w10 * t10.0 + w01 * t01.0 + w11 * t11.0
        let g = w00 * t00.1 + w10 * t10.1 + w01 * t01.1 + w11 * t11.1
        let b = w00 * t00.2 + w10 * t10.2 + w01 * t01.2 + w11 * t11.2
        return (r, g, b)
    }

    @inline(__always)
    static func byte(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v + 0.5))) }
}
