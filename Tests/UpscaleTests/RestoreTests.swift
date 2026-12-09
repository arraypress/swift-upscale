//
//  RestoreTests.swift
//  UpscaleTests
//
//  Created by David Sherlock on 2026.
//
//  The restoration parts that need no model: the face alignment arithmetic,
//  the crop and paste-back, the blur score and where the assets come from.
//  The models themselves were checked against PyTorch by the export scripts
//  in Tools/ (GFPGAN 55–62 dB, CodeFormer 44–57 dB, Restormer 69–75 dB).
//

import CoreGraphics
import Foundation
import Testing
@testable import Upscale

@Suite("Face alignment")
struct FaceAlignmentTests {

    @Test("The template maps onto itself")
    func identity() {
        let t = FaceAlignment.similarity(from: FaceAlignment.template, to: FaceAlignment.template)
        #expect(abs(t.a - 1) < 1e-9 && abs(t.b) < 1e-9 && abs(t.tx) < 1e-6 && abs(t.ty) < 1e-6)
    }

    @Test("A face half the size, turned 30° and moved, is found exactly")
    func recoversSimilarity() {
        let angle = CGFloat.pi / 6
        let known = CGAffineTransform(a: 0.5 * cos(angle), b: 0.5 * sin(angle), c: -0.5 * sin(angle), d: 0.5 * cos(angle), tx: 140, ty: -35)
        let face = FaceAlignment.template.map { $0.applying(known) }
        let back = FaceAlignment.similarity(from: face, to: FaceAlignment.template)
        for (p, q) in zip(face.map { $0.applying(back) }, FaceAlignment.template) {
            #expect(abs(p.x - q.x) < 1e-6 && abs(p.y - q.y) < 1e-6)
        }
        #expect(abs(FaceAlignment.scale(of: back) - 2) < 1e-9)
    }

    @Test("Five points: eyes ordered left to right, mouth corners along the eye line")
    func fivePoints() {
        // Eyes given the "wrong" way round (Vision's left eye is the person's left).
        let right = [CGPoint(x: 290, y: 100), CGPoint(x: 310, y: 100)]
        let left = [CGPoint(x: 190, y: 100), CGPoint(x: 210, y: 100)]
        let lips = [CGPoint(x: 220, y: 200), CGPoint(x: 250, y: 210), CGPoint(x: 280, y: 200), CGPoint(x: 250, y: 190)]
        let five = FaceAlignment.fivePoints(leftEye: right, rightEye: left, nose: [CGPoint(x: 250, y: 150)], outerLips: lips)
        #expect(five == [CGPoint(x: 200, y: 100), CGPoint(x: 300, y: 100), CGPoint(x: 250, y: 150),
                         CGPoint(x: 220, y: 200), CGPoint(x: 280, y: 200)])
        #expect(FaceAlignment.fivePoints(leftEye: [], rightEye: left, nose: [CGPoint(x: 1, y: 1)], outerLips: lips) == nil)
    }
}

@Suite("Crop and paste-back")
struct FaceWarpTests {

    func gradient(_ w: Int, _ h: Int) -> RGBAImage {
        var p = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h { for x in 0..<w { let o = (y * w + x) * 4; p[o] = UInt8(x % 256); p[o + 1] = UInt8(y % 256); p[o + 2] = 80 } }
        return RGBAImage(width: w, height: h, pixels: p)
    }

    @Test("At 1:1 the crop is the picture; outside it, facexlib's grey")
    func cropIdentity() {
        let image = gradient(600, 600)
        let crop = FaceWarp.crop(image, transform: CGAffineTransform(translationX: -50, y: -60))
        #expect(crop[(10 * 512 + 20) * 4] == image.pixels[(70 * 600 + 70) * 4])
        let outside = FaceWarp.crop(image, transform: CGAffineTransform(translationX: 300, y: 0))
        #expect(Array(outside[0..<3]) == [135, 133, 132])
    }

    @Test("Pasting the crop back changes nothing; outside the frame nothing moves")
    func pasteRoundTrip() {
        var image = gradient(1000, 800)
        let original = image
        let t = CGAffineTransform(a: 2, b: 0, c: 0, d: 2, tx: -400, ty: -300)   // a 256 px face, scaled up 2×
        FaceWarp.paste(FaceWarp.crop(image, transform: t), into: &image, transform: t, monochrome: false)
        var worst = 0
        for i in stride(from: 0, to: image.pixels.count, by: 4) { worst = max(worst, abs(Int(image.pixels[i]) - Int(original.pixels[i]))) }
        #expect(worst <= 2)   // bilinear there and back
        #expect(image.pixels[0..<4] == original.pixels[0..<4])
    }

    @Test("Monochrome paste keeps each pixel's tint and moves only lightness")
    func monochrome() {
        var sepia = RGBAImage(width: 600, height: 600, pixels: [UInt8](repeating: 0, count: 600 * 600 * 4))
        for i in stride(from: 0, to: sepia.pixels.count, by: 4) { sepia.pixels[i] = 120; sepia.pixels[i + 1] = 100; sepia.pixels[i + 2] = 80 }
        let face = [UInt8](repeating: 200, count: 512 * 512 * 4)       // a brighter grey face
        let t = CGAffineTransform(translationX: -44, y: -44)
        FaceWarp.paste(face, into: &sepia, transform: t, monochrome: true)
        let o = (300 * 600 + 300) * 4
        let r = Int(sepia.pixels[o]), g = Int(sepia.pixels[o + 1]), b = Int(sepia.pixels[o + 2])
        #expect(r - g == 20 && g - b == 20)        // the tint survives
        #expect(r > 120)                            // and it is lighter
    }
}

@Suite("Blur score")
struct BlurMeasureTests {

    func stripes(_ blur: Int) -> [Float] {
        let w = 200, h = 200
        var g = [Float](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w { g[y * w + x] = (x / 25 + y / 25) % 2 == 0 ? 220 : 30 } }
        guard blur > 0 else { return g }
        var out = g
        for y in 0..<h { for x in 0..<w {
            var s: Float = 0, n: Float = 0
            for dy in -blur...blur { for dx in -blur...blur {
                let yy = min(h - 1, max(0, y + dy)), xx = min(w - 1, max(0, x + dx)); s += g[yy * w + xx]; n += 1 } }
            out[y * w + x] = s / n } }
        return out
    }

    @Test("Sharp scores low, blurred scores past the deblur threshold, and more blur scores higher")
    func ordering() {
        let sharp = BlurMeasure.score(grey: stripes(0), width: 200, height: 200)
        let soft = BlurMeasure.score(grey: stripes(3), width: 200, height: 200)
        let softer = BlurMeasure.score(grey: stripes(6), width: 200, height: 200)
        #expect(sharp < Deblurrer.blurThreshold)
        #expect(soft > Deblurrer.blurThreshold, "sharp \(sharp) soft \(soft) softer \(softer)")
        #expect(softer > soft)
    }
}

@Suite("Restoration assets")
struct RestoreCatalogTests {

    @Test("Every restore asset comes from arraypress, pinned; CodeFormer is the non-commercial one")
    func publication() {
        for record in [RestoreCatalog.gfpgan, RestoreCatalog.codeformer, RestoreCatalog.deblur] {
            #expect(record.repository.hasPrefix("arraypress/"))
            #expect(record.revision.count == 40 && record.revision.allSatisfy(\.isHexDigit), "\(record.repository) \(record.revision)")
        }
        #expect(FaceModel.codeformer.publication?.repository == "arraypress/restore-codeformer" && FaceModel.codeformer.isNonCommercial)
        #expect(FaceModel.gfpgan.publication?.repository == "arraypress/restore-gfpgan" && !FaceModel.gfpgan.isNonCommercial)
        #expect(RestoreCatalog.codeformer.path == "restore-codeformer-v0.1.0-512-float16.aimodel")
    }
}
