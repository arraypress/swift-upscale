//
//  FaceAlignment.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  Where a face goes in the model's 512 × 512 frame. GFPGAN and CodeFormer
//  were trained on FFHQ faces placed by five points — eye centres, nose tip,
//  mouth corners — on a fixed template (facexlib's). Apple Vision gives
//  outlines, not those five points, so they are read off the outlines: eye
//  = centre of the eye outline, nose = centre of the nose outline, mouth
//  corners = the outer lips' extremes along the line between the eyes.
//  Measured on 40 CelebA-HQ faces: a least-squares similarity puts those
//  points 8.47 px (in the 512 frame) from the template on average; fitting
//  the template to Vision's own mean shape only gets 8.32, so the points
//  agree with facexlib's and the rest is faces differing. (Pupils for the
//  eyes measured 8.54; the bottom of the nose crest 11.5.)
//

import CoreGraphics
import Foundation

/// Five-point face alignment to the FFHQ template, as pure arithmetic.
public enum FaceAlignment {

    /// The model's frame, in pixels.
    public static let side = 512

    /// facexlib's FFHQ template for 512 px: left eye, right eye, nose tip,
    /// left and right mouth corners (left = the picture's left), top-left origin.
    public static let template: [CGPoint] = [
        CGPoint(x: 192.98138, y: 239.94708), CGPoint(x: 318.90277, y: 240.1936),
        CGPoint(x: 256.63416, y: 314.01935), CGPoint(x: 201.26117, y: 371.41043),
        CGPoint(x: 313.08905, y: 371.15118),
    ]

    /// The five points from Vision's outlines, top-left origin, in the
    /// picture's pixels. `nil` when an outline is empty.
    public static func fivePoints(leftEye: [CGPoint], rightEye: [CGPoint], nose: [CGPoint],
                                  outerLips: [CGPoint]) -> [CGPoint]? {
        guard !leftEye.isEmpty, !rightEye.isEmpty, !nose.isEmpty, outerLips.count >= 2 else { return nil }
        var e1 = centre(leftEye), e2 = centre(rightEye)
        if e1.x > e2.x { swap(&e1, &e2) }
        let dx = e2.x - e1.x, dy = e2.y - e1.y
        let length = max(1e-6, (dx * dx + dy * dy).squareRoot())
        let ux = dx / length, uy = dy / length
        let along = outerLips.map { $0.x * ux + $0.y * uy }
        guard let low = along.indices.min(by: { along[$0] < along[$1] }),
              let high = along.indices.max(by: { along[$0] < along[$1] }) else { return nil }
        return [e1, e2, centre(nose), outerLips[low], outerLips[high]]
    }

    /// The least-squares similarity (rotation, uniform scale, translation —
    /// no reflection; Umeyama) taking `source` onto `target`.
    public static func similarity(from source: [CGPoint], to target: [CGPoint]) -> CGAffineTransform {
        precondition(source.count == target.count && source.count >= 2)
        let ms = centre(source), mt = centre(target)
        var a: CGFloat = 0, b: CGFloat = 0, n: CGFloat = 0
        for (s, t) in zip(source, target) {
            let sx = s.x - ms.x, sy = s.y - ms.y, tx = t.x - mt.x, ty = t.y - mt.y
            a += sx * tx + sy * ty
            b += sx * ty - sy * tx
            n += sx * sx + sy * sy
        }
        let c = a / max(n, 1e-12), s = b / max(n, 1e-12)
        // x' = c·x − s·y + tx,  y' = s·x + c·y + ty
        return CGAffineTransform(a: c, b: s, c: -s, d: c,
                                 tx: mt.x - (c * ms.x - s * ms.y), ty: mt.y - (s * ms.x + c * ms.y))
    }

    /// How many frame pixels one picture pixel becomes under `transform`.
    public static func scale(of transform: CGAffineTransform) -> CGFloat {
        (transform.a * transform.a + transform.b * transform.b).squareRoot()
    }

    static func centre(_ points: [CGPoint]) -> CGPoint {
        let n = CGFloat(points.count)
        return CGPoint(x: points.reduce(0) { $0 + $1.x } / n, y: points.reduce(0) { $0 + $1.y } / n)
    }
}
