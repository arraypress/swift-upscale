//
//  FaceRestoration.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//

import CoreGraphics

/// A picture with its faces restored.
public struct FaceRestoration: @unchecked Sendable {
    /// The whole picture, the same size as the input.
    public let image: CGImage
    /// Each face restored, as Vision boxed it: top-left origin, in pixels,
    /// largest first.
    public let faces: [CGRect]
}
