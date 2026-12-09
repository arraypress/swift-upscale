//
//  RestoreError.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//

import Foundation

/// Why a restoration could not run.
public enum RestoreError: Error, LocalizedError, Sendable, Equatable {

    /// The model is missing or unreadable.
    case modelUnavailable(String)

    /// The model failed to run, or returned something it should not have.
    case inference(String)

    /// The picture could not be read or written as pixels.
    case image(String)

    public var errorDescription: String? {
        switch self {
        case .modelUnavailable(let why): return "the restoration model could not be loaded: \(why)"
        case .inference(let why): return "restoration failed: \(why)"
        case .image(let why): return "the picture could not be processed: \(why)"
        }
    }
}
