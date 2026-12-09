//
//  FaceModel.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//

/// The face restorers ``FaceRestorer`` runs, by the name a person types.
///
/// Measured on 40 CelebA-HQ faces (not in either model's FFHQ training set)
/// with CelebA-Test-style damage — blur σ 0.1–10, ×0.8–8 down and back,
/// noise up to 20, JPEG 60–100 — through the whole find, align, restore and
/// paste-back path (LPIPS, lower is better): damaged 0.632, GFPGAN 0.316,
/// CodeFormer at fidelity 0.7 0.314, at 0.5 0.318. The two are a tie; GFPGAN
/// is the default because its licence allows any use.
public enum FaceModel: String, CaseIterable, Sendable {
    /// GFPGAN v1.4 (Tencent ARC) — Apache-2.0, the default.
    case gfpgan
    /// CodeFormer (S-Lab, NTU) — NON-COMMERCIAL (NTU S-Lab License 1.0).
    /// Never downloaded: built on the user's own Mac by
    /// `Tools/export_codeformer.py`.
    case codeformer

    /// The Core AI asset's file name.
    public var assetName: String {
        switch self {
        case .gfpgan: return "restore-gfpgan-v1.4-512-float16.aimodel"
        case .codeformer: return "restore-codeformer-512-float16.aimodel"
        }
    }

    /// The weights' licence, in a few words.
    public var licence: String {
        switch self {
        case .gfpgan: return "Apache-2.0"
        case .codeformer: return "NTU S-Lab License 1.0 (non-commercial)"
        }
    }

    /// Whether the weights may only be used non-commercially.
    public var isNonCommercial: Bool { self == .codeformer }

    /// Where the asset is published, pinned to the commit measured — `nil`
    /// for a model that is never redistributed.
    public var publication: (repository: String, revision: String)? {
        switch self {
        case .gfpgan: return (RestoreCatalog.gfpgan.repository, RestoreCatalog.gfpgan.revision)
        case .codeformer: return nil
        }
    }
}
