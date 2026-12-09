//
//  RestoreCatalog.swift
//  Upscale
//
//  Created by David Sherlock on 2026.
//
//  Where the restoration assets are published: arraypress repositories on
//  Hugging Face, each pinned to the commit the README's numbers were measured
//  on. CodeFormer is not here — its licence keeps it on the machine that
//  built it.
//

/// Publication records for the restoration models.
public enum RestoreCatalog {

    /// GFPGAN v1.4, Apache-2.0.
    public static let gfpgan = (repository: "arraypress/restore-gfpgan",
                                revision: "86c43e32ea9a470c1d5a23f50f4fe4ddad96b8f3",
                                path: FaceModel.gfpgan.assetName)

    /// Restormer, single-image defocus deblurring, MIT.
    public static let deblur = (repository: "arraypress/restore-deblur-restormer",
                                revision: "4913e5fec0bffa8ca90fa58e0119683b4c68acb8",
                                path: Deblurrer.assetName)
}
