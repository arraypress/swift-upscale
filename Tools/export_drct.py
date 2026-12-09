# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "spandrel==0.4.1", "numpy", "pillow", "coreai-torch==0.4.4", "coreai-core==1.0.0"]
# ///
"""DRCT-L ×4 (Hsu, Lee, Chou — "DRCT: Saving Image Super-resolution away from Information Bottleneck", CVPRW 2024;
MIT) → upscale-drct-l-x4-<tile>-<dtype>.aimodel, a fixed-tile Core AI asset, checked against PyTorch float32.

    uv run Tools/export_drct.py <DRCT-L_X4.pth> [--tile 128] [--dtype float16|float32] [--out DIR]
    USE_OS_COREAI=1 uv run Tools/export_drct.py <DRCT-L_X4.pth> --no-export image …     # parity, on the GPU

The checkpoint is the authors' own release (model zoo, Google Drive id 1bVxvA6QFbne2se0CQJ-jyHFy94UOi3h5,
`DRCT-L_X4.pth`, SHA-256 a99044c0…8d64b); spandrel 0.4.1 builds the authors' architecture from it. One change for
the runtime, the same one SwinIR-L needed: every shifted-window block's attention mask is precomputed for the tile
(the network rebuilds it per call at any size but the one it was built for, with in-place indexed writes).

One entry point, `main`: `x` [1,3,tile,tile] RGB in 0…1 → `output` [1,3,4·tile,4·tile] in 0…1 (clamped) — the
contract of the SwinIR-L asset, so the Swift host tiles it the same way. Parity: three random tiles per image,
PSNR of the asset against the float32 network, run on the GPU through the OS's Core AI (USE_OS_COREAI=1 must be
set before coreai is imported, so it is its own run with --no-export; the in-package runtime is CPU-only)."""
import argparse, asyncio, hashlib, shutil, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from spandrel import ModelLoader

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--tile", type=int, default=128)
ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "exports"))
ap.add_argument("--no-export", action="store_true", help="skip the conversion; check the saved asset")
ap.add_argument("images", nargs="*")
args = ap.parse_args()
SHA256 = "a99044c0275699d1a296ae21b8f322fa8c65d7b9be2213ee2a3dcc280ab8d64b"
digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
assert digest == SHA256, f"{args.checkpoint}: SHA-256 {digest}, expected the authors' DRCT-L_X4.pth ({SHA256})"
dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
torch.set_num_threads(4)

reference = ModelLoader().load_from_file(args.checkpoint).model.eval().float()   # stays float32
desc = ModelLoader().load_from_file(args.checkpoint)
print(f"{type(desc.model).__name__} ×{desc.scale}: {sum(p.numel() for p in desc.model.parameters())/1e6:.2f} M parameters", flush=True)


def plan_masks(net, size):
    """Precompute every shifted block's mask for the tile, so it is a constant in the graph."""
    n = 0
    for m in net.modules():
        if type(m).__name__ == "SwinTransformerBlock":
            m.input_resolution = (size, size)
            if m.shift_size > 0:
                m.attn_mask = m.calculate_mask((size, size))
            n += 1
    for m in net.modules():
        if hasattr(m, "input_resolution") and type(m).__name__ != "SwinTransformerBlock":
            m.input_resolution = (size, size)
    return n


print("blocks planned for the tile:", plan_masks(desc.model, args.tile), flush=True)


class Wrapped(torch.nn.Module):
    """[0,1] RGB in, [0,1] RGB out, clamped — what the Swift side feeds and reads."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x).clamp(0, 1)


import coreai.runtime as rt
out = Path(args.out)
path = out / f"upscale-drct-l-x4-{args.tile}-{args.dtype}.aimodel"
if not args.no_export:
    from coreai.runtime import AIModelAssetMetadata
    from coreai_torch import TorchConverter, get_decomp_table
    model = Wrapped(desc.model.eval()).to(dtype)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        exported = torch.export.export(model, args=(), kwargs={"x": torch.rand(1, 3, args.tile, args.tile).to(dtype)})
    exported = exported.run_decompositions(get_decomp_table())
    program = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=exported, input_names=["x"], output_names=["output"]).to_coreai()
    md = AIModelAssetMetadata()
    md.author = "C.-C. Hsu, C.-M. Lee, Y.-S. Chou (DRCT); Core AI export by Upscale"
    md.license = "MIT"
    md.model_description = (f"DRCT-L ×4 (classical, bicubic-trained), {args.tile}x{args.tile} -> {args.tile*4}x{args.tile*4} tile, "
                            f"{args.dtype}. Entry 'main': x [1,3,{args.tile},{args.tile}] RGB 0…1 -> output, clamped. "
                            "Source: https://github.com/ming053l/DRCT")
    md.creation_date = int(time.time())
    out.mkdir(parents=True, exist_ok=True)
    if path.exists(): shutil.rmtree(path)
    program.save_asset(path, md)
    print(f"saved {path} ({sum(f.stat().st_size for f in path.rglob('*'))/1e6:.0f} MB) in {time.time()-t0:.0f} s", flush=True)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


async def parity():
    tiles, rng = [], np.random.default_rng(0)
    for p in args.images:
        im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255
        h, w, _ = im.shape
        for _ in range(3):
            y = int(rng.integers(0, max(1, h - args.tile))); x = int(rng.integers(0, max(1, w - args.tile)))
            crop = im[y:y + args.tile, x:x + args.tile]
            if crop.shape[:2] == (args.tile, args.tile): tiles.append(crop)
    if not tiles: tiles = [np.random.default_rng(1).random((args.tile, args.tile, 3), dtype=np.float32)]
    options = None
    if rt.SpecializationOptions.is_supported():
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu())
    fn = (await rt.AIModel.load(str(path), specialization_options=options)).load_function("main")
    scores, times = [], []
    for crop in tiles:
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].contiguous()
        with torch.no_grad(): want = reference(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        t = time.time()
        got = (await fn({"x": rt.NDArray(data=x.to(dtype).contiguous())}))["output"].numpy().astype(np.float32)[0].transpose(1, 2, 0)
        times.append(time.time() - t)
        scores.append(psnr(want, got))
    print(f"parity vs PyTorch float32 over {len(scores)} tiles: PSNR min {min(scores):.1f} dB, mean {np.mean(scores):.1f} dB; "
          f"Python runtime {np.median(times)*1000:.0f} ms/tile (median)", flush=True)

if args.images:
    asyncio.run(parity())
