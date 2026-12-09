# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "spandrel==0.4.1", "spandrel_extra_arches==0.2.0", "numpy", "pillow", "coreai-torch==0.4.4", "coreai-core==1.0.0"]
# ///
"""Restormer, single-image defocus deblurring (Zamir, Arora, Khan, Hayat, Khan, Yang — "Restormer: Efficient
Transformer for High-Resolution Image Restoration", CVPR 2022; MIT) → restore-restormer-defocus-<tile>-<dtype>.aimodel,
a fixed-tile Core AI asset, checked against PyTorch float32.

    uv run Tools/export_restormer.py <single_image_defocus_deblurring.pth> [--tile 512] [--dtype float16|float32]
    USE_OS_COREAI=1 uv run Tools/export_restormer.py <ckpt> --no-export image …     # parity, on the GPU

The checkpoint is the authors' release (github.com/swz30/Restormer/releases/download/v1.0/
single_image_defocus_deblurring.pth, SHA-256 7dce451f…4c9e, trained on DPDD real defocus); spandrel builds the
authors' architecture from it; its layer norms' x.var() is written out as the mean squared deviation (the
converter has no lowering for aten.var), the same arithmetic. Its attention is across channels over the whole input, so a tile sees
less than the whole picture: measured on six defocused Kodak pictures (disc radius 6), tiles of 128/256/384/512 px
matched the whole-picture output at 33.7/36.9/41.1/46.0 dB and scored 24.21/24.40/24.49/24.56 dB against the sharp
originals (whole picture 24.69, blurred input 23.48) — hence 512.

One entry point, `main`: `x` [1,3,tile,tile] RGB in 0…1 → `output` [1,3,tile,tile] in 0…1 (clamped). Parity: three
random tiles per image, PSNR of the asset against the float32 network on the GPU through the OS's Core AI."""
import argparse, asyncio, hashlib, shutil, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
import spandrel_extra_arches
from spandrel import ModelLoader

spandrel_extra_arches.install()
ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--tile", type=int, default=512)
ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "exports"))
ap.add_argument("--no-export", action="store_true", help="skip the conversion; check the saved asset")
ap.add_argument("images", nargs="*")
args = ap.parse_args()
assert args.tile % 8 == 0, "Restormer halves the size three times: the tile must be a multiple of 8"
SHA256 = "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e"
digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
assert digest == SHA256, f"{args.checkpoint}: SHA-256 {digest}, expected the authors' defocus checkpoint ({SHA256})"
dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
torch.set_num_threads(4)
reference = ModelLoader().load_from_file(args.checkpoint).model.eval().float()
print(f"Restormer: {sum(p.numel() for p in reference.parameters())/1e6:.2f} M parameters", flush=True)


def plain_layer_norms(net):
    """The authors' layer norms take x.var(), which the converter has no lowering for: the same variance, written out."""
    n = 0
    for m in net.modules():
        name = type(m).__name__
        if name == "WithBias_LayerNorm":
            def f(x, m=m):
                mu = x.mean(-1, keepdim=True); var = ((x - mu) ** 2).mean(-1, keepdim=True)
                return (x - mu) / torch.sqrt(var + 1e-5) * m.weight + m.bias
            m.forward = f; n += 1
        elif name == "BiasFree_LayerNorm":
            def f(x, m=m):
                mu = x.mean(-1, keepdim=True); var = ((x - mu) ** 2).mean(-1, keepdim=True)
                return x / torch.sqrt(var + 1e-5) * m.weight
            m.forward = f; n += 1
    return n


class Wrapped(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x).clamp(0, 1)


import coreai.runtime as rt
out = Path(args.out)
path = out / f"restore-restormer-defocus-{args.tile}-{args.dtype}.aimodel"
if not args.no_export:
    from coreai.runtime import AIModelAssetMetadata
    from coreai_torch import TorchConverter, get_decomp_table
    net = ModelLoader().load_from_file(args.checkpoint).model.eval()
    print("layer norms rewritten:", plain_layer_norms(net), flush=True)
    with torch.no_grad():
        probe = torch.rand(1, 3, 64, 64)
        d = (net(probe) - reference(probe)).abs().max().item()
    print(f"rewrite vs authors' layer norms: max |diff| {d:.2e}", flush=True)
    assert d < 1e-4
    model = Wrapped(net).to(dtype)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        exported = torch.export.export(model, args=(), kwargs={"x": torch.rand(1, 3, args.tile, args.tile).to(dtype)})
    exported = exported.run_decompositions(get_decomp_table())
    program = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=exported, input_names=["x"], output_names=["output"]).to_coreai()
    md = AIModelAssetMetadata()
    md.author = "S. W. Zamir, A. Arora, S. Khan, M. Hayat, F. S. Khan, M.-H. Yang (Restormer); Core AI export by Upscale"
    md.license = "MIT"
    md.model_description = (f"Restormer single-image defocus deblurring, {args.tile}x{args.tile} tile, {args.dtype}. "
                            f"Entry 'main': x [1,3,{args.tile},{args.tile}] RGB 0…1 -> output, clamped. Source: https://github.com/swz30/Restormer")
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
