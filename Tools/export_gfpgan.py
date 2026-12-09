# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "spandrel==0.4.1", "numpy", "pillow", "coreai-torch==0.4.4", "coreai-core==1.0.0"]
# ///
"""GFPGAN v1.4 (Wang, Li, Zhang, Shan — "Towards Real-World Blind Face Restoration with Generative Facial Prior",
CVPR 2021; Tencent ARC, Apache-2.0) → restore-gfpgan-v1.4-512-<dtype>.aimodel, checked against PyTorch float32.

    uv run Tools/export_gfpgan.py <GFPGANv1.4.pth> [--dtype float16|float32] [--out DIR]
    USE_OS_COREAI=1 uv run Tools/export_gfpgan.py <GFPGANv1.4.pth> --no-export crop.png …   # parity, on the GPU

The checkpoint is the authors' release (github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth,
SHA-256 e2cd4703…6be5ad). spandrel 0.4.1 builds GFPGANv1Clean from it — the "clean" architecture, with none of the
StyleGAN2 CUDA kernels that carry NVIDIA's non-commercial licence. Two changes for a fixed graph, neither changing
the arithmetic: the decoder's noise is the stored per-layer noise (randomize_noise=False — the network is then
deterministic), and each modulated convolution is rewritten from "scale the weights by the style, then convolve"
to "scale the input by the style, convolve with the constant weights, scale the output by the demodulation",
which is the same sum in a different order and keeps every weight a constant. The style is divided by 1024 on
the way in (it cancels): the authors' demodulation sums squared modulated weights to ~1e6, past float16's 65504,
and a float16 export of the network as written came back at 6.6–10 dB.

One entry point, `main`: `x` [1,3,512,512] RGB in 0…1 — a face aligned to the FFHQ five-point template — →
`output` [1,3,512,512] in 0…1 (clamped)."""
import argparse, asyncio, hashlib, shutil, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from spandrel import ModelLoader

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "exports"))
ap.add_argument("--no-export", action="store_true", help="skip the conversion; check the saved asset")
ap.add_argument("images", nargs="*", help="512x512 aligned face crops for the parity check")
args = ap.parse_args()
SHA256 = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"
digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
assert digest == SHA256, f"{args.checkpoint}: SHA-256 {digest}, expected the authors' GFPGANv1.4.pth ({SHA256})"
dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
torch.set_num_threads(4)


def load():
    net = ModelLoader().load_from_file(args.checkpoint).model.eval().float()
    print(f"{type(net).__name__}: {sum(p.numel() for p in net.parameters())/1e6:.2f} M parameters", flush=True)
    return net


reference = load()   # stays float32, the authors' modulated convolution


def constant_weight_modconv(module, scale=1024.0):
    """ModulatedConv2d with the style applied to the input and the demodulation to the output, in a range float16
    holds: the style (up to ~1000) is divided by `scale` first, which cancels between the convolution and the
    demodulation — the authors' sum of squared modulated weights reaches ~1e6 and overflows float16 (max 65504)."""
    squared = (module.weight[0].detach() ** 2).sum([2, 3])   # [out, in], a constant
    def forward(x, style):
        b, c, h, w = x.shape
        style = module.modulation(style) / scale                                       # [b, in]
        if module.sample_mode == "upsample":
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        elif module.sample_mode == "downsample":
            x = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        out = F.conv2d(x * style.view(b, c, 1, 1), module.weight[0], padding=module.padding)
        if module.demodulate:
            out = out * torch.rsqrt((style ** 2) @ squared.T + module.eps / scale ** 2).view(b, -1, 1, 1)
        else:
            out = out * scale
        return out
    module.forward = forward


class Wrapped(torch.nn.Module):
    """[0,1] RGB in, [0,1] RGB out, clamped — what the Swift side feeds and reads."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        return ((self.m(x * 2 - 1, return_rgb=False, randomize_noise=False)[0] + 1) / 2).clamp(0, 1)


import coreai.runtime as rt
out = Path(args.out)
path = out / f"restore-gfpgan-v1.4-512-{args.dtype}.aimodel"
if not args.no_export:
    from coreai.runtime import AIModelAssetMetadata
    from coreai_torch import TorchConverter, get_decomp_table
    net = load()
    n = 0
    for m in net.modules():
        if type(m).__name__ == "ModulatedConv2d":
            constant_weight_modconv(m); n += 1
    print("modulated convolutions rewritten:", n, flush=True)
    model = Wrapped(net).eval()
    with torch.no_grad():   # the rewrite is the same arithmetic: check before converting
        probe = torch.rand(1, 3, 512, 512)
        d = (model(probe) - Wrapped(reference)(probe)).abs().max().item()
    print(f"rewrite vs authors' modulated convolution: max |diff| {d:.2e}", flush=True)
    assert d < 1e-3
    model = model.to(dtype)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        exported = torch.export.export(model, args=(), kwargs={"x": torch.rand(1, 3, 512, 512).to(dtype)})
    exported = exported.run_decompositions(get_decomp_table())
    program = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=exported, input_names=["x"], output_names=["output"]).to_coreai()
    md = AIModelAssetMetadata()
    md.author = "X. Wang, Y. Li, H. Zhang, Y. Shan (GFPGAN, Tencent ARC); Core AI export by Upscale"
    md.license = "Apache-2.0"
    md.model_description = (f"GFPGAN v1.4 blind face restoration, 512x512, {args.dtype}. Entry 'main': x [1,3,512,512] RGB "
                            "0…1, a face aligned to the FFHQ five-point template -> output, clamped. Stored decoder noise. "
                            "Source: https://github.com/TencentARC/GFPGAN")
    md.creation_date = int(time.time())
    out.mkdir(parents=True, exist_ok=True)
    if path.exists(): shutil.rmtree(path)
    program.save_asset(path, md)
    print(f"saved {path} ({sum(f.stat().st_size for f in path.rglob('*'))/1e6:.0f} MB) in {time.time()-t0:.0f} s", flush=True)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


async def parity():
    options = None
    if rt.SpecializationOptions.is_supported():
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu())
    fn = (await rt.AIModel.load(str(path), specialization_options=options)).load_function("main")
    want_net = Wrapped(reference)
    scores, times = [], []
    for p in args.images:
        crop = np.asarray(Image.open(p).convert("RGB").resize((512, 512))).astype(np.float32) / 255
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].contiguous()
        with torch.no_grad(): want = want_net(x)[0].permute(1, 2, 0).numpy()
        t = time.time()
        got = (await fn({"x": rt.NDArray(data=x.to(dtype).contiguous())}))["output"].numpy().astype(np.float32)[0].transpose(1, 2, 0)
        times.append(time.time() - t)
        scores.append(psnr(want, got))
    print(f"parity vs PyTorch float32 over {len(scores)} faces: PSNR min {min(scores):.1f} dB, mean {np.mean(scores):.1f} dB; "
          f"Python runtime {np.median(times)*1000:.0f} ms/face (median)", flush=True)

if args.images:
    asyncio.run(parity())
