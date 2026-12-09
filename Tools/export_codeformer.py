# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch==2.13.0", "spandrel==0.4.1", "spandrel_extra_arches==0.2.0", "numpy", "pillow", "coreai-torch==0.4.4", "coreai-core==1.0.0"]
# ///
"""CodeFormer (Zhou, Chan, Li, Loy — "Towards Robust Blind Face Restoration with Codebook Lookup Transformer",
NeurIPS 2022) → restore-codeformer-512-<dtype>.aimodel, built on THIS Mac for THIS user only.

    uv run Tools/export_codeformer.py [--checkpoint codeformer.pth] [--install] [--keep] [--dtype float16|float32]
    USE_OS_COREAI=1 uv run Tools/export_codeformer.py --checkpoint codeformer.pth --no-export crop.png …   # parity

LICENCE — read before running. CodeFormer's code and weights are under the NTU S-Lab License 1.0: NON-COMMERCIAL
use only (research, education, personal); redistribution must keep the licence. So this asset is never uploaded,
hosted or downloaded by any tool: this script fetches the authors' own checkpoint (github.com/sczhou/CodeFormer/
releases/download/v0.1.0/codeformer.pth, SHA-256 1009e537…5684b7) when no --checkpoint is given, builds the asset
here, and deletes the checkpoint it fetched (--keep keeps it). `img restore --face-model codeformer` runs it only after
a person at a terminal has accepted the licence with `img restore accept` — the script does not accept for you.

One entry point, `main`: `x` [1,3,512,512] RGB in 0…1 — a face aligned to the FFHQ five-point template — and `w`
[1] the fidelity weight (0 = the codebook's face, 1 = closest to the input; the authors suggest 0.5–0.7) →
`output` [1,3,512,512] in 0…1 (clamped). Changes for a fixed graph, same arithmetic: the code lookup is argmax +
one-hot matmul (the authors' softmax + top-1 picks the same index), and the fusion always runs, scaled by `w`.
--install copies the asset to ~/Library/Application Support/img/, where img looks for it."""
import argparse, asyncio, hashlib, os, shutil, tempfile, time, urllib.request
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import spandrel_extra_arches
from spandrel import ModelLoader

spandrel_extra_arches.install()
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", help="the authors' codeformer.pth (fetched from their release when omitted)")
ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "exports"))
ap.add_argument("--install", action="store_true", help="copy the asset into ~/Library/Application Support/img/")
ap.add_argument("--keep", action="store_true", help="keep a fetched checkpoint")
ap.add_argument("--no-export", action="store_true", help="skip the conversion; check the saved asset")
ap.add_argument("images", nargs="*", help="512x512 aligned face crops for the parity check")
args = ap.parse_args()
URL = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
SHA256 = "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
fetched = None
if not args.checkpoint:
    fetched = Path(tempfile.mkdtemp()) / "codeformer.pth"
    print(f"fetching the authors' checkpoint (377 MB) from {URL}", flush=True)
    urllib.request.urlretrieve(URL, fetched)
    args.checkpoint = str(fetched)
digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
assert digest == SHA256, f"{args.checkpoint}: SHA-256 {digest}, expected the authors' codeformer.pth ({SHA256})"
dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
torch.set_num_threads(4)
reference = ModelLoader().load_from_file(args.checkpoint).model.eval().float()
print(f"CodeFormer: {sum(p.numel() for p in reference.parameters())/1e6:.2f} M parameters", flush=True)


def adain(content, style, eps=1e-5):
    b, c = content.shape[:2]
    def stats(t):
        v = t.reshape(b, c, -1); mean = v.mean(2, keepdim=True)   # unbiased variance, written out (no aten.var lowering)
        var = ((v - mean) ** 2).sum(2) / (v.shape[2] - 1)
        return mean.view(b, c, 1, 1), (var + eps).sqrt().view(b, c, 1, 1)
    cm, cs = stats(content); sm, ss = stats(style)
    return (content - cm) / cs * ss + sm


class Wrapped(torch.nn.Module):
    """[0,1] RGB and a fidelity weight in, [0,1] RGB out — the authors' forward, written for a fixed graph."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x, w):
        m = self.m
        x = x * 2 - 1
        enc = {}
        out_list = [m.fuse_encoder_block[s] for s in m.connect_list]
        for i, block in enumerate(m.encoder.blocks):
            x = block(x)
            if i in out_list: enc[str(x.shape[-1])] = x
        lq = x
        pos = m.position_emb.unsqueeze(1)
        q = m.feat_emb(lq.flatten(2).permute(2, 0, 1))
        for layer in m.ft_layers: q = layer(q, query_pos=pos)
        logits = m.idx_pred_layer(q).permute(1, 0, 2)                        # [1, 256, 1024]
        idx = logits.argmax(dim=2, keepdim=True)                              # softmax + top-1 picks the same
        codes = torch.arange(logits.shape[2], device=logits.device).view(1, 1, -1)
        onehot = (idx == codes).to(logits.dtype)
        quant = (onehot @ m.quantize.embedding.weight).view(1, 16, 16, 256).permute(0, 3, 1, 2)
        x = adain(quant, lq)
        fuse_list = [m.fuse_generator_block[s] for s in m.connect_list]
        for i, block in enumerate(m.generator.blocks):
            x = block(x)
            if i in fuse_list:
                s = str(x.shape[-1]); fuse = m.fuse_convs_dict[s]
                e = fuse.encode_enc(torch.cat([enc[s], x], dim=1))
                x = x + w.view(1, 1, 1, 1) * (x * fuse.scale(e) + fuse.shift(e))
        return ((x + 1) / 2).clamp(0, 1)


import coreai.runtime as rt
out = Path(args.out)
path = out / f"restore-codeformer-512-{args.dtype}.aimodel"
if not args.no_export:
    from coreai.runtime import AIModelAssetMetadata
    from coreai_torch import TorchConverter, get_decomp_table
    model = Wrapped(ModelLoader().load_from_file(args.checkpoint).model.eval().float()).eval()
    with torch.no_grad():   # same arithmetic as the authors' forward: check before converting
        probe = torch.rand(1, 3, 512, 512)
        for wv in (0.5, 0.7):
            d = (model(probe, torch.tensor([wv])) - ((reference(probe * 2 - 1, weight=wv)[0] + 1) / 2).clamp(0, 1)).abs().max().item()
            print(f"rewrite vs authors' forward at w={wv}: max |diff| {d:.2e}", flush=True)
            assert d < 1e-3
    model = model.to(dtype)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        exported = torch.export.export(model, args=(), kwargs={"x": torch.rand(1, 3, 512, 512).to(dtype),
                                                               "w": torch.tensor([0.5]).to(dtype)})
    exported = exported.run_decompositions(get_decomp_table())
    program = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        exported_program=exported, input_names=["x", "w"], output_names=["output"]).to_coreai()
    md = AIModelAssetMetadata()
    md.author = "S. Zhou, K. C. K. Chan, C. Li, C. C. Loy (CodeFormer, S-Lab NTU); Core AI export by Upscale"
    md.license = "NTU S-Lab License 1.0 (non-commercial); built locally, never redistributed"
    md.model_description = (f"CodeFormer blind face restoration, 512x512, {args.dtype}. Entry 'main': x [1,3,512,512] RGB 0…1, "
                            "an FFHQ-aligned face, and w [1] fidelity -> output, clamped. Source: https://github.com/sczhou/CodeFormer")
    md.creation_date = int(time.time())
    out.mkdir(parents=True, exist_ok=True)
    if path.exists(): shutil.rmtree(path)
    program.save_asset(path, md)
    print(f"saved {path} ({sum(f.stat().st_size for f in path.rglob('*'))/1e6:.0f} MB) in {time.time()-t0:.0f} s", flush=True)
    if args.install:
        dest = Path.home() / "Library/Application Support/img" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists(): shutil.rmtree(dest)
        shutil.copytree(path, dest)
        print(f"installed {dest} — img runs it only after a person accepts the licence: `img restore accept`", flush=True)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


async def parity():
    options = None
    if rt.SpecializationOptions.is_supported():
        options = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu())
    fn = (await rt.AIModel.load(str(path), specialization_options=options)).load_function("main")
    scores, times, same = [], [], 0
    for p in args.images:
        crop = np.asarray(Image.open(p).convert("RGB").resize((512, 512))).astype(np.float32) / 255
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].contiguous()
        with torch.no_grad(): want = ((reference(x * 2 - 1, weight=0.7)[0] + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        t = time.time()
        got = (await fn({"x": rt.NDArray(data=x.to(dtype).contiguous()), "w": rt.NDArray(data=torch.tensor([0.7]).to(dtype))}))
        times.append(time.time() - t)
        scores.append(psnr(want, got["output"].numpy().astype(np.float32)[0].transpose(1, 2, 0)))
    print(f"parity vs PyTorch float32 (w 0.7) over {len(scores)} faces: PSNR min {min(scores):.1f} dB, mean {np.mean(scores):.1f} dB; "
          f"Python runtime {np.median(times)*1000:.0f} ms/face (median)", flush=True)

if args.images:
    asyncio.run(parity())
if fetched and not args.keep:
    shutil.rmtree(fetched.parent, ignore_errors=True)
