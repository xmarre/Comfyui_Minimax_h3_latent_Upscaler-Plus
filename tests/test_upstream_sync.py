from __future__ import annotations

import importlib
import sys
import types
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

NODES = Path(__file__).resolve().parents[1] / "nodes"
PACKAGE = "h3_upstream_sync_tests"
LAYOUT_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]

try:
    import folder_paths
except ImportError:
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.folder_names_and_paths = {}
    folder_paths.models_dir = "/tmp"

    def add_model_folder_path(name, path):
        folder_paths.folder_names_and_paths[name] = ([path], set())

    folder_paths.add_model_folder_path = add_model_folder_path
    folder_paths.get_folder_paths = lambda name: folder_paths.folder_names_and_paths[
        name
    ][0]
    sys.modules["folder_paths"] = folder_paths

if PACKAGE not in sys.modules:
    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = [str(NODES)]
    sys.modules[PACKAGE] = pkg

lbh = importlib.import_module(f"{PACKAGE}.minimax_h3_latent_upscaler_3d")
refine = importlib.import_module(f"{PACKAGE}.minimax_h3_refine")


def test_alignment_grid_satisfies_requested_and_vae_grids():
    assert lbh._alignment_grid(32) == 32
    assert lbh._alignment_grid(24) == 48
    for align in (1, 16, 24, 32, 48, 64):
        grid = lbh._alignment_grid(align)
        assert grid % align == 0
        assert grid % lbh.VAE_DOWNSAMPLE == 0


def test_locked_aspect_ratio_aligns_both_axes_without_large_distortion():
    source_w, source_h = 77, 43
    width, height = lbh._aligned_pixel_size(
        1232,
        704,
        source_w,
        source_h,
        32,
        True,
    )
    assert width % 32 == 0
    assert height % 32 == 0
    assert width % lbh.VAE_DOWNSAMPLE == 0
    assert height % lbh.VAE_DOWNSAMPLE == 0
    source_ratio = source_w / source_h
    output_ratio = width / height
    assert abs(output_ratio / source_ratio - 1.0) < 0.02


def test_unlocked_alignment_rounds_axes_independently_on_common_grid():
    width, height = lbh._aligned_pixel_size(1271, 703, 80, 44, 32, False)
    assert (width, height) == (1280, 704)
    assert width % 32 == 0
    assert height % 32 == 0


def test_long_video_forward_is_not_silently_temporally_chunked():
    model = lbh.LatentResizer3D(
        in_channels=24,
        in_blocks=1,
        out_blocks=1,
        channels=32,
        dropout=0.0,
        attn=False,
        temporal_every=1,
        temporal_kernel=5,
    ).eval()
    calls = []
    hook = model.conv_in.register_forward_hook(lambda *_args: calls.append(1))
    try:
        with torch.inference_mode():
            output = model(
                torch.randn(1, 24, 20, 2, 2),
                scale=1.0,
                target_size=(20, 3, 3),
            )
    finally:
        hook.remove()

    assert output.shape == (1, 24, 20, 3, 3)
    assert len(calls) == 1
    assert not hasattr(model, "_forward_seg")


def test_cached_model_is_rehomed_after_optional_offload():
    calls = []

    class FakeModel:
        def to(self, device):
            calls.append(str(device))
            return self

    key = "cached.safetensors::cpu::fp16"
    fake = FakeModel()
    previous = lbh.MODEL_CACHE.get(key)
    lbh.MODEL_CACHE[key] = fake
    try:
        assert lbh.load_model("cached.safetensors", torch.device("cpu"), "fp16") is fake
    finally:
        if previous is None:
            lbh.MODEL_CACHE.pop(key, None)
        else:
            lbh.MODEL_CACHE[key] = previous

    assert calls == ["cpu"]


def test_exact_clean_video_api_targets_requested_latent_grid_and_normalizes_once(
    monkeypatch,
):
    calls = []

    class FakeModel:
        def __call__(self, value, *, scale, target_size):
            calls.append((value.clone(), scale, target_size))
            return F.interpolate(
                value, size=target_size, mode="trilinear", align_corners=False
            )

    monkeypatch.setattr(lbh, "load_model", lambda *_args, **_kwargs: FakeModel())
    source = torch.randn(2, 24, 3, 4, 6)
    source_before = source.clone()

    output = lbh.upscale_clean_video_exact(
        source,
        model_name="m.safetensors",
        target_h=7,
        target_w=10,
        device="cpu",
        precision="fp32",
    )

    mean, std = lbh._make_norm_tensors(torch.device("cpu"), torch.float32)
    expected_normalized = (source - mean) / std
    expected = (
        F.interpolate(
            expected_normalized,
            size=(3, 7, 10),
            mode="trilinear",
            align_corners=False,
        )
        * std
        + mean
    )
    assert len(calls) == 1
    assert torch.allclose(calls[0][0], expected_normalized)
    assert calls[0][1] == (7 / 4 + 10 / 6) / 2
    assert calls[0][2] == (3, 7, 10)
    assert output.shape == (2, 24, 3, 7, 10)
    assert output.dtype == source.dtype
    assert output.device == source.device
    assert torch.allclose(output, expected)
    assert torch.equal(source, source_before)


def test_exact_clean_video_api_rejects_bad_model_output(monkeypatch):
    class BadModel:
        def __call__(self, value, *, scale, target_size):
            del scale, target_size
            return value[:, :, :-1]

    monkeypatch.setattr(lbh, "load_model", lambda *_args, **_kwargs: BadModel())
    with pytest.raises(RuntimeError, match="returned shape"):
        lbh.upscale_clean_video_exact(
            torch.randn(1, 24, 3, 4, 4),
            model_name="m.safetensors",
            target_h=8,
            target_w=8,
            device="cpu",
            precision="fp32",
        )


@pytest.mark.parametrize(
    ("video", "target_h", "target_w", "error"),
    [
        ("not-a-tensor", 8, 8, TypeError),
        (torch.randn(1, 24, 4, 4), 8, 8, ValueError),
        (torch.randn(1, 23, 2, 4, 4), 8, 8, ValueError),
        (torch.ones(1, 24, 2, 4, 4, dtype=torch.int32), 8, 8, TypeError),
        (torch.randn(1, 24, 2, 4, 4), 8.5, 8, TypeError),
        (torch.randn(1, 24, 2, 4, 4), 3, 8, ValueError),
    ],
)
def test_exact_clean_video_api_validates_input_before_model_load(
    monkeypatch, video, target_h, target_w, error
):
    monkeypatch.setattr(
        lbh,
        "load_model",
        lambda *_args, **_kwargs: pytest.fail("invalid input reached model loading"),
    )
    with pytest.raises(error):
        lbh.upscale_clean_video_exact(
            video,
            model_name="m.safetensors",
            target_h=target_h,
            target_w=target_w,
            device="cpu",
            precision="fp32",
        )


def test_integrated_refiner_offloads_only_selected_cached_model(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, label):
            self.label = label

        def to(self, device):
            calls.append((self.label, str(device)))
            return self

    selected = FakeModel("selected")
    untouched = FakeModel("other")
    fake_lbh = types.SimpleNamespace(
        MODEL_CACHE={
            "selected.safetensors::cuda::bf16": selected,
            "other.safetensors::cuda::bf16": untouched,
        }
    )
    monkeypatch.setattr(refine, "_lbh_module", lambda: fake_lbh)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: calls.append(("cuda", "empty"))
    )

    assert refine._offload_cached_lbh_model("selected.safetensors", "cuda", "bf16")
    assert calls == [("selected", "cpu"), ("cuda", "empty")]


def test_integrated_refiner_does_not_offload_cpu_execution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not refine._offload_cached_lbh_model("selected.safetensors", "cpu", "bf16")


def _nonzero_eval(module, dtype):
    module.eval().to(dtype=dtype)
    rng = torch.Generator().manual_seed(813)
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, (torch.nn.Conv3d, torch.nn.Linear)):
                # In particular, neither residual branch may be the default zero map.
                bound = layer.weight[0].numel() ** -0.5
                layer.weight.uniform_(-bound, bound, generator=rng)
                layer.bias.uniform_(-bound, bound, generator=rng)
    return module


def _video(batch=1, channels=32, t=7, dtype=torch.float32):
    x = torch.randn(
        batch,
        channels,
        t,
        2,
        4,
        dtype=dtype,
        generator=torch.Generator().manual_seed(43),
    )
    x[:, :, 1:4] += 5  # Strong signal on both sides of the first two-frame seam.
    return x


def _block_case(kind, dtype=torch.float32, batch=1, emb_batch=1):
    x = _video(batch=batch, dtype=dtype)
    if kind == "temporal":
        block = _nonzero_eval(lbh.TemporalConv(32), dtype)
        return block, (x,), block.dwconv
    channels = 64 if kind == "projection" else 32
    block = _nonzero_eval(
        lbh.ResBlockEmb3D(32, 8, dropout=0.4, out_channels=channels), dtype
    )
    emb = torch.linspace(-1, 1, emb_batch * 8, dtype=dtype).reshape(emb_batch, 8)
    return block, (x, emb), block.in_layers[2]


def _small_model(dtype=torch.float32, blocks=1):
    return _nonzero_eval(
        lbh.LatentResizer3D(
            in_blocks=blocks,
            out_blocks=blocks,
            channels=32,
            temporal_every=1,
        ),
        dtype,
    )


def _conv_frames(monkeypatch, conv):
    frames = []
    original = F.conv3d

    def observe(window, weight, *args, **kwargs):
        output = original(window, weight, *args, **kwargs)
        if weight is conv.weight:
            frames.append(output.shape[2])
        return output

    monkeypatch.setattr(F, "conv3d", observe)
    return frames


def _assert_parity(actual, expected):
    tol = 1e-12 if expected.dtype == torch.float64 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "channels,t,height,width,kernel,pad_t,dtype,expected",
    [
        (32, 226, 64, 64, (5, 1, 1), 2, torch.float32, 226),  # Still fits.
        (32, 227, 64, 64, (5, 1, 1), 2, torch.float32, 32),
        (32, 30, 96, 96, (3, 3, 3), 1, torch.float32, 10),
        (32, 29, 96, 96, (3, 3, 3), 2, torch.float32, 10),  # 31 output frames.
        (512, 107, 78, 104, (3, 3, 3), 1, torch.bfloat16, 4),
    ],
)
def test_default_budget_temporal_chunk(
    channels, t, height, width, kernel, pad_t, dtype, expected
):
    x = torch.empty(1, channels, t, height, width, dtype=dtype, device="meta")
    conv = torch.nn.Conv3d(
        channels, channels, kernel, padding=(pad_t, kernel[1] // 2, kernel[2] // 2),
        groups=channels if kernel[1:] == (1, 1) else 1, dtype=dtype, device="meta",
    )
    out_t = t + 2 * pad_t - kernel[0] + 1
    assert lbh._choose_temporal_chunk(x, conv, channels, out_t, height, width) == expected


@pytest.mark.parametrize(
    "kind,layout",
    [
        ("temporal", "contiguous"),
        ("conv3d", "contiguous"),
        ("temporal", "transposed"),
        ("conv3d", "channels_last"),
    ],
)
@torch.inference_mode()
def test_rtx5090_peak_allocation_just_over_budget(monkeypatch, kind, layout):
    # Native convolution workspace sizes depend on the CUDA backend and device.
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090"
    ):
        pytest.skip("peak-memory comparison uses the RTX 5090 reference device")
    if kind == "temporal":
        x = torch.randn(1, 32, 227, 64, 64, device="cuda")
        module = lbh.TemporalConv(32).eval().cuda()
        module.pwconv.weight.normal_(std=0.05)
        tiled_forward = module
    else:
        x = torch.randn(1, 32, 30, 96, 96, device="cuda")
        module = torch.nn.Conv3d(32, 32, 3, padding=1).eval().cuda()

        def tiled_forward(value):
            return lbh._chunked_conv3d(value, module)

    if layout == "transposed":
        x = x.transpose(-2, -1)
    elif layout == "channels_last":
        x = x.to(memory_format=torch.channels_last_3d)
        module.to(memory_format=torch.channels_last_3d)

    def peak(run, budget):
        monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", budget)
        run(x)  # Warm up this path before measuring allocations above input and weights.
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run(x)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline

    eager = peak(module, 0)
    tiled = peak(tiled_forward, 1 << 30)
    print(f"{kind} ({layout}): eager {eager / 2**20:.1f} MiB, tiling enabled {tiled / 2**20:.1f} MiB")
    if layout == "contiguous":
        assert tiled < eager
    else:
        assert tiled <= eager


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "kind,batch,emb_batch",
    [("identity", 2, 1), ("projection", 1, 2), ("temporal", 2, 1)],
)
def test_block_tiles_2_2_2_1_with_full_sequence_residuals(
    monkeypatch, dtype, kind, batch, emb_batch
):
    block, args, conv = _block_case(kind, dtype, batch, emb_batch)
    x = args[0]
    before = x.clone()
    # Budget exactly two output frames including the kernel halo and tile buffers.
    in_frame = x[:, :, 0].numel() * x.element_size()
    out_frame = in_frame * conv.out_channels // conv.in_channels
    columns = 2 * conv.weight[0, 0].numel() * in_frame
    buffers = (2 + conv.kernel_size[0] - 1) * in_frame + 2 * out_frame
    budget = columns + 2 * buffers
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", budget)
    with torch.enable_grad():
        expected = block(*(arg.detach().clone() for arg in args)).detach()
    frames = _conv_frames(monkeypatch, conv)
    observed = []
    with block.register_forward_hook(
        lambda _, inputs, out: observed.append((inputs[0].shape[2], out.shape[2]))
    ):
        with torch.inference_mode():
            actual = block(*args)
    assert frames == [2, 2, 2, 1]
    assert observed == [(7, 7)]
    assert torch.equal(x, before)
    _assert_parity(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "lattice,t,out_t",
    [
        (lbh.HALF_PIXEL_LATTICE, 7, 5),
        (lbh.H3_PATCH_LATTICE, 7, 7),
        (lbh.HALF_PIXEL_LATTICE, 1, 1),
        (lbh.H3_PATCH_LATTICE, 1, 1),
    ],
)
def test_tiled_resizer_matches_eager(monkeypatch, dtype, lattice, t, out_t):
    model = _small_model(dtype)
    x = _video(channels=24, t=t, dtype=dtype)
    before = x.clone()
    kwargs = dict(scale=1.5, target_size=(out_t, 4, 6), spatial_lattice=lattice)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    with torch.enable_grad():
        expected = model(x.clone(), **kwargs).detach()
    encoder_frames = _conv_frames(monkeypatch, model.in_blocks[0].in_layers[2])
    decoder_frames = _conv_frames(monkeypatch, model.out_blocks[0].in_layers[2])
    temporal_frames = _conv_frames(monkeypatch, model.out_blocks[1].dwconv)
    output_frames = _conv_frames(monkeypatch, model.conv_out)
    with torch.inference_mode():
        actual = model(x, **kwargs)
    assert encoder_frames == [1] * t
    assert decoder_frames == [1] * out_t
    assert temporal_frames == [1] * out_t
    assert output_frames == [1] * out_t
    assert torch.equal(x, before)
    assert actual.stride() == expected.stride()
    _assert_parity(actual, expected)


@pytest.fixture
def patch_resize_views(monkeypatch):
    resized = []
    resize = lbh.resize_h3_patch_lattice

    def record_resize(*args):
        view = resize(*args)
        resized.append(view)
        return view

    monkeypatch.setattr(lbh, "resize_h3_patch_lattice", record_resize)
    return resized


def test_patch_lattice_decoder_pre_hook_receives_resize_view(monkeypatch, patch_resize_views):
    model = _small_model()
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    inputs = []
    with model.out_blocks[0].register_forward_pre_hook(
        lambda _, args: inputs.append(args[0])
    ), torch.inference_mode():
        model(_video(channels=24), target_size=(7, 4, 6), spatial_lattice=lbh.H3_PATCH_LATTICE)
    assert len(inputs) == len(patch_resize_views) == 1
    assert inputs[0] is patch_resize_views[0]
    assert not inputs[0].is_contiguous()


@torch.inference_mode()
def test_patch_lattice_decoder_call_override_receives_resize_view(monkeypatch, patch_resize_views):
    model = _small_model()
    block = model.out_blocks[0]
    call = block._call_impl
    inputs = []

    def observe(x, emb):
        inputs.append(x)
        return call(x, emb)

    monkeypatch.setattr(block, "_call_impl", observe)
    x = _video(channels=24)
    kwargs = dict(target_size=(7, 4, 6), spatial_lattice=lbh.H3_PATCH_LATTICE)
    actual = model(x, **kwargs)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 0)
    expected = model(x, **kwargs)
    assert len(inputs) == len(patch_resize_views) == 2
    for seen, resized in zip(inputs, patch_resize_views):
        assert seen is resized and not seen.is_contiguous()
    _assert_parity(actual, expected)


@torch.inference_mode()
def test_vmap_patch_lattice_resizer_matches_eager(monkeypatch):
    model = _small_model()
    videos = _video(batch=2, channels=24).unsqueeze(1)

    @torch.vmap
    def resize(x):
        return model(x, target_size=(7, 4, 6), spatial_lattice=lbh.H3_PATCH_LATTICE)

    with monkeypatch.context() as eager:
        eager.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 0)
        expected = resize(videos)
    for budget in (lbh._CONV_SCRATCH_BUDGET_BYTES, 1):
        monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", budget)
        actual = resize(videos)
        assert actual.shape == (2, 1, 24, 7, 4, 6)
        _assert_parity(actual, expected)


def test_conv_in_hook_replaces_full_sequence_before_tiling(monkeypatch):
    model = _small_model(blocks=0)
    x = _video(channels=24)
    target = (7, 4, 6)
    # A center-only readout keeps this hook check bit-exact across convolution backends.
    with torch.no_grad():
        model.conv_out.weight.zero_()
        model.conv_out.weight[:, 0, 1, 1, 1] = 1
        original = model(x, target_size=target)
    inputs = []

    def center(_module, args, output):
        inputs.append(args[0].shape[2])
        return output - output.mean(dim=2, keepdim=True)

    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    with model.conv_in.register_forward_hook(center):
        with torch.enable_grad():
            expected = model(x, target_size=target)
        with torch.inference_mode():
            actual = model(x, target_size=target)
    assert inputs == [7, 7]
    assert not torch.allclose(expected, original)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind,name",
    [
        ("identity", "out_norm"),
        ("identity", "in_layers"),
        ("identity", "in_layers.2"),
        ("temporal", "norm"),
        ("temporal", "dwconv"),
        ("model", "norm_out"),
        ("model", "conv_out"),
    ],
)
def test_hook_sees_unmodified_full_sequence(monkeypatch, kind, name):
    if kind == "model":
        module, args = _small_model(blocks=0), (_video(channels=24), 1.5, (7, 4, 6))
    else:
        module, args, _ = _block_case(kind)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    retained = []
    with module.get_submodule(name).register_forward_hook(
        lambda _, __, out: retained.append(out)
    ):
        with torch.enable_grad():
            expected = module(*args)
        with torch.inference_mode():
            actual = module(*args)
    assert [value.shape[2] for value in retained] == [7, 7]
    torch.testing.assert_close(retained[1], retained[0], atol=0, rtol=0)
    _assert_parity(actual, expected)


@pytest.mark.parametrize("change", ["retain_norm", "train_dropout"])
def test_emb_hook_can_change_output_half_mid_forward(monkeypatch, change):
    block, args, conv = _block_case("identity")
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    frames = _conv_frames(monkeypatch, conv)
    retained = []

    def retain(_module, _args, out):
        retained.append((out, out.clone()))

    def forward(grad):
        block.eval()
        with ExitStack() as hooks:
            def change_output_half(_module, _args, _out):
                if change == "retain_norm":
                    hooks.enter_context(block.out_norm.register_forward_hook(retain))
                else:
                    block.out_layers[1].train()

            hooks.enter_context(block.emb_layers.register_forward_hook(change_output_half))
            with torch.set_grad_enabled(grad):
                torch.random.default_generator.manual_seed(135)
                return block(*args)

    with torch.random.fork_rng(devices=[]):
        expected = forward(grad=True)
        actual = forward(grad=False)
    assert frames == [7] + [1] * 7
    if change == "retain_norm":
        assert len(retained) == 2
        for value, snapshot in retained:
            torch.testing.assert_close(value, snapshot, atol=0, rtol=0)
    _assert_parity(actual, expected)


@pytest.mark.parametrize("kind", ["temporal", "identity"])
def test_conv_forward_override_observes_full_sequence(monkeypatch, kind):
    block, args, conv = _block_case(kind)
    original = conv._conv_forward
    calls = []

    def negate(x, weight, bias):
        calls.append(x.shape[2])
        return -original(x, weight, bias)

    monkeypatch.setattr(conv, "_conv_forward", negate)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    with torch.enable_grad():
        expected = block(*args)
    with torch.inference_mode():
        actual = block(*args)
    assert calls == [7, 7]
    _assert_parity(actual, expected)


@pytest.mark.parametrize("name", ["dwconv", "norm"])
@torch.inference_mode()
def test_temporal_conv_respects_compiled_dispatch(monkeypatch, name):
    block, (x,), _ = _block_case("temporal")
    layer = getattr(block, name)
    retained = []

    def compiled(value):
        out = layer.forward(value)
        retained.append((out, out.clone()))
        return out

    with monkeypatch.context() as eager:
        eager.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 0)
        expected = block(x)
    monkeypatch.setattr(layer, "_compiled_call_impl", compiled)
    if name == "dwconv":
        monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    actual = block(x)
    assert len(retained) == 1
    out, snapshot = retained[0]
    assert out.shape == x.shape
    torch.testing.assert_close(out, snapshot, rtol=0, atol=0)
    _assert_parity(actual, expected)


@pytest.mark.parametrize("method", ["_call_impl", "_wrapped_call_impl"])
@torch.inference_mode()
def test_norm_call_override_leaves_input_untouched(monkeypatch, method):
    block, (x,), conv = _block_case("temporal")
    before = x.clone()
    monkeypatch.setattr(block.norm, method, lambda value: value)
    expected = x + block.pwconv(block.dwconv(F.silu(block.norm(x))))
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    frames = _conv_frames(monkeypatch, conv)
    actual = block(x)
    assert frames == [7]
    assert torch.equal(x, before)
    assert actual.data_ptr() != x.data_ptr()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@pytest.mark.parametrize("replacement", ["instance", "subclass", "longer_sequential"])
def test_replaced_layers_still_run_on_full_sequence(monkeypatch, replacement):
    block, args, conv = _block_case("identity")
    if replacement == "instance":
        original = conv.forward
        monkeypatch.setattr(conv, "forward", lambda x: original(x) * 0.5)
    elif replacement == "subclass":

        class NegSiLU(torch.nn.SiLU):
            def forward(self, x):
                return -super().forward(x)

        block.in_layers[1] = NegSiLU().eval()
    else:
        block.in_layers.append(torch.nn.Tanh().eval())
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    with torch.enable_grad():
        expected = block(*args)
    frames = _conv_frames(monkeypatch, conv)
    with torch.inference_mode():
        actual = block(*args)
    assert frames == [7]
    _assert_parity(actual, expected)


@pytest.mark.parametrize("hook", ["global_pre", "global_post", "local_pre"])
def test_pre_and_global_hooks_prevent_tiling(monkeypatch, hook):
    block, args, conv = _block_case("temporal")
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    calls = []

    def observe(m, inputs, *_):
        if m is conv:
            calls.append(inputs[0].shape[2])

    register = {
        "global_pre": torch.nn.modules.module.register_module_forward_pre_hook,
        "global_post": torch.nn.modules.module.register_module_forward_hook,
        "local_pre": conv.register_forward_pre_hook,
    }[hook]
    with register(observe), torch.inference_mode():
        block(*args)
    assert calls == [7]


@pytest.mark.parametrize(
    "layout",
    ["cl_input", "cl_weight", "cl_single_in", "cl_single_out", "strided", "expanded", "singleton_stride"],
)
def test_noncanonical_conv_calls_native_with_full_volume(monkeypatch, layout):
    cl = torch.channels_last_3d
    cin, cout = (
        (1 if layout == "cl_single_in" else 4),
        (1 if layout == "cl_single_out" else 5),
    )
    x = _video(batch=2, channels=cin)
    conv = _nonzero_eval(
        torch.nn.Conv3d(cin, cout, (3, 1, 3), padding=(2, 0, 1)), x.dtype
    )
    if layout == "cl_weight":
        conv.to(memory_format=cl)
    elif layout.startswith("cl_"):
        x = x.to(memory_format=cl)
    elif layout == "strided":
        x = x.transpose(-2, -1)[..., ::2]
    elif layout == "singleton_stride":
        x = x[..., :1, :].contiguous().transpose(-2, -1)
        assert x.is_contiguous()  # The trailing singleton still has a noncanonical stride.
    else:
        x = x[:1].expand_as(x)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    with torch.inference_mode():
        expected = conv(x)
        frames = _conv_frames(monkeypatch, conv)
        actual = lbh._chunked_conv3d(x, conv)
    assert frames == [expected.shape[2]]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@pytest.mark.parametrize(
    "view,dtype",
    [
        ("transposed", torch.float32),
        ("expanded_batch", torch.float32),
        ("singleton", torch.float32),
        ("expanded_time", torch.float32),
        ("expanded_time", torch.float16),
        ("expanded_time", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("device", LAYOUT_DEVICES)
@torch.inference_mode()
def test_temporal_views_use_native_residual(monkeypatch, view, dtype, device):
    block, (x,), conv = _block_case("temporal", dtype, batch=2 if view == "expanded_time" else 1)
    block.to(device)
    x = x.to(device)
    if view == "expanded_time":
        x = x[:, :, :1].to(memory_format=torch.channels_last_3d).expand_as(x)
    elif view == "expanded_batch":
        x = x.expand(2, -1, -1, -1, -1)
    elif view == "singleton":
        x = torch.randn(2, 32, 7, 1, 3, device=device).to(memory_format=torch.channels_last_3d)
        x = x.transpose(-2, -1)
    else:
        x = x.transpose(3, 4)
    before = x.clone()
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    expected = x + block.pwconv(block.dwconv(F.silu(block.norm(x))))
    frames = _conv_frames(monkeypatch, conv)
    actual = block(x)
    assert frames == [7]
    assert torch.equal(x, before)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@pytest.mark.parametrize("device", LAYOUT_DEVICES)
@torch.inference_mode()
def test_resblock_channels_last_singleton_transpose_keeps_native_strides(monkeypatch, device):
    block, (_, emb), _ = _block_case("identity")
    block.to(device=device, memory_format=torch.channels_last_3d)
    emb = emb.to(device)
    x = torch.randn(2, 32, 7, 1, 3, device=device).to(memory_format=torch.channels_last_3d).transpose(-2, -1)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 0)
    expected = block(x, emb)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    frames = _conv_frames(monkeypatch, block.out_layers[2])
    actual = block(x, emb)
    assert frames == [7]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@pytest.mark.parametrize("autocast", [False, True])
def test_legacy_autocast_query_on_cpu(monkeypatch, autocast):
    block, args, conv = _block_case("temporal")
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    # Enter autocast before simulating the 2.2–2.3 Python binding.
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        with torch.enable_grad():
            expected = block(*args)
        frames = _conv_frames(monkeypatch, conv)
        with monkeypatch.context() as legacy, torch.inference_mode():
            legacy.setattr(torch, "is_autocast_enabled", lambda: False)
            actual = block(*args)
    assert frames == ([7] if autocast else [1] * 7)
    _assert_parity(actual, expected)


def test_unverified_device_skips_fast_inference():
    with torch.inference_mode():
        x = torch.empty(1, device="meta")
        assert not lbh._can_use_fast_inference(torch.nn.Identity().eval(), x)


@pytest.mark.parametrize("mode", ["grad", "dropout", "autocast", "disabled"])
def test_eager_contexts_do_not_tile(monkeypatch, mode):
    block, args, conv = _block_case("identity")
    if mode == "dropout":
        block.out_layers[1].train()
    if mode == "disabled":
        monkeypatch.setattr(
            lbh, "_is_autocast_enabled", lambda _: pytest.fail("disabled path queried autocast")
        )
    monkeypatch.setattr(
        lbh, "_CONV_SCRATCH_BUDGET_BYTES", 0 if mode == "disabled" else 1
    )
    with (
        torch.random.fork_rng(devices=[]),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=mode == "autocast"),
    ):
        torch.random.default_generator.manual_seed(135)
        with torch.enable_grad():
            expected = block(*args)
        frames = _conv_frames(monkeypatch, conv)
        torch.random.default_generator.manual_seed(135)
        with torch.set_grad_enabled(mode == "grad"):
            actual = block(*args)
    assert frames == [7]
    assert actual.requires_grad == (mode == "grad")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "options",
    [{"stride": (2, 1, 1)}, {"dilation": (2, 1, 1)}, {"padding_mode": "reflect"}],
)
def test_unsupported_conv_uses_native_call(monkeypatch, options):
    conv = torch.nn.Conv3d(4, 5, 3, padding=1, **options).eval()
    x = _video(channels=4)
    monkeypatch.setattr(lbh, "_CONV_SCRATCH_BUDGET_BYTES", 1)
    inputs = []
    with torch.inference_mode():
        expected = conv(x)
        with conv.register_forward_pre_hook(lambda _, args: inputs.append(args[0])):
            actual = lbh._chunked_conv3d(x, conv)
    assert len(inputs) == 1 and inputs[0] is x
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_noop_ownership_and_empty_temporal_axis(monkeypatch):
    monkeypatch.setattr(
        lbh, "load_model", lambda *args: pytest.fail("unexpected model load")
    )
    x = _video(channels=24)
    before = x.clone()
    model = _small_model(blocks=0)
    assert model(x) is x
    assert model(x, target_size=x.shape[2:]) is x
    kwargs = dict(
        model_name="m", target_h=2, target_w=4, device="cpu", precision="fp32"
    )
    clone = lbh.upscale_clean_video_exact(x, **kwargs)
    assert torch.equal(clone, x) and clone.data_ptr() != x.data_ptr()
    with pytest.raises(ValueError, match="non-empty"):
        lbh.upscale_clean_video_exact(x[:, :, :0], **kwargs)
    assert torch.equal(x, before)
