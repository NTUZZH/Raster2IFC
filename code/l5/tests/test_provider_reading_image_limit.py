"""The client-side image limit of the anthropic reading arm (cli.py run --image-limit; l5/model/image_limit.py): off by
default, so a stored run's command resolves to its stored image-size block; on, every detect, trace and refine image
fits the interface's limit, the prompt states the frame of the image actually sent, the detect labels are read back at
the same scale, and the adapter refuses an image above the limit before any request."""
import json
from types import SimpleNamespace as NS

import pytest
from PIL import Image

import cli
from l5.model import make_adapter
from l5.model.image_limit import ANTHROPIC_IMAGE_LIMIT as LIM, fit_long_side, fit_scale, image_fits
from l5.paths import PROJECT_ROOT
from l5.trace import load_params
from l5.trace.detect import PlanSeed, detect_image, detect_long_side
from l5.trace.frames import crop_from_box, crop_image
from l5.trace.tracing import trace_inputs

R3 = PROJECT_ROOT / "runs" / "r3_d2a100_anthropic" / "config.json"


def _args(*extra):
    return cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "anthropic", *extra])


def test_option_is_off_by_default_and_the_stored_block_resolves_unchanged():
    a = _args()
    assert cli._adapter_kw(a) == {"thinking": "adaptive"}
    ad = make_adapter("anthropic", **cli._adapter_kw(a))
    assert ad.image_limit is None
    block = cli._run_config(a, ad, load_params(arm="anthropic"))["image_sizes"]
    assert block == {"detect_long_side": 2048, "trace_max_edge": 3000, "api_max_long_side": 2576}
    if R3.exists():
        assert block == json.loads(R3.read_text())["image_sizes"]


def test_option_on_reaches_the_adapter_and_the_config():
    a = _args("--image-limit")
    ad = make_adapter("anthropic", **cli._adapter_kw(a))
    assert ad.image_limit == LIM == {"max_long_side": 2576, "max_image_tokens": 4784, "patch_px": 28}
    block = cli._run_config(a, ad, load_params(arm="anthropic"))["image_sizes"]
    assert block["api_image_limit"] == LIM and block["api_max_long_side"] == 2576
    with pytest.raises(SystemExit, match="anthropic arm"):
        cli._adapter_kw(cli.parser().parse_args(["run", "--manifest", "m.tsv", "--run", "r", "--arm", "openai",
                                                 "--image-limit"]))


def _sheet(w, h):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    return NS(image=lambda: im, size=(w, h))


def test_trace_and_refine_images_fit_and_the_prompt_states_the_sent_frame():
    P = load_params(arm="anthropic")["trace"]
    sh = _sheet(2700, 2430)                       # long side capped to 2576 -> 2576 x 2318, above 4784 patches
    seed = PlanSeed(plan_id="p0", box_sheet=[0.0, 0.0, 2700.0, 2430.0], px_per_m=50.0, scale_basis_raw="scalebar")
    off = make_adapter("anthropic")
    on = make_adapter("anthropic", image_limit=LIM)
    c0, f0, _ = trace_inputs(sh, seed, P, off)
    assert list(c0.size) == [2576, 2318] and not image_fits(c0.size, LIM)          # the stored behaviour
    c1, f1, prompt = trace_inputs(sh, seed, P, on)
    assert image_fits(c1.size, LIM) and f1.scale < f0.scale
    assert f"{c1.size[0]}" in prompt and f"{c1.size[1]}" in prompt and str(c0.size[0]) not in prompt
    assert list(c1.size) == f1.sent_size == [round((f1.x1 - f1.x0) * f1.scale), round((f1.y1 - f1.y0) * f1.scale)]
    assert crop_image(sh.image(), f1).size == c1.size                              # refine re-creates the same image
    assert f1.to_sheet(f1.to_sent([1000.0, 900.0])) == pytest.approx([1000.0, 900.0])
    small, fr = crop_from_box(sh.image(), [100.0, 100.0, 1100.0, 900.0], 2576, limit=LIM)
    assert fr.scale == 1.0 and small.size == crop_from_box(sh.image(), [100.0, 100.0, 1100.0, 900.0], 2576)[0].size


def test_detect_image_fits_and_the_labels_are_read_back_at_the_same_scale(tmp_path):
    from l5.pipeline import detect_labels, run_api_image_limit
    d = load_params(arm="anthropic")["detect"]
    sh = _sheet(2100, 1967)                       # a scan-like sheet: 2048 x 1918 has 5106 patches
    big, ds0 = detect_image(sh, d, 2576)
    assert list(big.size) == [2048, 1918] and not image_fits(big.size, LIM)
    img, ds = detect_image(sh, d, 2576, LIM)
    assert image_fits(img.size, LIM) and ds < ds0
    assert detect_long_side(d, 2576, sh.size, LIM) == fit_long_side(sh.size, 2048, LIM) == max(img.size)
    assert detect_long_side(d, 2576) == 2048 and detect_long_side(d, 2576, sh.size, None) == 2048
    run = tmp_path / "run"
    (run / "raw" / "k").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"image_sizes": {"api_max_long_side": 2576, "api_image_limit": LIM}}))
    ax = [round(500 * ds, 3), round(400 * ds, 3)]  # a label at sheet (500, 400), given in the sent detect frame
    (run / "raw" / "k" / "detect.json").write_text(json.dumps({"parsed": {
        "building_box": [0, 0, img.size[0], img.size[1]], "rooms": [{"name": "Hall", "anchor": ax}]}}))
    assert run_api_image_limit(run) == LIM
    lab = detect_labels(run, "k", sh, load_params(arm="anthropic"))["p0"]
    assert lab[0]["anchor"] == pytest.approx([500.0, 400.0], abs=1e-3)


def test_adapter_refuses_an_image_above_the_limit_before_any_request():
    ad = make_adapter("anthropic", image_limit=LIM)
    ad._new_client = lambda: (_ for _ in ()).throw(AssertionError("a client was created"))
    with pytest.raises(ValueError, match="above the interface's image limit"):
        ad.call("p", [Image.new("RGB", (2000, 2000))], "high", 1000, {"stage": "trace", "plan": "k"})
    assert fit_scale(2576, 2318, 1.0, LIM) < 1.0 and image_fits((2576, 1456), LIM)
