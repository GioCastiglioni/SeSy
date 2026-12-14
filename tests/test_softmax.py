"""sesy.utils.softmax: parity with torch where torch is accurate (float64), and the failure cases of
arXiv 2610.31642 (collapse, cancellation) and 2610.36427 (NaN backward on masked / overflowing rows)."""

import warnings

import pytest
import torch
import torch.nn.functional as F

from sesy.utils import softmax as S


def _grad(fn, x, *args, **kw):
    x = x.detach().clone().requires_grad_(True)
    out = fn(x, *args, **kw)
    w = torch.linspace(0.3, 1.7, out.numel(), dtype=out.dtype).view_as(out) if out.ndim else torch.tensor(1.0)
    (out * w.to(out.dtype)).sum().backward()
    return out.detach(), x.grad


@pytest.mark.parametrize("shape,dim", [((5, 7), 1), ((2, 4, 3, 3), 1), ((6,), 0), ((3, 5), 0)])
def test_log_softmax_and_softmax_match_torch_f64(shape, dim):
    x = torch.randn(*shape, dtype=torch.float64) * 4
    for ours, ref in ((S.log_softmax, F.log_softmax), (S.softmax, F.softmax)):
        o, g = _grad(ours, x, dim=dim)
        r, gr = _grad(ref, x, dim=dim)
        assert torch.allclose(o, r, atol=1e-12) and torch.allclose(g, gr, atol=1e-12)


def test_implicit_dim_follows_torch():
    x = torch.randn(3, 4, 5, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert torch.allclose(S.softmax(x), F.softmax(x, dim=0))
        assert torch.allclose(S.log_softmax(x[0]), F.log_softmax(x[0], dim=1))


def test_softmax_collapse_is_fixed_fp32():
    z = torch.tensor([[30.0, 0.0, 0.0]])
    t = torch.tensor([0])
    _, g_ref = _grad(lambda x: F.cross_entropy(x, t, reduction="sum"), z)
    _, g = _grad(lambda x: S.cross_entropy(x, t, reduction="sum"), z)
    assert g_ref[0, 0] == 0 and (g_ref[0, 1:] > 0).all()          # torch: target gradient collapsed
    assert g[0, 0] < 0 and torch.allclose(g[0, 0], -g[0, 1:].sum(), rtol=1e-6, atol=0)
    _, g_ls = _grad(lambda x: S.log_softmax(x, dim=1)[:, 0].sum(), z)
    assert g_ls[0, 0] > 0 and g_ls[0, 0] == -g_ls[0, 1:].sum()     # d log q_max / dz_max = 1 - q_max
    _, g_ls_ref = _grad(lambda x: F.log_softmax(x, dim=1)[:, 0].sum(), z)
    assert g_ls_ref[0, 0] == 0                                     # torch: collapsed


def test_softmax_cancellation_is_fixed_fp32():
    torch.manual_seed(0)
    z = torch.randn(64, 10) * 5
    _, g = _grad(lambda x: S.cross_entropy(x, z.clone(), target_is_logits=True, reduction="sum"), z)
    assert g.abs().max() == 0                                     # identical logits -> zero gradient
    _, g_ref = _grad(lambda x: F.cross_entropy(x, F.softmax(z, 1), reduction="sum"), z)
    assert g_ref.abs().max() > 0                                  # torch: residual from rounding


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_and_single_class_rows_have_finite_gradients(dtype):
    inf = float("inf")
    x = torch.tensor([[2.0, -inf, -inf], [1.0, 0.5, -inf]], dtype=dtype)
    for fn in (lambda v: S.log_softmax(v, 1)[:, 0], lambda v: S.softmax(v, 1)[:, 0],
               lambda v: S.cross_entropy(v, torch.tensor([0, 0]), reduction="none")):
        o, g = _grad(fn, x)
        assert torch.isfinite(g).all() and torch.isfinite(o).all()
    o, g = _grad(lambda v: S.cross_entropy(v, torch.tensor([0, 0])), torch.randn(2, 1, dtype=dtype))
    assert o == 0 and (g == 0).all()


def test_overflowing_shift_has_finite_gradient_f64():
    x = torch.tensor([1.7976931348623157e308, -9.9792015476736e291], dtype=torch.float64)
    o, g = _grad(lambda v: S.softmax(v, 0), x)
    assert o.tolist() == [1.0, 0.0] and torch.isfinite(g).all()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("shape", [(6, 5), (2, 5, 3, 3), (5,)])
def test_hard_targets_match_torch_f64(weighted, smoothing, reduction, shape):
    torch.manual_seed(1)
    x = torch.randn(*shape, dtype=torch.float64) * 3
    K = 5
    tshape = shape[:1] + shape[2:] if len(shape) > 1 else ()
    t = torch.randint(0, K, tshape)
    if len(shape) > 1:
        t.view(-1)[::3] = -1  # ignored
    w = torch.rand(K, dtype=torch.float64) + 0.2 if weighted else None
    kw = dict(weight=w, ignore_index=-1, reduction=reduction, label_smoothing=smoothing)
    o, g = _grad(lambda v: S.cross_entropy(v, t, **kw), x)
    r, gr = _grad(lambda v: F.cross_entropy(v, t, **kw), x)
    assert torch.allclose(o, r, atol=1e-12) and torch.allclose(g, gr, atol=1e-12)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("smoothing", [0.0, 0.2])
@pytest.mark.parametrize("scale", [1.0, 0.3])
@pytest.mark.parametrize("zeros", [False, True])
def test_soft_targets_match_torch_f64(weighted, smoothing, scale, zeros):
    torch.manual_seed(2)
    x = torch.randn(4, 6, 2, 2, dtype=torch.float64) * 2
    p = torch.rand(4, 6, 2, 2, dtype=torch.float64)
    if zeros:
        p[:, ::2] = 0.0
    p = p / p.sum(1, keepdim=True) * scale
    w = torch.rand(6, dtype=torch.float64) + 0.2 if weighted else None
    kw = dict(weight=w, label_smoothing=smoothing)
    o, g = _grad(lambda v: S.cross_entropy(v, p, **kw), x)
    r, gr = _grad(lambda v: F.cross_entropy(v, p, **kw), x)
    assert torch.allclose(o, r, atol=1e-12) and torch.allclose(g, gr, atol=1e-10)


def test_teacher_logits_match_probability_targets_f64():
    torch.manual_seed(3)
    x, zt = torch.randn(5, 7, dtype=torch.float64), torch.randn(5, 7, dtype=torch.float64)
    w = torch.rand(7, dtype=torch.float64) + 0.5
    for kw in ({}, {"weight": w}, {"label_smoothing": 0.1}):
        o, g = _grad(lambda v: S.cross_entropy(v, zt, target_is_logits=True, **kw), x)
        r, gr = _grad(lambda v: F.cross_entropy(v, F.softmax(zt, 1), **kw), x)
        assert torch.allclose(o, r, atol=1e-12) and torch.allclose(g, gr, atol=1e-10)


def test_all_ignored_mean_is_zero_and_low_precision_is_fp32():
    x = torch.randn(3, 4, requires_grad=True)
    loss = S.cross_entropy(x, torch.full((3,), -100))
    loss.backward()
    assert loss == 0 and (x.grad == 0).all()
    xb = torch.randn(3, 4, dtype=torch.bfloat16)
    assert S.cross_entropy(xb, torch.tensor([0, 1, 2])).dtype == torch.float32
    assert S.log_softmax(xb, 1).dtype == torch.bfloat16


def test_module_wrappers():
    x, t = torch.randn(4, 3), torch.tensor([0, 2, 1, 1])
    assert torch.allclose(S.CrossEntropyLoss(label_smoothing=0.1)(x, t), F.cross_entropy(x, t, label_smoothing=0.1))
    assert torch.allclose(S.Softmax(dim=1)(x), F.softmax(x, 1), atol=1e-6)
    assert torch.allclose(S.LogSoftmax(dim=1)(x), F.log_softmax(x, 1), atol=1e-6)
