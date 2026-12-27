import pytest
import torch

from qkd_cross_protocol.models import ProtocolDetector, gradient_reverse

@pytest.mark.parametrize("mode", ["shared", "dann", "shared_private", "moe"])
def test_forward_and_grad(mode):
    m = ProtocolDetector(4, hidden=16, mode=mode,
                         training_protocols=("bb84", "bkm07"))
    x = torch.randn(6, 12, 4, requires_grad=True)
    mask = torch.ones_like(x, dtype=torch.bool)
    protocol = ["bb84", "bkm07", "e91", "bb84", "bkm07", "e91"]
    out = m(x, mask, protocol, domain_lambda=.4)
    assert out["logits"].shape == (6,)
    assert out["routes"].shape == (6, 3)
    assert torch.isfinite(out["logits"]).all()
    out["logits"].sum().backward()
    assert x.grad is not None
    assert torch.equal(out["routes"][2], torch.tensor([1., 0., 0.]))

@pytest.mark.parametrize("route", ["explicit", "learned"])
def test_moe_routing(route):
    m = ProtocolDetector(3, hidden=16, mode="moe", routing=route,
                         training_protocols=("bb84", "e91"))
    x = torch.randn(4, 10, 3)
    mask = torch.ones_like(x, dtype=torch.bool)
    out = m(x, mask, ["bb84", "e91", "bkm07", "bb84"])
    assert torch.isfinite(out["logits"]).all()
    assert torch.allclose(out["routes"].sum(1), torch.ones(4))
    assert out["routes"][2, 0] == 1

def test_prefix_causality():
    m = ProtocolDetector(4, hidden=12)
    m.eval()
    x = torch.randn(2, 13, 4)
    mask = torch.ones_like(x, dtype=torch.bool)
    with torch.no_grad():
        full = m.temporal_features(x, mask)[:, :7]
        prefix = m.temporal_features(x[:, :7], mask[:, :7])
    assert torch.allclose(full, prefix, atol=1e-6), "Future leakage"

def test_reverse_grad_and_lora():
    x = torch.tensor([1.], requires_grad=True)
    gradient_reverse(x, .5).sum().backward()
    assert x.grad.item() == -.5
    m = ProtocolDetector(3, hidden=16, lora_rank=4)
    params = m.adaptation_parameters("lora")
    assert sum(p.numel() for p in params) < m.parameter_counts()["total"]
    assert len(params) == 2
