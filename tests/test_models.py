"""WU-18..21: every branch and the fusion model run forward/backward on 8/19/32 channels, sizes come
from the montage, tiny batches overfit, outputs are deterministic, GCN is permutation invariant,
attention sums to one, every branch subset builds and the loss falls."""
from __future__ import annotations

import itertools

import pytest
import torch

from qeeg_pipeline.config import load_config
from qeeg_pipeline.models.cnn import CNNBranch
from qeeg_pipeline.models.fusion import BRANCHES, build_model
from qeeg_pipeline.models.gcn import DenseGCNLayer, GCNBranch, normalise_adjacency, pyg_available
from qeeg_pipeline.models.transformer import TransformerBranch
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.utils.seeding import set_seed

MONTAGES = ["test8", "std19_1020", "std32_1010"]
T, F, B, NCLS = 500, 21, 12, 6


def fake_batch(n_ch: int, n: int = B, t: int = T, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    adj = torch.rand(n, 5, n_ch, n_ch, generator=g)
    adj = (adj + adj.transpose(-1, -2)) / 2
    adj[..., torch.arange(n_ch), torch.arange(n_ch)] = 0
    return {"epochs": torch.randn(n, n_ch, t, generator=g), "node": torch.randn(n, n_ch, F, generator=g), "adj": adj}


def overfit(model: torch.nn.Module, call, y: torch.Tensor, steps: int = 150, lr: float = 1e-2) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    loss = torch.tensor(0.0)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(call(), y)
        loss.backward()
        opt.step()
    return float(loss.detach())


@pytest.mark.parametrize("mname", MONTAGES)
def test_cnn_shapes_backward_and_overfit(mname: str) -> None:
    n_ch = load_montage(mname).n_channels
    set_seed(0)
    m = CNNBranch(n_ch, T, embedding_dim=16, n_blocks=3, base_filters=8, n_classes=NCLS)
    x = fake_batch(n_ch)["epochs"]
    out = m(x)
    assert out.shape == (B, NCLS) and m.embed(x).shape == (B, 16)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    print(f"cnn[{mname}] params={m.n_parameters()}")
    y = torch.arange(B) % NCLS
    assert overfit(m, lambda: m(x), y) < 0.1
    with pytest.raises(ValueError, match="expected"):
        m(torch.randn(2, n_ch + 1, T))


def test_cnn_deterministic_and_no_channel_mix() -> None:
    set_seed(1)
    a = CNNBranch(8, T, embedding_dim=8, channel_mix=False)
    set_seed(1)
    b = CNNBranch(8, T, embedding_dim=8, channel_mix=False)
    x = torch.randn(3, 8, T)
    a.eval(), b.eval()
    assert torch.allclose(a(x), b(x))
    with pytest.raises(ValueError, match="too short"):
        CNNBranch(8, 4, n_blocks=4)


@pytest.mark.parametrize("mname", MONTAGES)
@pytest.mark.parametrize("pooling", ["mean", "attention"])
def test_gcn_shapes_permutation_invariance_overfit(mname: str, pooling: str) -> None:
    n_ch = load_montage(mname).n_channels
    set_seed(0)
    m = GCNBranch(n_ch, F, hidden=16, n_layers=2, embedding_dim=16, pooling=pooling, n_classes=NCLS)
    batch = fake_batch(n_ch)
    out = m(batch["node"], batch["adj"])
    assert out.shape == (B, NCLS)
    out.sum().backward()
    m.eval()
    e, imp = m.embed(batch["node"], batch["adj"], return_importance=True)
    assert imp.shape == (B, n_ch) and torch.allclose(imp.sum(-1), torch.ones(B), atol=1e-5)
    perm = torch.randperm(n_ch, generator=torch.Generator().manual_seed(3))
    e_perm = m.embed(batch["node"][:, perm], batch["adj"][:, :, perm][:, :, :, perm])
    assert torch.allclose(e, e_perm, atol=1e-5), "pooled embedding changed under node permutation"
    print(f"gcn[{mname},{pooling}] params={m.n_parameters()}")
    m.train()
    y = torch.arange(B) % NCLS
    assert overfit(m, lambda: m(batch["node"], batch["adj"]), y) < 0.1


def test_normalised_adjacency_and_3d_input() -> None:
    adj = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    a = normalise_adjacency(adj)
    assert torch.allclose(a, torch.full((1, 2, 2), 0.5))
    m = GCNBranch(2, 3, hidden=4, embedding_dim=4, pooling="mean")
    assert m.embed(torch.randn(1, 2, 3), adj).shape == (1, 4)
    with pytest.raises(ValueError, match="unknown pooling"):
        GCNBranch(2, 3, pooling="max")


@pytest.mark.skipif(not pyg_available(), reason="torch_geometric not installed")
def test_pyg_parity_with_dense_layer() -> None:
    from qeeg_pipeline.models.gcn import PyGGCNLayer
    set_seed(0)
    dense = DenseGCNLayer(F, 8)
    pyg = PyGGCNLayer(F, 8)
    pyg.load_from_dense(dense)
    batch = fake_batch(load_montage("std19_1020").n_channels, n=4)
    adj = batch["adj"].mean(1)
    out_dense = dense(batch["node"], normalise_adjacency(adj))
    out_pyg = pyg(batch["node"], adj)
    assert torch.allclose(out_dense, out_pyg, atol=1e-5), float((out_dense - out_pyg).abs().max())


@pytest.mark.skipif(not pyg_available(), reason="torch_geometric not installed")
def test_pyg_switch_through_config_matches_dense() -> None:
    """model.branches.gcn.implementation=pyg selects the PyG layers through build_model, and with the same
    weights the whole branch gives the dense branch's output (was an unwired flag before v1)."""
    from qeeg_pipeline.config.schema import ModelConfig
    from qeeg_pipeline.models.fusion import build_model
    from qeeg_pipeline.models.gcn import PyGGCNLayer
    n_ch = load_montage("test8").n_channels
    cfgs = {impl: ModelConfig.model_validate({"n_classes": NCLS, "branches": {"gcn": {"implementation": impl, "embedding_dim": 8, "hidden": 8}}})
            for impl in ("dense", "pyg")}
    set_seed(0)
    dense = build_model(cfgs["dense"], n_channels=n_ch, n_times=T, n_node_features=F).eval()
    pyg = build_model(cfgs["pyg"], n_channels=n_ch, n_times=T, n_node_features=F).eval()
    gd, gp = dense.branches["gcn"], pyg.branches["gcn"]
    assert gp.implementation == "pyg" and all(isinstance(layer, PyGGCNLayer) for layer in gp.layers)
    state = {k: v for k, v in dense.state_dict().items() if ".layers." not in k}
    pyg.load_state_dict(state, strict=False)
    for ld, lp in zip(gd.layers, gp.layers):
        lp.load_from_dense(ld)
    batch = fake_batch(n_ch, n=3)
    with torch.no_grad():
        assert torch.allclose(dense(batch)["logits"], pyg(batch)["logits"], atol=1e-5)


def test_pyg_switch_falls_back_to_dense_when_pyg_is_missing(monkeypatch, caplog) -> None:
    import qeeg_pipeline.models.gcn as gcn_mod
    monkeypatch.setattr(gcn_mod, "pyg_available", lambda: False)
    with caplog.at_level("WARNING"):
        b = gcn_mod.GCNBranch(4, F, implementation="pyg")
    assert b.implementation == "dense" and "torch_geometric is not importable" in caplog.text
    with pytest.raises(ValueError, match="unknown GCN implementation"):
        gcn_mod.GCNBranch(4, F, implementation="sparse")


@pytest.mark.parametrize("mname", MONTAGES)
@pytest.mark.parametrize("token_type", ["patch", "channel"])
def test_transformer_shapes_attention_overfit(mname: str, token_type: str) -> None:
    n_ch = load_montage(mname).n_channels
    set_seed(0)
    m = TransformerBranch(n_ch, T, token_type=token_type, patch_len=50, d_model=16, n_heads=2, depth=2, embedding_dim=16, n_classes=NCLS)
    x = fake_batch(n_ch)["epochs"]
    out = m(x)
    assert out.shape == (B, NCLS)
    out.sum().backward()
    m.eval()
    e, att = m.embed(x, return_attention=True)
    n_tok = T // 50 if token_type == "patch" else n_ch
    assert att.shape == (B, n_tok, n_tok) and torch.allclose(att.sum(-1), torch.ones(B, n_tok), atol=1e-5)
    print(f"transformer[{mname},{token_type}] params={m.n_parameters()}")
    m.train()
    y = torch.arange(B) % NCLS
    assert overfit(m, lambda: m(x), y, steps=200) < 0.1


def test_transformer_no_hard_coded_sequence_length() -> None:
    m = TransformerBranch(8, T, token_type="patch", patch_len=50, positional="sinusoidal", d_model=16)
    m.eval()
    assert m.embed(torch.randn(2, 8, 750)).shape == (2, m.embedding_dim)   # a longer epoch just gives more patches
    learned = TransformerBranch(8, T, token_type="patch", patch_len=50, positional="learned", d_model=16)
    with pytest.raises(ValueError, match="learned positions"):
        learned.embed(torch.randn(2, 8, 750))
    with pytest.raises(ValueError, match="divisible"):
        TransformerBranch(8, T, d_model=10, n_heads=3)


def test_every_branch_subset_builds_and_loss_falls() -> None:
    cfg = load_config(profile="synthetic_dev").model
    n_ch = load_montage("test8").n_channels
    batch = fake_batch(n_ch)
    y = torch.arange(B) % NCLS
    for r in range(1, 4):
        for subset in itertools.combinations(BRANCHES, r):
            set_seed(0)
            model = build_model(cfg, n_channels=n_ch, n_times=T, n_node_features=F, branches=list(subset))
            assert model.branch_names == [b for b in BRANCHES if b in subset]
            out = model(batch, return_extras=True)
            assert out["logits"].shape == (B, cfg.n_classes) and set(out["embeddings"]) == set(subset)
            if "gcn" in subset:
                assert out["gcn_node_importance"].shape == (B, n_ch)
            if "transformer" in subset:
                assert out["transformer_attention"] is not None
            first = float(torch.nn.functional.cross_entropy(out["logits"], y))
            last = overfit(model, lambda model=model: model(batch)["logits"], y, steps=30)
            assert last < first, (subset, first, last)
    with pytest.raises(ValueError, match="no branch enabled"):
        build_model(cfg, n_channels=n_ch, n_times=T, n_node_features=F, branches=[])


def test_branch_dropout_keeps_at_least_one_branch() -> None:
    cfg = load_config(profile="synthetic_dev").model.model_copy(update={"fusion": load_config(profile="synthetic_dev").model.fusion.model_copy(update={"branch_dropout": 0.9})})
    model = build_model(cfg, n_channels=8, n_times=T, n_node_features=F)
    model.train()
    set_seed(0)
    out = model(fake_batch(8, n=64))
    assert torch.isfinite(out["logits"]).all()
    model.eval()
    a = model(fake_batch(8))["logits"]
    b = model(fake_batch(8))["logits"]
    assert torch.allclose(a, b)                                        # no dropout at eval time
    counts = model.n_parameters()
    assert counts["total"] == sum(v for k, v in counts.items() if k != "total")
    print("fusion params", counts)
