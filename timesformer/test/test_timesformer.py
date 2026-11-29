import pytest
import torch

from timesformer.model.timesformer_model import (
    MLP,
    Encoder,
    Head,
    SpaceAttentionHead,
    TimeAttentionHead,
    TimeSformer,
    VideoPatcher,
)
from timesformer.utils.misc import load_config


@pytest.fixture
def cfg():
    return load_config("timesformer/config/timesformer_config.yaml")


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_videopatcher(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim

    x = torch.rand(bs, F, 3, img_size, img_size)
    video_patcher = VideoPatcher(cfg)
    out = video_patcher(x)

    assert out.shape == (bs, F * N + 1, D)


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_time_attention(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim
    n_heads = cfg.MODEL.n_heads

    x = torch.rand(bs, F * N, D)
    timeattentionhead = TimeAttentionHead(cfg)
    out = timeattentionhead(x)

    assert out.shape == (bs, F * N, D // n_heads)


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_space_attention(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim
    n_heads = cfg.MODEL.n_heads

    x = torch.rand(bs, F, N + 1, D)
    spaceattentionhead = SpaceAttentionHead(cfg)
    out = spaceattentionhead(x)

    assert out.shape == (bs, F, N + 1, D // n_heads)


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_mlp(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim

    x = torch.rand(bs, F * N + 1, D)
    mlp = MLP(cfg)
    out = mlp(x)

    assert out.shape == (bs, F * N + 1, D)


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_encoder(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim

    x = torch.rand(bs, F * N + 1, D)
    encoder = Encoder(cfg)
    out = encoder(x)

    assert out.shape == x.shape


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_head(cfg, bs):
    D = cfg.MODEL.embed_dim
    n_classes = cfg.MODEL.n_classes

    x = torch.rand(bs, D)
    head = Head(cfg)
    out = head(x)

    assert out.shape == (bs, n_classes)


@pytest.mark.parametrize("bs", [1, 2, 4])
def test_timesformer(cfg, bs):
    F = cfg.DATA.n_frames
    img_size = cfg.DATA.img_size
    patch_size = cfg.DATA.patch_size
    N = (img_size // patch_size) ** 2
    D = cfg.MODEL.embed_dim
    n_classes = cfg.MODEL.n_classes

    x = torch.rand(bs, F, 3, img_size, img_size)
    timesformer = TimeSformer(cfg)
    out = timesformer(x)

    assert out.shape == (bs, n_classes)
