import torch
import torch.nn as nn


class TimeSformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_encoders = self.cfg.MODEL.n_encoders

        self.video_patcher = VideoPatcher(self.cfg)
        self.encoders = nn.ModuleList([Encoder(cfg) for _ in range(self.n_encoders)])
        self.head = Head(self.cfg)

    def forward(self, x: torch.Tensor):
        x = self.video_patcher(x)
        for encoder in self.encoders:
            x = encoder(x)

        x = x[:, 0, :]
        x = self.head(x)

        return x


class VideoPatcher(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.img_size = self.cfg.DATA.img_size
        self.patch_size = self.cfg.DATA.patch_size
        self.n_patches = (self.img_size // self.patch_size) ** 2
        self.lin_in = (self.patch_size**2) * 3
        self.embed_dim = self.cfg.MODEL.embed_dim
        self.n_frames = self.cfg.DATA.n_frames

        self.unfold = nn.Unfold(kernel_size=self.patch_size, stride=self.patch_size)
        self.linear = nn.Linear(self.lin_in, self.embed_dim)

        self.class_token = nn.Parameter(torch.randn(1, 1, self.embed_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.n_frames * self.n_patches, self.embed_dim) * 0.02)

    def forward(self, x: torch.Tensor):
        B, F = x.shape[:2]
        x = torch.flatten(x, 0, 1)
        x = self.unfold(x)
        x = torch.transpose(x, dim0=-2, dim1=-1)
        x = self.linear(x)
        x = torch.unflatten(x, 0, (B, F))
        N = x.shape[2]
        x = torch.flatten(x, 1, 2)
        x = x + self.pos_embedding
        class_token = self.class_token.expand(B, -1, -1)
        x = torch.cat([class_token, x], dim=1)

        return x


class TimeAttentionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.MODEL.embed_dim
        self.n_heads = self.cfg.MODEL.n_heads
        self.head_dim = self.embed_dim // self.n_heads
        self.n_frames = self.cfg.DATA.n_frames
        self.img_size = self.cfg.DATA.img_size
        self.patch_size = self.cfg.DATA.patch_size
        self.n_patches = (self.img_size // self.patch_size) ** 2
        self.dropout_rate = self.cfg.MODEL.dropout_rate

        self.query = nn.Linear(self.embed_dim, self.head_dim)
        self.key = nn.Linear(self.embed_dim, self.head_dim)
        self.value = nn.Linear(self.embed_dim, self.head_dim)
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x: torch.Tensor):
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        query = query.unflatten(1, (self.n_frames, self.n_patches))
        query = query.transpose(dim0=1, dim1=2)

        key = key.unflatten(1, (self.n_frames, self.n_patches))
        key = key.transpose(dim0=1, dim1=2)
        key = key.transpose(dim0=-2, dim1=-1)

        value = value.unflatten(1, (self.n_frames, self.n_patches))
        value = value.transpose(dim0=1, dim1=2)

        attn = (query @ key) / (self.head_dim**0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        attn = attn @ value
        attn = attn.transpose(dim0=1, dim1=2)
        attn = attn.flatten(1, 2)

        return attn


class SpaceAttentionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.MODEL.embed_dim
        self.n_heads = self.cfg.MODEL.n_heads
        self.head_dim = self.embed_dim // self.n_heads
        self.dropout_rate = self.cfg.MODEL.dropout_rate

        self.query = nn.Linear(self.embed_dim, self.head_dim)
        self.key = nn.Linear(self.embed_dim, self.head_dim)
        self.value = nn.Linear(self.embed_dim, self.head_dim)
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x: torch.Tensor):
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        attn = (query @ key.transpose(dim0=-2, dim1=-1)) / (self.head_dim**0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        attn = attn @ value

        return attn


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.MODEL.embed_dim

        self.model = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 4), nn.GELU(), nn.Linear(self.embed_dim * 4, self.embed_dim)
        )

    def forward(self, x: torch.Tensor):
        x = self.model(x)

        return x


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.MODEL.embed_dim
        self.n_heads = self.cfg.MODEL.n_heads
        self.F = self.cfg.DATA.n_frames
        self.img_size = self.cfg.DATA.img_size
        self.patch_size = self.cfg.DATA.patch_size
        self.N = (self.img_size // self.patch_size) ** 2

        self.layernorm1 = nn.LayerNorm(self.embed_dim)
        self.time_attention_heads = nn.ModuleList([TimeAttentionHead(cfg) for _ in range(self.n_heads)])
        self.time_projection = nn.Linear(self.embed_dim, self.embed_dim)
        self.layernorm2 = nn.LayerNorm(self.embed_dim)
        self.space_attention_heads = nn.ModuleList([SpaceAttentionHead(cfg) for _ in range(self.n_heads)])
        self.space_projection = nn.Linear(self.embed_dim, self.embed_dim)
        self.layernorm3 = nn.LayerNorm(self.embed_dim)
        self.mlp = MLP(self.cfg)

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        cls_token1 = x[:, :1, :]
        residual1 = x[:, 1:, :]
        x = self.layernorm1(x)
        x = x[:, 1:, :]
        x = torch.cat([time_attn_head(x) for time_attn_head in self.time_attention_heads], dim=-1)
        x = self.time_projection(x)
        x = x + residual1
        residual2 = torch.cat([cls_token1, x], dim=-2)
        x = self.layernorm2(residual2)
        cls_token2 = x[:, torch.newaxis, :1, :]
        x = x[:, 1:, :]
        x = x.unflatten(1, (self.F, self.N))
        cls_token2 = cls_token2.expand(B, self.F, 1, self.embed_dim)
        x = torch.cat([cls_token2, x], dim=-2)
        x = torch.cat([space_attn_head(x) for space_attn_head in self.space_attention_heads], dim=-1)
        x = self.space_projection(x)
        cls_token3 = x[:, :, :1, :]
        x = x[:, :, 1:, :]
        x = x.flatten(1, 2)
        mean_cls = torch.mean(cls_token3, dim=1)
        x = torch.cat([mean_cls, x], dim=1)
        residual3 = x + residual2
        x = self.layernorm3(residual3)
        x = self.mlp(x)
        x = x + residual3

        return x


class Head(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.MODEL.embed_dim
        self.n_classes = self.cfg.MODEL.n_classes

        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.n_classes),
        )

    def forward(self, x: torch.Tensor):
        x = self.head(x)

        return x
