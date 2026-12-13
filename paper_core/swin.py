import torch
from torch import nn
from torch.nn import functional as F


def rearrange(x, pattern, *, h=None, w=None):
    """在二维特征图和展平的特征序列之间转换。"""
    if pattern == 'b c h w -> b (h w) c':
        return x.flatten(2).transpose(1, 2)
    if pattern == 'b (h w) c -> b c h w':
        b, n, c = x.shape
        if h is None or w is None or n != h * w:
            raise ValueError('h/w must match the sequence length')
        return x.transpose(1, 2).reshape(b, c, h, w)
    raise ValueError('unsupported layout pattern')


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size=5, num_heads=4):
        super().__init__()
        if dim % num_heads:
            raise ValueError('attention channels must be divisible by num_heads')
        self.dim, self.window_size, self.num_heads = dim, window_size, num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        size = 2 * window_size - 1
        self.relative_position_bias_table = nn.Parameter(torch.zeros(size * size, num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window_size),
                                           torch.arange(window_size), indexing='ij')).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel += window_size - 1
        self.register_buffer('relative_position_index', rel[..., 0] * size + rel[..., 1])
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, valid):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        attn = attn + bias.reshape(n, n, self.num_heads).permute(2, 0, 1)[None]
        attn = attn.masked_fill(~valid[:, None, None, :], torch.finfo(attn.dtype).min)
        return self.proj((attn.softmax(-1) @ v).transpose(1, 2).reshape(b, n, c))


def partition(x, m):
    b, h, w, c = x.shape
    return x.reshape(b, h // m, m, w // m, m, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, m*m, c)


# 轻量化Swin Transformer模块：窗口大小、MLP扩张比、通道压缩
class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution=None, num_heads=4,
                 window_size=5, mlp_ratio=2.0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        # 通道压缩与恢复
        self.channel_reduce = nn.Conv2d(dim, dim // 2, kernel_size=1)
        self.channel_expand = nn.Conv2d(dim // 2, dim, kernel_size=1)
        # LayerNorm与注意力
        self.norm1 = nn.LayerNorm(dim // 2)
        self.attn = WindowAttention(dim // 2, window_size, num_heads)
        # LayerNorm与MLP
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # 通道压缩 C → C/2
        x = self.channel_reduce(x)
        # 转换为序列格式 (B, H*W, C/2)
        x = rearrange(x, 'b c h w -> b (h w) c')
        # 注意力部分（残差连接）
        shortcut = x
        x = self.norm1(x)
        x = apply_window_attention(
            self.attn, x, H, W, self.window_size)
        x = shortcut + x
        # 先恢复空间格式和通道：96 → 192
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        x = self.channel_expand(x)
        # MLP部分（残差连接）
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = x + self.mlp(self.norm2(x))
        # 恢复空间格式
        return rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)


# 轻量化Swin Transformer外层接口
class SwinTransformer(nn.Module):
    """用输入和输出投影连接主干网络与单层窗口注意力模块。"""
    def __init__(self, c1, c2, num_layers=1, inner_dim=192,
                 window_size=5, mlp_ratio=2.0, num_heads=4):
        super().__init__()
        if int(num_layers) != 1 or float(num_layers) != 1.0:
            raise ValueError('SwinTransformer 仅支持 num_layers=1。')
        self.inner_dim = inner_dim
        self.input_proj = (nn.Identity() if c1 == inner_dim
                           else nn.Conv2d(c1, inner_dim, 1))
        self.block = SwinTransformerBlock(
            dim=inner_dim, window_size=window_size,
            mlp_ratio=mlp_ratio, num_heads=num_heads)
        self.output_proj = (nn.Identity() if c2 == inner_dim
                            else nn.Conv2d(inner_dim, c2, 1))

    def forward(self, x):
        return self.output_proj(self.block(self.input_proj(x)))


def apply_window_attention(attn, x, h, w, window_size):
    """按固定窗口划分特征图，屏蔽补边位置，计算注意力后还原空间布局。"""
    b, n, c = x.shape
    if n != h * w:
        raise ValueError('sequence length does not match feature-map dimensions')
    m = window_size
    ph, pw = (-h) % m, (-w) % m
    z = x.reshape(b, h, w, c).permute(0, 3, 1, 2)
    z = F.pad(z, (0, pw, 0, ph)).permute(0, 2, 3, 1)
    hp, wp = h + ph, w + pw
    valid = torch.ones((b, 1, h, w), dtype=torch.bool, device=x.device)
    valid = F.pad(valid, (0, pw, 0, ph), value=False)
    valid = partition(valid.permute(0, 2, 3, 1), m).squeeze(-1)
    windows = attn(partition(z, m), valid)
    z = windows.reshape(b, hp // m, wp // m, m, m, c)
    z = z.permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, c)
    return z[:, :h, :w].reshape(b, h * w, c)
