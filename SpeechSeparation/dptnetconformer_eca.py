# dptnet_ms_conformer_eca.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. Normalization
# =========================================================

class GlobalLayerNorm(nn.Module):
    """
    Global Layer Normalization.
    支持:
        [B, C, T]
        [B, C, K, S]
    """
    def __init__(self, channel_size, eps=1e-8):
        super(GlobalLayerNorm, self).__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, channel_size, 1))
        self.beta = nn.Parameter(torch.zeros(1, channel_size, 1))

    def forward(self, x):
        if x.dim() == 3:
            mean = x.mean(dim=(1, 2), keepdim=True)
            var = ((x - mean) ** 2).mean(dim=(1, 2), keepdim=True)
            x = (x - mean) / torch.sqrt(var + self.eps)
            return x * self.gamma + self.beta

        elif x.dim() == 4:
            B, C, K, S = x.shape
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            var = ((x - mean) ** 2).mean(dim=(1, 2, 3), keepdim=True)

            gamma = self.gamma.view(1, C, 1, 1)
            beta = self.beta.view(1, C, 1, 1)

            x = (x - mean) / torch.sqrt(var + self.eps)
            return x * gamma + beta

        else:
            raise RuntimeError("GlobalLayerNorm only supports 3-D or 4-D input.")


# =========================================================
# 2. Efficient Channel Attention
# =========================================================

class ECABlock(nn.Module):
    """
    Efficient Channel Attention.
    支持:
        [B, C, T]
        [B, C, K, S]
    """
    def __init__(self, channels, k_size=3):
        super(ECABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k_size,
            padding=(k_size - 1) // 2,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        origin_dim = x.dim()

        if origin_dim == 3:
            B, C, T = x.shape
            y = x
        elif origin_dim == 4:
            B, C, K, S = x.shape
            y = x.view(B, C, -1)
        else:
            raise RuntimeError("ECABlock only supports 3-D or 4-D input.")

        y = self.avg_pool(y)          # [B, C, 1]
        y = y.transpose(1, 2)         # [B, 1, C]
        y = self.conv(y)              # [B, 1, C]
        y = self.sigmoid(y)
        y = y.transpose(1, 2)         # [B, C, 1]

        if origin_dim == 4:
            y = y.view(B, C, 1, 1)

        return x * y


# =========================================================
# 3. Encoder and Decoder
# =========================================================

class Encoder(nn.Module):
    """
    Encoder:
        Conv1d + ReLU + ECA
    输入:
        [B, T] 或 [B, 1, T]
    输出:
        [B, N, L']
    """
    def __init__(self, L=16, N=256):
        super(Encoder, self).__init__()
        self.L = L
        self.N = N

        self.conv1d = nn.Conv1d(
            in_channels=1,
            out_channels=N,
            kernel_size=L,
            stride=L // 2,
            bias=False
        )

        self.eca = ECABlock(N, k_size=3)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = F.relu(self.conv1d(x))
        x = self.eca(x)
        return x


class Decoder(nn.Module):
    """
    Decoder:
        ConvTranspose1d
    输入:
        [B, N, L']
    输出:
        [B, 1, T]
    """
    def __init__(self, L=16, N=256):
        super(Decoder, self).__init__()
        self.deconv1d = nn.ConvTranspose1d(
            in_channels=N,
            out_channels=1,
            kernel_size=L,
            stride=L // 2,
            bias=False
        )

    def forward(self, x):
        return self.deconv1d(x)


# =========================================================
# 4. Enhanced Depthwise Separable Convolution
# =========================================================

class EnhancedDepthwiseSeparableConv1d(nn.Module):
    """
    增强型深度可分离卷积 EDSConv:
        Pointwise Conv
        Depthwise Conv
        BatchNorm
        Swish
        ECA
        Pointwise Conv
    输入输出:
        [B, C, T]
    """
    def __init__(self, channels, kernel_size, expansion=2, dropout=0.0):
        super(EnhancedDepthwiseSeparableConv1d, self).__init__()

        hidden_channels = channels * expansion
        padding = (kernel_size - 1) // 2

        self.pointwise_in = nn.Conv1d(
            channels,
            hidden_channels,
            kernel_size=1
        )

        self.depthwise = nn.Conv1d(
            hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=hidden_channels,
            bias=False
        )

        self.bn = nn.BatchNorm1d(hidden_channels)
        self.act = nn.SiLU()
        self.eca = ECABlock(hidden_channels, k_size=3)

        self.pointwise_out = nn.Conv1d(
            hidden_channels,
            channels,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.pointwise_in(x)
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.eca(x)
        x = self.pointwise_out(x)
        x = self.dropout(x)
        return x


# =========================================================
# 5. Conformer Modules
# =========================================================

class FeedForwardModule(nn.Module):
    """
    Conformer FFN.
    输入输出:
        [B, T, D]
    """
    def __init__(self, dim, hidden_dim=256, dropout=0.0):
        super(FeedForwardModule, self).__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class StandardConformerConvModule(nn.Module):
    """
    标准 Conformer 卷积模块。
    用于 inter path，建模块间全局上下文。
    输入输出:
        [B, T, D]
    """
    def __init__(self, dim, kernel_size=31, dropout=0.0):
        super(StandardConformerConvModule, self).__init__()

        self.norm = nn.LayerNorm(dim)

        self.pointwise_in = nn.Conv1d(
            in_channels=dim,
            out_channels=dim * 2,
            kernel_size=1
        )

        self.glu = nn.GLU(dim=1)

        self.depthwise = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=dim,
            bias=False
        )

        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()

        self.pointwise_out = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = self.norm(x)
        x = x.transpose(1, 2)          # [B, D, T]

        x = self.pointwise_in(x)
        x = self.glu(x)
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.pointwise_out(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)          # [B, T, D]
        return residual + x


class MultiScaleConformerConvModule(nn.Module):
    """
    多尺度 Conformer 卷积模块。
    用于 intra path，建模块内局部细节。
    多分支卷积核默认:
        3, 7, 11
    每个分支使用 EDSConv。
    输入输出:
        [B, T, D]
    """
    def __init__(self, dim, kernels=(3, 7, 11), dropout=0.0):
        super(MultiScaleConformerConvModule, self).__init__()

        self.norm = nn.LayerNorm(dim)

        self.pointwise_in = nn.Conv1d(
            in_channels=dim,
            out_channels=dim * 2,
            kernel_size=1
        )

        self.glu = nn.GLU(dim=1)

        self.branches = nn.ModuleList([
            EnhancedDepthwiseSeparableConv1d(
                channels=dim,
                kernel_size=k,
                expansion=2,
                dropout=dropout
            )
            for k in kernels
        ])

        self.eca = ECABlock(dim, k_size=3)

        self.pointwise_out = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = self.norm(x)
        x = x.transpose(1, 2)          # [B, D, T]

        x = self.pointwise_in(x)
        x = self.glu(x)

        y = 0
        for branch in self.branches:
            y = y + branch(x)

        y = y / len(self.branches)
        y = self.eca(y)
        y = self.pointwise_out(y)
        y = self.dropout(y)

        y = y.transpose(1, 2)          # [B, T, D]
        return residual + y


class ConformerBlock(nn.Module):
    """
    Conformer Block:
        1/2 FFN
        MHSA
        Conv Module
        1/2 FFN
        LayerNorm
    输入输出:
        [B, T, D]
    """
    def __init__(
        self,
        dim,
        nhead=8,
        ff_dim=256,
        dropout=0.0,
        conv_module="standard"
    ):
        super(ConformerBlock, self).__init__()

        self.ffn1 = FeedForwardModule(dim, ff_dim, dropout)

        self.self_attn_norm = nn.LayerNorm(dim)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        if conv_module == "multiscale":
            self.conv = MultiScaleConformerConvModule(
                dim=dim,
                kernels=(3, 7, 11),
                dropout=dropout
            )
        elif conv_module == "standard":
            self.conv = StandardConformerConvModule(
                dim=dim,
                kernel_size=31,
                dropout=dropout
            )
        else:
            raise ValueError("conv_module must be 'standard' or 'multiscale'.")

        self.ffn2 = FeedForwardModule(dim, ff_dim, dropout)
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(x)

        attn_input = self.self_attn_norm(x)
        attn_output, _ = self.self_attn(
            attn_input,
            attn_input,
            attn_input,
            need_weights=False
        )

        x = x + self.dropout(attn_output)
        x = self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        x = self.final_norm(x)

        return x


# =========================================================
# 6. DPT Block
# =========================================================

class DPTBlock(nn.Module):
    """
        intra path: Multi-Scale Conformer
        inter path: Standard Conformer

    输入输出:
        [B, N, K, S]
    其中:
        B: batch size
        N: feature dim
        K: chunk size
        S: number of chunks
    """
    def __init__(
        self,
        input_size,
        nhead=8,
        ff_dim=256,
        dropout=0.0
    ):
        super(DPTBlock, self).__init__()

        self.intra_conformer = ConformerBlock(
            dim=input_size,
            nhead=nhead,
            ff_dim=ff_dim,
            dropout=dropout,
            conv_module="multiscale"
        )

        self.inter_conformer = ConformerBlock(
            dim=input_size,
            nhead=nhead,
            ff_dim=ff_dim,
            dropout=dropout,
            conv_module="standard"
        )

    def forward(self, x):
        B, N, K, S = x.shape

        # intra path: 对每个 chunk 内部 K 维建模
        # [B, N, K, S] -> [B*S, K, N]
        row_input = x.permute(0, 3, 2, 1).contiguous()
        row_input = row_input.view(B * S, K, N)

        row_output = self.intra_conformer(row_input)

        # [B*S, K, N] -> [B, N, K, S]
        row_output = row_output.view(B, S, K, N)
        row_output = row_output.permute(0, 3, 2, 1).contiguous()

        x = x + row_output

        # inter path: 对 chunk 间 S 维建模
        # [B, N, K, S] -> [B*K, S, N]
        col_input = x.permute(0, 2, 3, 1).contiguous()
        col_input = col_input.view(B * K, S, N)

        col_output = self.inter_conformer(col_input)

        # [B*K, S, N] -> [B, N, K, S]
        col_output = col_output.view(B, K, S, N)
        col_output = col_output.permute(0, 3, 1, 2).contiguous()

        x = x + col_output
        return x


# =========================================================
# 7. Separator / Mask Network
# =========================================================

class Separator(nn.Module):
    """
        1. LayerNorm + Bottleneck Conv
        2. Split Feature
        3. 多层 DPTBlock
        4. Mask Estimation

    输入:
        [B, N, T]
    输出:
        [B, C, N, T]
    """
    def __init__(
        self,
        N=256,
        C=2,
        B=6,
        H=8,
        K=100,
        ff_dim=256,
        dropout=0.0,
        mask_nonlinear="relu"
    ):
        super(Separator, self).__init__()

        self.N = N
        self.C = C
        self.B = B
        self.H = H
        self.K = K

        self.norm = GlobalLayerNorm(N)

        self.bottleneck = nn.Conv1d(
            in_channels=N,
            out_channels=N,
            kernel_size=1,
            bias=False
        )

        self.dpt_blocks = nn.ModuleList([
            DPTBlock(
                input_size=N,
                nhead=H,
                ff_dim=ff_dim,
                dropout=dropout
            )
            for _ in range(B)
        ])

        self.prelu = nn.PReLU()

        self.mask_conv2d = nn.Conv2d(
            in_channels=N,
            out_channels=C * N,
            kernel_size=1
        )

        if mask_nonlinear == "relu":
            self.mask_nonlinear = nn.ReLU()
        elif mask_nonlinear == "sigmoid":
            self.mask_nonlinear = nn.Sigmoid()
        elif mask_nonlinear == "softmax":
            self.mask_nonlinear = nn.Softmax(dim=1)
        else:
            raise ValueError("mask_nonlinear must be 'relu', 'sigmoid', or 'softmax'.")

    def pad_segment(self, x, K):
        """
        输入:
            x: [B, N, T]
        输出:
            padded x: [B, N, T_pad]
            rest: padding length
        """
        B, N, T = x.shape
        P = K // 2

        rest = K - (P + T % K) % K
        if rest > 0:
            pad = torch.zeros(B, N, rest, dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=2)

        pad_aux = torch.zeros(B, N, P, dtype=x.dtype, device=x.device)
        x = torch.cat([pad_aux, x, pad_aux], dim=2)

        return x, rest

    def split_feature(self, x, K):
        """
        将连续特征分成重叠块。
        输入:
            [B, N, T]
        输出:
            [B, N, K, S]
        """
        B, N, T = x.shape
        P = K // 2

        x, rest = self.pad_segment(x, K)

        segment1 = x[:, :, :-P].contiguous().view(B, N, -1, K)
        segment2 = x[:, :, P:].contiguous().view(B, N, -1, K)

        segments = torch.cat([segment1, segment2], dim=3)
        segments = segments.view(B, N, -1, K)
        segments = segments.transpose(2, 3).contiguous()

        return segments, rest

    def merge_feature(self, x, rest):
        """
        将重叠块还原成连续特征。
        输入:
            [B, N, K, S]
        输出:
            [B, N, T]
        """
        B, N, K, S = x.shape
        P = K // 2

        x = x.transpose(2, 3).contiguous().view(B, N, -1, K * 2)

        input1 = x[:, :, :, :K].contiguous().view(B, N, -1)[:, :, P:]
        input2 = x[:, :, :, K:].contiguous().view(B, N, -1)[:, :, :-P]

        output = input1 + input2

        if rest > 0:
            output = output[:, :, :-rest]

        return output.contiguous()

    def forward(self, x):
        """
        x:
            [B, N, T]
        return:
            [B, C, N, T]
        """
        B, N, T = x.shape

        x = self.norm(x)
        x = self.bottleneck(x)

        x, rest = self.split_feature(x, self.K)

        for block in self.dpt_blocks:
            x = block(x)

        x = self.prelu(x)
        x = self.mask_conv2d(x)        # [B, C*N, K, S]

        B, CN, K, S = x.shape
        x = x.view(B * self.C, self.N, K, S)

        x = self.merge_feature(x, rest)    # [B*C, N, T]
        x = x.view(B, self.C, self.N, -1)  # [B, C, N, T]

        if x.size(-1) > T:
            x = x[..., :T]
        elif x.size(-1) < T:
            pad_len = T - x.size(-1)
            x = F.pad(x, (0, pad_len))

        x = self.mask_nonlinear(x)
        return x


# =========================================================
# 8. Complete Model
# =========================================================

class DPTNetMSConformerECA(nn.Module):
    """
    完整改进 DPTNet 模型。

    输入:
        mixture: [B, T] 或 [B, 1, T]

    输出:
        separated_audio: [B, C, T]
    """
    def __init__(
        self,
        L=16,
        N=256,
        C=2,
        B=6,
        H=8,
        K=100,
        ff_dim=256,
        dropout=0.0,
        mask_nonlinear="relu"
    ):
        super(DPTNetMSConformerECA, self).__init__()

        self.L = L
        self.N = N
        self.C = C

        self.encoder = Encoder(L=L, N=N)

        self.separator = Separator(
            N=N,
            C=C,
            B=B,
            H=H,
            K=K,
            ff_dim=ff_dim,
            dropout=dropout,
            mask_nonlinear=mask_nonlinear
        )

        self.decoder = Decoder(L=L, N=N)

    def forward(self, mixture):
        """
        mixture:
            [B, T] 或 [B, 1, T]

        return:
            [B, C, T]
        """
        if mixture.dim() == 3:
            mixture = mixture.squeeze(1)

        B, T_origin = mixture.shape

        enc_feature = self.encoder(mixture)          # [B, N, T_enc]
        masks = self.separator(enc_feature)          # [B, C, N, T_enc]

        source_features = masks * enc_feature.unsqueeze(1)

        separated = []

        for c in range(self.C):
            source_c = source_features[:, c, :, :]   # [B, N, T_enc]
            wav_c = self.decoder(source_c)           # [B, 1, T_dec]
            separated.append(wav_c)

        separated = torch.cat(separated, dim=1)      # [B, C, T_dec]

        if separated.size(-1) > T_origin:
            separated = separated[..., :T_origin]
        elif separated.size(-1) < T_origin:
            pad_len = T_origin - separated.size(-1)
            separated = F.pad(separated, (0, pad_len))

        return separated


# =========================================================
# 9. SI-SNR Loss with PIT
# =========================================================

def si_snr(est_source, source, eps=1e-8):
    """
    Scale-Invariant Signal-to-Noise Ratio.
    est_source:
        [B, T]
    source:
        [B, T]
    return:
        [B]
    """
    est_source = est_source - torch.mean(est_source, dim=1, keepdim=True)
    source = source - torch.mean(source, dim=1, keepdim=True)

    projection = torch.sum(est_source * source, dim=1, keepdim=True) * source
    projection = projection / (torch.sum(source ** 2, dim=1, keepdim=True) + eps)

    noise = est_source - projection

    ratio = torch.sum(projection ** 2, dim=1) / (torch.sum(noise ** 2, dim=1) + eps)
    return 10 * torch.log10(ratio + eps)


def pit_si_snr_loss(est_sources, sources):
    """
    PIT SI-SNR Loss.
    当前实现支持 C=2。
    est_sources:
        [B, C, T]
    sources:
        [B, C, T]
    return:
        scalar loss
    """
    B, C, T = est_sources.shape

    if C != 2:
        raise NotImplementedError("This simple PIT loss currently supports C=2 only.")

    s1 = sources[:, 0, :]
    s2 = sources[:, 1, :]

    e1 = est_sources[:, 0, :]
    e2 = est_sources[:, 1, :]

    loss_perm1 = -(si_snr(e1, s1) + si_snr(e2, s2)) / 2
    loss_perm2 = -(si_snr(e1, s2) + si_snr(e2, s1)) / 2

    loss = torch.min(loss_perm1, loss_perm2)
    return loss.mean()


# =========================================================
# 10. Quick Test
# =========================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = DPTNetMSConformerECA(
        L=16,
        N=128,
        C=2,
        B=2,
        H=4,
        K=100,
        ff_dim=256,
        dropout=0.1,
        mask_nonlinear="relu"
    ).to(device)

    mixture = torch.randn(2, 16000).to(device)
    output = model(mixture)

    print("Input shape :", mixture.shape)
    print("Output shape:", output.shape)

    target = torch.randn(2, 2, 16000).to(device)
    loss = pit_si_snr_loss(output, target)

    print("Loss:", loss.item())