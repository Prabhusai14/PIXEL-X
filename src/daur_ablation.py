import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)


class FrequencyBranch(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.process = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU()
        )

    def forward(self, x):

        fft = torch.fft.fft2(x)
        fft = torch.fft.fftshift(fft)

        magnitude = torch.log1p(
            torch.abs(fft)
        )

        mean = magnitude.mean(
            dim=(-2, -1),
            keepdim=True
        )

        std = magnitude.std(
            dim=(-2, -1),
            keepdim=True
        ).clamp_min(1e-6)

        magnitude = (
            magnitude - mean
        ) / std

        return self.process(magnitude)


class ChannelAttention(nn.Module):

    def __init__(self, channels):

        super().__init__()

        hidden = max(
            channels // 4,
            8
        )

        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        return x * self.attention(x)


class DAURAblation(nn.Module):

    def __init__(
        self,
        channels=48,
        num_blocks=6,
        use_frequency=False,
        use_attention=True
    ):

        super().__init__()

        self.use_frequency = use_frequency
        self.use_attention = use_attention

        self.input_conv = nn.Conv2d(
            1,
            channels,
            3,
            padding=1
        )

        self.spatial_blocks = nn.Sequential(
            *[
                ConvBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        if use_frequency:

            self.frequency = FrequencyBranch(
                channels
            )

            self.fusion = nn.Sequential(
                nn.Conv2d(
                    channels * 2,
                    channels,
                    1
                ),
                nn.GELU(),
                nn.Conv2d(
                    channels,
                    channels,
                    3,
                    padding=1
                )
            )

        if use_attention:

            self.attention = ChannelAttention(
                channels
            )

        self.refinement = nn.Sequential(
            ConvBlock(channels),
            ConvBlock(channels),
            ConvBlock(channels)
        )

        self.reconstruction = nn.Conv2d(
            channels,
            4,
            3,
            padding=1
        )

        self.pixel_shuffle = nn.PixelShuffle(2)

        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    def forward(self, x):

        base = F.interpolate(
            x,
            scale_factor=2,
            mode="bicubic",
            align_corners=False
        )

        spatial = self.input_conv(x)

        spatial = self.spatial_blocks(
            spatial
        )

        if self.use_frequency:

            frequency = self.frequency(x)

            features = torch.cat(
                [spatial, frequency],
                dim=1
            )

            features = self.fusion(
                features
            )

        else:

            features = spatial

        if self.use_attention:

            features = self.attention(
                features
            )

        features = self.refinement(
            features
        )

        residual = self.reconstruction(
            features
        )

        residual = self.pixel_shuffle(
            residual
        )

        output = base + (
            self.residual_scale * residual
        )

        return output