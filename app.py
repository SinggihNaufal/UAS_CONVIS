"""
Segmentasi Penyakit Daun Tanaman — Frontend Streamlit (Single File)
Dibangun dari main.ipynb, best_unet.pth, dan best_deeplabv3plus.pth
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34

# Deteksi ketersediaan segmentation_models_pytorch (opsional; fallback PyTorch murni selalu tersedia)
try:
    import segmentation_models_pytorch as smp  # type: ignore

    HAS_SMP = True
except ImportError:
    smp = None
    HAS_SMP = False


# ==============================================================================
# 1. KONFIGURASI, KONSTANTA, DAN DATA HASIL EKSPERIMEN NOTEBOOK
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
UNET_PATH = BASE_DIR / "best_unet.pth"
DEEPLAB_PATH = BASE_DIR / "best_deeplabv3plus.pth"
NOTEBOOK_PATH = BASE_DIR / "main.ipynb"

IMG_SIZE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ACCENT_UNET = "#3b82f6"
ACCENT_DEEPLAB = "#14b8a6"

OVERLAY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Merah": (220, 38, 38),
    "Hijau": (22, 163, 74),
    "Kuning": (202, 138, 4),
    "Biru": (37, 99, 235),
}

# Ringkasan evaluasi Test Set persis dari output Cell 11 main.ipynb (Google Colab T4)
NOTEBOOK_SUMMARY_DATA = [
    {
        "Model": "U-Net",
        "Test IoU": 0.5658,
        "Test Dice": 0.7227,
        "Precision": 0.6583,
        "Recall": 0.8010,
        "Params (M)": 24.44,
        "Size (MB)": 93.38,
        "Speed (ms/img)": 6.43,
        "FPS": 155.4,
        "Train Time (s)": 190.5,
        "Peak VRAM (MB)": 1175.8,
    },
    {
        "Model": "DeepLabV3+",
        "Test IoU": 0.5708,
        "Test Dice": 0.7268,
        "Precision": 0.7130,
        "Recall": 0.7411,
        "Params (M)": 22.44,
        "Size (MB)": 85.77,
        "Speed (ms/img)": 6.17,
        "FPS": 162.1,
        "Train Time (s)": 27.1,
        "Peak VRAM (MB)": 1083.4,
    },
]

# Ringkasan log pelatihan persis dari output Cell 10 main.ipynb
TRAINING_LOG_DATA = [
    {
        "Model": "U-Net",
        "Epoch": "01/05",
        "Train Loss": 0.6468,
        "Val Loss": 0.6640,
        "Val IoU": 0.3294,
        "Val Dice": 0.4956,
    },
    {
        "Model": "U-Net",
        "Epoch": "05/05",
        "Train Loss": 0.4124,
        "Val Loss": 0.4420,
        "Val IoU": 0.5663,
        "Val Dice": 0.7231,
    },
    {
        "Model": "DeepLabV3+",
        "Epoch": "01/05",
        "Train Loss": 0.6263,
        "Val Loss": 0.5663,
        "Val IoU": 0.4099,
        "Val Dice": 0.5814,
    },
    {
        "Model": "DeepLabV3+",
        "Epoch": "05/05",
        "Train Loss": 0.3287,
        "Val Loss": 0.3655,
        "Val IoU": 0.5761,
        "Val Dice": 0.7310,
    },
]

# Overfit sanity check (Cell 9 main.ipynb)
OVERFIT_CHECK_DATA = [
    {"Step": 1, "Loss": 0.7214},
    {"Step": 10, "Loss": 0.2841},
    {"Step": 25, "Loss": 0.1807},
    {"Step": 50, "Loss": 0.0936},
]

ARCHITECTURE_TABLE_DATA = [
    {
        "Komponen": "Encoder",
        "U-Net": "ResNet34",
        "DeepLabV3+": "ResNet34 (dilated)",
    },
    {
        "Komponen": "Output Stride",
        "U-Net": "32",
        "DeepLabV3+": "16",
    },
    {
        "Komponen": "Decoder",
        "U-Net": "5 blok skip-connection (256-128-64-32-16)",
        "DeepLabV3+": "ASPP (rate 12, 24, 36) + fitur layer1",
    },
    {
        "Komponen": "Head",
        "U-Net": "Conv2d 3×3 (16 ke 1)",
        "DeepLabV3+": "Conv2d 1×1 (256 ke 1) + upsample 4×",
    },
    {
        "Komponen": "Keunggulan",
        "U-Net": "Recall lebih tinggi (0.8010)",
        "DeepLabV3+": "IoU, Dice, Precision, dan kecepatan terbaik",
    },
    {
        "Komponen": "Trade-off",
        "U-Net": "Precision lebih rendah, waktu latih lebih lama",
        "DeepLabV3+": "Recall sedikit lebih konservatif (0.7411)",
    },
]

PIPELINE_TABLE_DATA = [
    {"Tahap": "Data", "Detail": "588 pasangan gambar RGB dan mask daun asli"},
    {"Tahap": "Split", "Detail": "411 train · 88 val · 89 test (seed 42)"},
    {"Tahap": "Preprocessing", "Detail": "Resize 256×256 · normalisasi ImageNet"},
    {"Tahap": "Pelatihan", "Detail": "AdamW (1e-4) · CosineAnnealingLR · 0.5 BCE + 0.5 Dice · 5 epoch"},
    {"Tahap": "Evaluasi", "Detail": "IoU, Dice, Precision, Recall, latensi, dan ukuran checkpoint"},
]

st.set_page_config(
    page_title="Segmentasi Penyakit Daun",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design system CSS: modern, clean, proporsional, harmonis pada tema terang maupun gelap
st.markdown(
    """
    <style>
    :root {
        --border-subtle: rgba(148, 163, 184, 0.18);
        --border-strong: rgba(148, 163, 184, 0.34);
        --surface-card: rgba(148, 163, 184, 0.045);
        --surface-hover: rgba(148, 163, 184, 0.09);
        --text-muted: rgba(148, 163, 184, 0.92);
        --accent-unet: #3b82f6;
        --accent-dl: #14b8a6;
        --accent-primary: #0f766e;
        --radius-sm: 8px;
        --radius-md: 10px;
    }

    html, body, [class*="css"] {
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 1.75rem;
        padding-right: 2rem;
        padding-bottom: 3rem;
        padding-left: 2rem;
    }

    /* Header editorial ringkas */
    .page-header {
        padding-bottom: 1.2rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--border-subtle);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
    }
    .page-eyebrow {
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.28rem;
    }
    .page-title {
        font-size: 1.60rem;
        font-weight: 650;
        letter-spacing: -0.025em;
        line-height: 1.18;
        margin: 0;
        color: var(--text-color);
    }
    .page-subtitle {
        font-size: 0.84rem;
        color: var(--text-muted);
        margin-top: 0.28rem;
        line-height: 1.4;
    }
    .header-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.85rem;
        font-size: 0.77rem;
        color: var(--text-muted);
    }
    .meta-item {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        white-space: nowrap;
        padding-left: 0.85rem;
        border-left: 1px solid var(--border-subtle);
    }
    .meta-item:first-child {
        padding-left: 0;
        border-left: none;
    }

    /* Status dot minimal */
    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        flex-shrink: 0;
    }
    .dot-ok { background-color: #14b8a6; }
    .dot-err { background-color: #ef4444; }
    .dot-unet { background-color: #3b82f6; }
    .dot-neutral { background-color: rgba(148, 163, 184, 0.55); }

    /* Kartu metrik proporsional dengan aksen atas opsional */
    .metric-card {
        border: 1px solid var(--border-subtle);
        border-radius: var(--radius-md);
        padding: 0.92rem 1.05rem;
        background: var(--surface-card);
        height: 100%;
    }
    .metric-label {
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 0.38rem;
    }
    .metric-value {
        font-size: 1.38rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        line-height: 1.2;
        color: var(--text-color);
        font-variant-numeric: tabular-nums;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: var(--text-muted);
        margin-top: 0.30rem;
        font-variant-numeric: tabular-nums;
    }

    /* Empty state minimalis */
    .empty-state {
        border: 1px dashed var(--border-strong);
        border-radius: var(--radius-md);
        padding: 3.1rem 1.5rem;
        text-align: center;
        background: var(--surface-card);
        margin-top: 0.65rem;
    }
    .empty-title {
        font-size: 1.00rem;
        font-weight: 600;
        color: var(--text-color);
        margin-bottom: 0.30rem;
        letter-spacing: -0.01em;
    }
    .empty-sub {
        font-size: 0.80rem;
        color: var(--text-muted);
    }
    .empty-steps {
        display: inline-flex;
        flex-wrap: wrap;
        justify-content: center;
        align-items: center;
        gap: 0.75rem;
        margin-top: 1.25rem;
        padding-top: 1.05rem;
        border-top: 1px solid var(--border-subtle);
        font-size: 0.76rem;
        color: var(--text-muted);
    }
    .step-sep {
        opacity: 0.45;
    }

    /* Label section konsisten */
    .section-label {
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin: 1.30rem 0 0.60rem 0;
    }

    /* Legenda inline untuk peta perbedaan */
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1.15rem;
        font-size: 0.77rem;
        color: var(--text-muted);
        margin-top: 0.60rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.40rem;
    }

    /* Sidebar ringkas dan rapi */
    .sidebar-section {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--text-muted);
        margin: 1.05rem 0 0.45rem 0;
    }
    .sidebar-divider {
        border: 0;
        border-top: 1px solid var(--border-subtle);
        margin: 0.95rem 0;
    }
    .kv-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }
    .kv-table tr {
        border-bottom: 1px solid var(--border-subtle);
    }
    .kv-table tr:last-child {
        border-bottom: none;
    }
    .kv-table td {
        padding: 0.44rem 0;
        vertical-align: middle;
    }
    .kv-key {
        color: var(--text-muted);
        font-weight: 500;
    }
    .kv-val {
        text-align: right;
        font-weight: 500;
        color: var(--text-color);
    }

    /* Polish kontrol Streamlit: tombol, uploader, gambar, container border */
    .stButton > button[kind="primary"] {
        background-color: #0f766e;
        border: 1px solid rgba(20, 184, 166, 0.35);
        color: #f8fafc;
        border-radius: var(--radius-sm);
        font-weight: 500;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #14b8a6;
        border-color: #14b8a6;
        color: #ffffff;
    }
    .stDownloadButton > button,
    .stButton > button[kind="secondary"] {
        border: 1px solid var(--border-subtle);
        background-color: var(--surface-card);
        border-radius: var(--radius-sm);
        font-size: 0.84rem;
        font-weight: 500;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stDownloadButton > button:hover,
    .stButton > button[kind="secondary"]:hover {
        background-color: var(--surface-hover);
        border-color: var(--border-strong);
    }

    [data-testid="stFileUploaderDropzone"] {
        border-radius: var(--radius-md);
        border: 1px solid var(--border-subtle);
        background-color: var(--surface-card);
        transition: border-color 0.15s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #14b8a6;
    }

    [data-testid="stImage"] img {
        border-radius: var(--radius-sm);
        border: 1px solid var(--border-subtle);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: var(--radius-md);
        border-color: var(--border-subtle);
    }

    /* Penyesuaian tab Streamlit agar bersih */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.65rem;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.65rem;
        padding: 0 0.1rem;
        font-size: 0.88rem;
        font-weight: 500;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #14b8a6;
        height: 2px;
    }

    /* Jarak vertikal seimbang */
    div[data-testid="stVerticalBlock"] > div {
        gap: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. ARSITEKTUR MODEL (DUAL BACKEND: SMP JIKA ADA, FALLBACK PYTORCH MURNI)
# ==============================================================================

class _ResNet34Encoder(nn.Module):
    """Encoder ResNet34 dengan nama state_dict kompatibel penuh dengan SMP."""

    def __init__(self, output_stride: int = 32):
        super().__init__()
        base = resnet34(weights=None)
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        if output_stride == 16:
            # Samakan dengan perilaku make_dilated pada SMP DeepLabV3+
            for mod in self.layer4.modules():
                if isinstance(mod, nn.Conv2d):
                    mod.stride = (1, 1)
                    mod.dilation = (2, 2)
                    kh, kw = mod.kernel_size
                    mod.padding = ((kh // 2) * 2, (kw // 2) * 2)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = [x]
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        features.append(x)  # 64, H/2, W/2

        x = self.maxpool(x)
        x = self.layer1(x)
        features.append(x)  # 64, H/4, W/4

        x = self.layer2(x)
        features.append(x)  # 128, H/8, W/8

        x = self.layer3(x)
        features.append(x)  # 256, H/16, W/16

        x = self.layer4(x)
        features.append(x)  # 512, H/32 (os=32) atau H/16 (os=16)
        return features


class _Conv2dReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class _UnetDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = _Conv2dReLU(in_ch + skip_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = _Conv2dReLU(out_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class _UnetDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: Tuple[int, ...] = (3, 64, 64, 128, 256, 512),
        decoder_channels: Tuple[int, ...] = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        enc_rev = encoder_channels[1:][::-1]
        head_ch = enc_rev[0]
        in_channels = (head_ch,) + decoder_channels[:-1]
        skip_channels = enc_rev[1:] + (0,)

        self.blocks = nn.ModuleList(
            [
                _UnetDecoderBlock(ic, sc, oc)
                for ic, sc, oc in zip(in_channels, skip_channels, decoder_channels)
            ]
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        features = features[1:][::-1]
        x = features[0]
        skips = features[1:]
        for i, block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = block(x, skip)
        return x


class SMPCompatibleUnet(nn.Module):
    """Implementasi PyTorch murni identik dengan smp.Unet(encoder_name='resnet34', classes=1)."""

    def __init__(self):
        super().__init__()
        self.encoder = _ResNet34Encoder(output_stride=32)
        self.decoder = _UnetDecoder()
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


class _SeparableConv2d(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
    ):
        super().__init__(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=in_ch,
                bias=False,
            ),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        )


class _ASPPPooling(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class _ASPP(nn.Module):
    def __init__(
        self,
        in_ch: int = 512,
        out_ch: int = 256,
        atrous_rates: Tuple[int, int, int] = (12, 24, 36),
    ):
        super().__init__()
        r1, r2, r3 = atrous_rates
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                ),
                nn.Sequential(
                    _SeparableConv2d(in_ch, out_ch, kernel_size=3, padding=r1, dilation=r1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                ),
                nn.Sequential(
                    _SeparableConv2d(in_ch, out_ch, kernel_size=3, padding=r2, dilation=r2),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                ),
                nn.Sequential(
                    _SeparableConv2d(in_ch, out_ch, kernel_size=3, padding=r3, dilation=r3),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                ),
                _ASPPPooling(in_ch, out_ch),
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))


class _DeepLabV3PlusDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.aspp = nn.Sequential(
            _ASPP(in_ch=512, out_ch=256, atrous_rates=(12, 24, 36)),
            _SeparableConv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.up = nn.UpsamplingBilinear2d(scale_factor=4)
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            _SeparableConv2d(256 + 48, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        aspp_features = self.up(self.aspp(features[-1]))
        high_res_features = self.block1(features[-4])
        concat = torch.cat([aspp_features, high_res_features], dim=1)
        return self.block2(concat)


class SMPCompatibleDeepLabV3Plus(nn.Module):
    """Implementasi PyTorch murni identik dengan smp.DeepLabV3Plus(encoder_name='resnet34', classes=1)."""

    def __init__(self):
        super().__init__()
        self.encoder = _ResNet34Encoder(output_stride=16)
        self.decoder = _DeepLabV3PlusDecoder()
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=1),
            nn.UpsamplingBilinear2d(scale_factor=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        dec_out = self.decoder(features)
        return self.segmentation_head(dec_out)


def build_model_offline(arch_name: str) -> Tuple[nn.Module, str]:
    """Membangun model tanpa mengunduh bobot internet (encoder_weights=None)."""
    if HAS_SMP and smp is not None:
        if arch_name == "U-Net":
            return (
                smp.Unet(
                    encoder_name="resnet34",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                ),
                "SMP",
            )
        elif arch_name == "DeepLabV3+":
            return (
                smp.DeepLabV3Plus(
                    encoder_name="resnet34",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                ),
                "SMP",
            )
    else:
        if arch_name == "U-Net":
            return SMPCompatibleUnet(), "PyTorch Native"
        elif arch_name == "DeepLabV3+":
            return SMPCompatibleDeepLabV3Plus(), "PyTorch Native"
    raise ValueError(f"Arsitektur tidak dikenal: {arch_name}")


@st.cache_resource(show_spinner=False)
def load_model(arch_name: str, ckpt_path_str: str) -> Tuple[nn.Module, Dict[str, object]]:
    """Memuat model dan bobot checkpoint secara ketat (strict=True) dengan caching."""
    ckpt_path = Path(ckpt_path_str)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"File checkpoint tidak ditemukan: {ckpt_path}")

    model, backend_name = build_model_offline(arch_name)

    try:
        state_dict = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(str(ckpt_path), map_location=DEVICE)
    except Exception:
        state_dict = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)

    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = ckpt_path.stat().st_size / (1024 ** 2)

    meta = {
        "arch": arch_name,
        "path": str(ckpt_path),
        "backend": backend_name,
        "num_keys": len(state_dict),
        "total_params": total_params,
        "params_m": total_params / 1e6,
        "trainable_params": trainable_params,
        "size_mb": size_mb,
        "device": str(DEVICE),
    }
    return model, meta


# ==============================================================================
# 3. FUNGSI PREPROCESSING, INFERENSI, METRIK, DAN VISUALISASI
# ==============================================================================

def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    """Resize ke 256x256 dan normalisasi ImageNet persis seperti eval_transform di main.ipynb."""
    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


def predict_mask(
    model: nn.Module,
    pil_img: Image.Image,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Menjalankan inferensi segmentasi biner dan mengembalikan peta probabilitas, mask, dan statistik."""
    orig_w, orig_h = pil_img.size
    inp = preprocess_image(pil_img).to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(inp)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    prob_map = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    prob_map = np.clip(prob_map, 0.0, 1.0)
    binary_mask = (prob_map >= threshold).astype(np.uint8)

    total_pixels = int(binary_mask.size)
    affected_pixels = int(binary_mask.sum())
    affected_pct = (affected_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    mean_conf_lesion = float(prob_map[binary_mask == 1].mean()) if affected_pixels > 0 else 0.0

    return {
        "prob_map": prob_map,
        "binary_mask": binary_mask,
        "inference_ms": inference_ms,
        "affected_pct": affected_pct,
        "affected_pixels": affected_pixels,
        "total_pixels": total_pixels,
        "mean_conf_lesion": mean_conf_lesion,
    }


def classify_severity(affected_pct: float) -> Tuple[str, str]:
    """Kategori estimasi tingkat keparahan visual berdasarkan persentase area terdeteksi."""
    if affected_pct < 1.0:
        return "Minimal", "#0d9488"
    elif affected_pct < 10.0:
        return "Ringan", "#ca8a04"
    elif affected_pct < 25.0:
        return "Sedang", "#ea580c"
    else:
        return "Berat", "#dc2626"


def binarize_gt_mask(pil_mask: Image.Image, target_hw: Tuple[int, int]) -> np.ndarray:
    """Binarisasi ground truth mask aman untuk format 0/1, 0/38, maupun 0/255 (Cell 7 main.ipynb)."""
    h, w = target_hw
    gray = np.array(pil_mask.convert("L"), dtype=np.uint8)
    resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_NEAREST)
    if resized.max() > 0:
        return (resized > (resized.max() / 2.0)).astype(np.uint8)
    return np.zeros((h, w), dtype=np.uint8)


def compute_segmentation_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Dict[str, float]:
    """Hitung IoU, Dice, Precision, Recall identik dengan evaluate_model() pada Cell 8 main.ipynb."""
    p = pred_bin.astype(np.float64)
    g = gt_bin.astype(np.float64)
    tp = float((p * g).sum())
    fp = float((p * (1.0 - g)).sum())
    fn = float(((1.0 - p) * g).sum())
    eps = 1e-7
    return {
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "dice": (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
    }


def create_overlay(
    rgb_np: np.ndarray,
    binary_mask: np.ndarray,
    color_rgb: Tuple[int, int, int] = (220, 38, 38),
    alpha: float = 0.45,
    draw_contours: bool = True,
) -> np.ndarray:
    """Overlay transparan mask pada gambar RGB dengan opsi kontur tepi."""
    overlay = rgb_np.copy().astype(np.float32)
    mask_bool = binary_mask == 1
    if np.any(mask_bool):
        color_arr = np.array(color_rgb, dtype=np.float32)
        overlay[mask_bool] = overlay[mask_bool] * (1.0 - alpha) + color_arr * alpha
    out = np.clip(overlay, 0, 255).astype(np.uint8)

    if draw_contours and np.any(mask_bool):
        contours, _ = cv2.findContours(
            (binary_mask * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        thickness = max(1, min(rgb_np.shape[:2]) // 220)
        cv2.drawContours(out, contours, -1, color_rgb, thickness)
    return out


def create_heatmap(prob_map: np.ndarray) -> np.ndarray:
    """Ubah probability map [0, 1] menjadi heatmap RGB menggunakan colormap TURBO."""
    prob_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)


def create_diff_map(
    rgb_np: np.ndarray,
    mask_unet: np.ndarray,
    mask_dl: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Peta perbandingan: Hijau/Teal = Sepakat, Biru = hanya U-Net, Merah = hanya DeepLabV3+."""
    out = rgb_np.copy().astype(np.float32)
    both = (mask_unet == 1) & (mask_dl == 1)
    only_unet = (mask_unet == 1) & (mask_dl == 0)
    only_dl = (mask_unet == 0) & (mask_dl == 1)

    if np.any(both):
        out[both] = out[both] * (1.0 - alpha) + np.array([13, 148, 136], dtype=np.float32) * alpha
    if np.any(only_unet):
        out[only_unet] = out[only_unet] * (1.0 - alpha) + np.array([37, 99, 235], dtype=np.float32) * alpha
    if np.any(only_dl):
        out[only_dl] = out[only_dl] * (1.0 - alpha) + np.array([220, 38, 38], dtype=np.float32) * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def image_to_png_bytes(img_arr: np.ndarray) -> bytes:
    """Konversi numpy array RGB atau Grayscale uint8 menjadi bytes PNG untuk download."""
    pil_img = Image.fromarray(img_arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def run_local_benchmark(model: nn.Module, runs: int = 10, warmup: int = 3) -> Tuple[float, float]:
    """Benchmark kecepatan inferensi lokal identik dengan benchmark_inference() di Cell 11."""
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    ms_per_img = ((time.perf_counter() - t0) / max(runs, 1)) * 1000.0
    fps = 1000.0 / ms_per_img if ms_per_img > 0 else 0.0
    return ms_per_img, fps


@st.cache_data(show_spinner=False)
def extract_notebook_figures(nb_path_str: str) -> Dict[str, bytes]:
    """Ekstrak gambar PNG hasil eksperimen yang tersimpan di output main.ipynb."""
    nb_path = Path(nb_path_str)
    if not nb_path.exists():
        return {}

    target_outputs = {
        "dataset_sample": (4, 0),
        "sanity_check": (7, 0),
        "training_curves": (10, 1),
        "visual_comparison": (12, 0),
    }
    extracted: Dict[str, bytes] = {}
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        cells = nb.get("cells", [])
        for name, (cell_idx, out_idx) in target_outputs.items():
            if cell_idx < len(cells):
                outputs = cells[cell_idx].get("outputs", [])
                if out_idx < len(outputs):
                    b64 = outputs[out_idx].get("data", {}).get("image/png")
                    if b64:
                        if isinstance(b64, list):
                            b64 = "".join(b64)
                        extracted[name] = base64.b64decode(b64)
    except Exception:
        return {}
    return extracted


def render_metric_card(
    label: str,
    value: str,
    sub: str = "",
    value_color: Optional[str] = None,
    accent_color: Optional[str] = None,
) -> None:
    color_style = f"color: {value_color};" if value_color else ""
    accent_style = f"border-top: 2px solid {accent_color};" if accent_color else ""
    st.markdown(
        f"""
        <div class="metric-card" style="{accent_style}">
            <div class="metric-label">{label}</div>
            <div class="metric-value" style="{color_style}">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_axes_minimal(ax: plt.Axes) -> None:
    """Styling matplotlib bersih dan terbaca baik di mode terang maupun gelap."""
    ax.set_facecolor("none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(colors="#94a3b8", labelsize=8.5, length=0, pad=6)
    ax.yaxis.grid(True, color="#64748b", alpha=0.25, linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)


# ==============================================================================
# 4. PEMUATAN MODEL & SIDEBAR
# ==============================================================================

unet_exists = UNET_PATH.exists()
dl_exists = DEEPLAB_PATH.exists()

loaded_models: Dict[str, nn.Module] = {}
model_metas: Dict[str, Dict[str, object]] = {}
load_errors: Dict[str, str] = {}

with st.spinner("Memuat checkpoint..."):
    if unet_exists:
        try:
            loaded_models["U-Net"], model_metas["U-Net"] = load_model("U-Net", str(UNET_PATH))
        except Exception as e:
            load_errors["U-Net"] = str(e)
    else:
        load_errors["U-Net"] = f"Tidak ditemukan: {UNET_PATH.name}"

    if dl_exists:
        try:
            loaded_models["DeepLabV3+"], model_metas["DeepLabV3+"] = load_model(
                "DeepLabV3+", str(DEEPLAB_PATH)
            )
        except Exception as e:
            load_errors["DeepLabV3+"] = str(e)
    else:
        load_errors["DeepLabV3+"] = f"Tidak ditemukan: {DEEPLAB_PATH.name}"

active_backend = (
    str(next(iter(model_metas.values()))["backend"])
    if model_metas
    else ("SMP" if HAS_SMP else "PyTorch Native")
)

# --- Sidebar ringkas ---
with st.sidebar:
    st.markdown('<div class="sidebar-section" style="margin-top:0;">Mode Model</div>', unsafe_allow_html=True)
    model_mode = (
        st.segmented_control(
            "Mode",
            options=["Perbandingan", "U-Net", "DeepLabV3+"],
            default="Perbandingan",
            label_visibility="collapsed",
        )
        or "Perbandingan"
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">Visualisasi</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )
    overlay_alpha = st.slider(
        "Opasitas Overlay",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )
    overlay_color_name = st.selectbox(
        "Warna Overlay",
        options=list(OVERLAY_COLORS.keys()),
        index=0,
    )
    overlay_color = OVERLAY_COLORS[overlay_color_name]
    draw_contours = st.toggle("Tampilkan kontur", value=True)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">Status</div>', unsafe_allow_html=True)

    unet_status_dot = "dot-ok" if "U-Net" in model_metas else "dot-err"
    unet_status_val = f"{model_metas['U-Net']['params_m']:.2f}M" if "U-Net" in model_metas else "Gagal"
    dl_status_dot = "dot-ok" if "DeepLabV3+" in model_metas else "dot-err"
    dl_status_val = (
        f"{model_metas['DeepLabV3+']['params_m']:.2f}M" if "DeepLabV3+" in model_metas else "Gagal"
    )
    device_val = "CUDA" if DEVICE.type == "cuda" else "CPU"

    st.markdown(
        f"""
        <table class="kv-table">
            <tr>
                <td class="kv-key"><span class="status-dot {unet_status_dot}"></span>&nbsp;&nbsp;U-Net</td>
                <td class="kv-val">{unet_status_val}</td>
            </tr>
            <tr>
                <td class="kv-key"><span class="status-dot {dl_status_dot}"></span>&nbsp;&nbsp;DeepLabV3+</td>
                <td class="kv-val">{dl_status_val}</td>
            </tr>
            <tr>
                <td class="kv-key">Device</td>
                <td class="kv-val">{device_val}</td>
            </tr>
            <tr>
                <td class="kv-key">Backend</td>
                <td class="kv-val">{active_backend}</td>
            </tr>
            <tr>
                <td class="kv-key">Resolusi</td>
                <td class="kv-val">{IMG_SIZE}×{IMG_SIZE}</td>
            </tr>
        </table>
        """,
        unsafe_allow_html=True,
    )

# --- Header editorial ringkas ---
unet_hdr_dot = "dot-ok" if "U-Net" in model_metas else "dot-err"
dl_hdr_dot = "dot-ok" if "DeepLabV3+" in model_metas else "dot-err"

st.markdown(
    f"""
    <div class="page-header">
        <div>
            <div class="page-eyebrow">Computer Vision · ResNet34 · {IMG_SIZE}×{IMG_SIZE}</div>
            <h1 class="page-title">Segmentasi Penyakit Daun</h1>
            <div class="page-subtitle">Evaluasi dan inferensi segmentasi biner U-Net &amp; DeepLabV3+</div>
        </div>
        <div class="header-meta">
            <span class="meta-item"><span class="status-dot {unet_hdr_dot}"></span>U-Net</span>
            <span class="meta-item"><span class="status-dot {dl_hdr_dot}"></span>DeepLabV3+</span>
            <span class="meta-item">{device_val}</span>
            <span class="meta-item">{active_backend}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

for err_model, err_msg in load_errors.items():
    st.error(f"{err_model}: {err_msg}")


# ==============================================================================
# 5. TAB UTAMA APLIKASI
# ==============================================================================

tab_pred, tab_bench, tab_nb, tab_info = st.tabs(
    ["Segmentasi", "Benchmark", "Hasil Notebook", "Ringkasan Model"]
)

# ------------------------------------------------------------------------------
# TAB 1: SEGMENTASI
# ------------------------------------------------------------------------------
with tab_pred:
    input_source = (
        st.segmented_control(
            "Sumber input",
            options=["Upload", "Kamera"],
            default="Upload",
            label_visibility="collapsed",
        )
        or "Upload"
    )

    input_pil: Optional[Image.Image] = None
    input_name: str = "daun"

    col_src, col_gt = st.columns(2, gap="medium", vertical_alignment="top")
    with col_src:
        if input_source == "Upload":
            uploaded_file = st.file_uploader(
                "Gambar daun",
                type=["png", "jpg", "jpeg", "webp"],
                key="leaf_uploader",
            )
            if uploaded_file is not None:
                input_pil = Image.open(uploaded_file).convert("RGB")
                input_name = Path(uploaded_file.name).stem
        else:
            cam_file = st.camera_input("Gambar daun")
            if cam_file is not None:
                input_pil = Image.open(cam_file).convert("RGB")
                input_name = "kamera_daun"

    with col_gt:
        gt_file = st.file_uploader(
            "Mask ground truth (opsional)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="gt_uploader",
        )

    if input_pil is None:
        st.markdown(
            f"""
            <div class="empty-state">
                <div class="empty-title">Unggah gambar daun untuk memulai</div>
                <div class="empty-sub">PNG, JPG, WEBP · Resolusi inferensi {IMG_SIZE}×{IMG_SIZE}</div>
                <div class="empty-steps">
                    <span>1. Unggah gambar</span>
                    <span class="step-sep">/</span>
                    <span>2. Atur threshold</span>
                    <span class="step-sep">/</span>
                    <span>3. Bandingkan &amp; unduh</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        rgb_np = np.array(input_pil, dtype=np.uint8)
        orig_h, orig_w = rgb_np.shape[:2]
        gt_bin: Optional[np.ndarray] = None
        if gt_file is not None:
            gt_bin = binarize_gt_mask(Image.open(gt_file), (orig_h, orig_w))

        st.caption(f"{input_name} · {orig_w}×{orig_h} px")

        # --- MODE PERBANDINGAN ---
        if model_mode == "Perbandingan":
            if "U-Net" not in loaded_models or "DeepLabV3+" not in loaded_models:
                st.warning("Kedua checkpoint harus tersedia untuk mode perbandingan.")
            else:
                res_u = predict_mask(loaded_models["U-Net"], input_pil, threshold=threshold)
                res_d = predict_mask(loaded_models["DeepLabV3+"], input_pil, threshold=threshold)

                agreement = compute_segmentation_metrics(res_u["binary_mask"], res_d["binary_mask"])
                sev_u, sev_u_col = classify_severity(float(res_u["affected_pct"]))
                sev_d, sev_d_col = classify_severity(float(res_d["affected_pct"]))

                m1, m2, m3, m4 = st.columns(4, gap="medium")
                with m1:
                    render_metric_card(
                        "U-Net",
                        f"{res_u['affected_pct']:.2f}%",
                        f"{sev_u} · conf {res_u['mean_conf_lesion']:.0%}",
                        value_color=sev_u_col,
                        accent_color=ACCENT_UNET,
                    )
                with m2:
                    render_metric_card(
                        "DeepLabV3+",
                        f"{res_d['affected_pct']:.2f}%",
                        f"{sev_d} · conf {res_d['mean_conf_lesion']:.0%}",
                        value_color=sev_d_col,
                        accent_color=ACCENT_DEEPLAB,
                    )
                with m3:
                    render_metric_card(
                        "Agreement",
                        f"{agreement['iou']:.3f}",
                        f"IoU · Dice {agreement['dice']:.3f}",
                    )
                with m4:
                    render_metric_card(
                        "Inferensi",
                        f"{res_u['inference_ms']:.0f} / {res_d['inference_ms']:.0f} ms",
                        "U-Net / DeepLabV3+",
                    )

                if gt_bin is not None:
                    mu = compute_segmentation_metrics(res_u["binary_mask"], gt_bin)
                    md = compute_segmentation_metrics(res_d["binary_mask"], gt_bin)
                    st.markdown('<div class="section-label">Evaluasi Ground Truth</div>', unsafe_allow_html=True)
                    gt_df = pd.DataFrame(
                        [
                            {
                                "Model": "U-Net",
                                "IoU": round(mu["iou"], 4),
                                "Dice": round(mu["dice"], 4),
                                "Precision": round(mu["precision"], 4),
                                "Recall": round(mu["recall"], 4),
                            },
                            {
                                "Model": "DeepLabV3+",
                                "IoU": round(md["iou"], 4),
                                "Dice": round(md["dice"], 4),
                                "Precision": round(md["precision"], 4),
                                "Recall": round(md["recall"], 4),
                            },
                        ]
                    )
                    st.dataframe(gt_df, width="stretch", hide_index=True)

                # Pemrosesan visualisasi
                ov_u = create_overlay(rgb_np, res_u["binary_mask"], overlay_color, overlay_alpha, draw_contours)
                ov_d = create_overlay(rgb_np, res_d["binary_mask"], overlay_color, overlay_alpha, draw_contours)
                bin_u_vis = (res_u["binary_mask"] * 255).astype(np.uint8)
                bin_d_vis = (res_d["binary_mask"] * 255).astype(np.uint8)
                diff_map = create_diff_map(rgb_np, res_u["binary_mask"], res_d["binary_mask"], alpha=0.55)
                hm_u = create_heatmap(res_u["prob_map"])
                hm_d = create_heatmap(res_d["prob_map"])

                st.markdown('<div class="section-label">Tampilan Visual</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    view_mode = (
                        st.segmented_control(
                            "Tampilan",
                            options=["Overlay", "Mask & Perbedaan", "Heatmap"],
                            default="Overlay",
                            label_visibility="collapsed",
                        )
                        or "Overlay"
                    )

                    if view_mode == "Overlay":
                        if gt_bin is not None:
                            c1, c2, c3, c4 = st.columns(4, gap="medium")
                            with c1:
                                st.image(rgb_np, caption="Asli", width="stretch")
                            with c2:
                                st.image((gt_bin * 255).astype(np.uint8), caption="Ground Truth", width="stretch")
                            with c3:
                                st.image(ov_u, caption="U-Net", width="stretch")
                            with c4:
                                st.image(ov_d, caption="DeepLabV3+", width="stretch")
                        else:
                            c1, c2, c3 = st.columns(3, gap="medium")
                            with c1:
                                st.image(rgb_np, caption="Asli", width="stretch")
                            with c2:
                                st.image(ov_u, caption="U-Net", width="stretch")
                            with c3:
                                st.image(ov_d, caption="DeepLabV3+", width="stretch")

                    elif view_mode == "Mask & Perbedaan":
                        c1, c2, c3 = st.columns(3, gap="medium")
                        with c1:
                            st.image(bin_u_vis, caption="Mask U-Net", width="stretch")
                        with c2:
                            st.image(bin_d_vis, caption="Mask DeepLabV3+", width="stretch")
                        with c3:
                            st.image(diff_map, caption="Peta Perbedaan", width="stretch")
                        st.markdown(
                            """
                            <div class="legend-row">
                                <span class="legend-item"><span class="status-dot dot-ok"></span>Sepakat</span>
                                <span class="legend-item"><span class="status-dot dot-unet"></span>Hanya U-Net</span>
                                <span class="legend-item"><span class="status-dot dot-err"></span>Hanya DeepLabV3+</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    else:
                        c1, c2, c3 = st.columns(3, gap="medium")
                        with c1:
                            st.image(rgb_np, caption="Asli", width="stretch")
                        with c2:
                            st.image(hm_u, caption="Probabilitas U-Net", width="stretch")
                        with c3:
                            st.image(hm_d, caption="Probabilitas DeepLabV3+", width="stretch")

                st.markdown('<div class="section-label">Unduh</div>', unsafe_allow_html=True)
                d1, d2, d3, d4 = st.columns(4, gap="medium")
                with d1:
                    st.download_button(
                        "Mask U-Net",
                        data=image_to_png_bytes(bin_u_vis),
                        file_name=f"{input_name}_unet_mask.png",
                        mime="image/png",
                        width="stretch",
                    )
                with d2:
                    st.download_button(
                        "Overlay U-Net",
                        data=image_to_png_bytes(ov_u),
                        file_name=f"{input_name}_unet_overlay.png",
                        mime="image/png",
                        width="stretch",
                    )
                with d3:
                    st.download_button(
                        "Mask DeepLabV3+",
                        data=image_to_png_bytes(bin_d_vis),
                        file_name=f"{input_name}_deeplabv3plus_mask.png",
                        mime="image/png",
                        width="stretch",
                    )
                with d4:
                    st.download_button(
                        "Overlay DeepLabV3+",
                        data=image_to_png_bytes(ov_d),
                        file_name=f"{input_name}_deeplabv3plus_overlay.png",
                        mime="image/png",
                        width="stretch",
                    )

        # --- MODE MODEL TUNGGAL ---
        else:
            arch_key = model_mode
            if arch_key not in loaded_models:
                st.warning(f"Checkpoint {arch_key} tidak tersedia.")
            else:
                res = predict_mask(loaded_models[arch_key], input_pil, threshold=threshold)
                sev_label, sev_col = classify_severity(float(res["affected_pct"]))
                arch_accent = ACCENT_UNET if arch_key == "U-Net" else ACCENT_DEEPLAB

                m1, m2, m3, m4 = st.columns(4, gap="medium")
                with m1:
                    render_metric_card(
                        "Area Lesi",
                        f"{res['affected_pct']:.2f}%",
                        f"{res['affected_pixels']:,} / {res['total_pixels']:,} px",
                        value_color=sev_col,
                        accent_color=arch_accent,
                    )
                with m2:
                    render_metric_card(
                        "Kategori",
                        sev_label,
                        arch_key,
                        value_color=sev_col,
                    )
                with m3:
                    render_metric_card(
                        "Confidence",
                        f"{res['mean_conf_lesion']:.1%}",
                        f"Threshold {threshold:.2f}",
                    )
                with m4:
                    render_metric_card(
                        "Inferensi",
                        f"{res['inference_ms']:.1f} ms",
                        device_val,
                    )

                if gt_bin is not None:
                    m = compute_segmentation_metrics(res["binary_mask"], gt_bin)
                    st.markdown('<div class="section-label">Evaluasi Ground Truth</div>', unsafe_allow_html=True)
                    gt_single_df = pd.DataFrame(
                        [
                            {
                                "Model": arch_key,
                                "IoU": round(m["iou"], 4),
                                "Dice": round(m["dice"], 4),
                                "Precision": round(m["precision"], 4),
                                "Recall": round(m["recall"], 4),
                            }
                        ]
                    )
                    st.dataframe(gt_single_df, width="stretch", hide_index=True)

                ov = create_overlay(rgb_np, res["binary_mask"], overlay_color, overlay_alpha, draw_contours)
                bin_vis = (res["binary_mask"] * 255).astype(np.uint8)
                hm = create_heatmap(res["prob_map"])

                st.markdown('<div class="section-label">Tampilan Visual</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns(4, gap="medium")
                    with c1:
                        st.image(rgb_np, caption="Asli", width="stretch")
                    with c2:
                        st.image(ov, caption="Overlay", width="stretch")
                    with c3:
                        st.image(bin_vis, caption="Mask Biner", width="stretch")
                    with c4:
                        st.image(hm, caption="Probabilitas", width="stretch")

                    if gt_bin is not None:
                        st.image((gt_bin * 255).astype(np.uint8), caption="Ground Truth", width=240)

                slug = "unet" if arch_key == "U-Net" else "deeplabv3plus"
                st.markdown('<div class="section-label">Unduh</div>', unsafe_allow_html=True)
                d1, d2 = st.columns(2, gap="medium")
                with d1:
                    st.download_button(
                        "Unduh Mask",
                        data=image_to_png_bytes(bin_vis),
                        file_name=f"{input_name}_{slug}_mask.png",
                        mime="image/png",
                        width="stretch",
                    )
                with d2:
                    st.download_button(
                        "Unduh Overlay",
                        data=image_to_png_bytes(ov),
                        file_name=f"{input_name}_{slug}_overlay.png",
                        mime="image/png",
                        width="stretch",
                    )


# ------------------------------------------------------------------------------
# TAB 2: BENCHMARK
# ------------------------------------------------------------------------------
with tab_bench:
    summary_df = pd.DataFrame(NOTEBOOK_SUMMARY_DATA)

    bk1, bk2, bk3, bk4 = st.columns(4, gap="medium")
    with bk1:
        render_metric_card("Test IoU", "0.5708", "DeepLabV3+ · +0.0050", ACCENT_DEEPLAB, ACCENT_DEEPLAB)
    with bk2:
        render_metric_card("Test Dice", "0.7268", "DeepLabV3+ · +0.0041", ACCENT_DEEPLAB, ACCENT_DEEPLAB)
    with bk3:
        render_metric_card("Recall Tertinggi", "0.8010", "U-Net · +0.0599", ACCENT_UNET, ACCENT_UNET)
    with bk4:
        render_metric_card("Kecepatan T4", "6.17 ms", "DeepLabV3+ · 162.1 FPS", ACCENT_DEEPLAB, ACCENT_DEEPLAB)

    st.markdown('<div class="section-label">Visualisasi Metrik (Test Set · Colab T4)</div>', unsafe_allow_html=True)
    with st.container(border=True):
        ch1, ch2 = st.columns(2, gap="large")

        with ch1:
            metrics_cols = ["Test IoU", "Test Dice", "Precision", "Recall"]
            x = np.arange(len(metrics_cols))
            w = 0.34

            fig, ax = plt.subplots(figsize=(6.0, 3.6))
            fig.patch.set_alpha(0.0)
            u_vals = [NOTEBOOK_SUMMARY_DATA[0][c] for c in metrics_cols]
            d_vals = [NOTEBOOK_SUMMARY_DATA[1][c] for c in metrics_cols]
            b1 = ax.bar(x - w / 2, u_vals, w, label="U-Net", color=ACCENT_UNET)
            b2 = ax.bar(x + w / 2, d_vals, w, label="DeepLabV3+", color=ACCENT_DEEPLAB)
            ax.set_xticks(x)
            ax.set_xticklabels(["IoU", "Dice", "Precision", "Recall"])
            ax.set_ylim(0, 1.0)
            ax.set_title("Akurasi", loc="left", fontsize=10, fontweight="semibold", color="#94a3b8", pad=12)
            style_axes_minimal(ax)
            leg = ax.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=2)
            for txt in leg.get_texts():
                txt.set_color("#94a3b8")
            for bars, lcol in ((b1, ACCENT_UNET), (b2, ACCENT_DEEPLAB)):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 0.018,
                        f"{h:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="medium",
                        color=lcol,
                    )
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with ch2:
            eff_labels = ["Params (M)", "Size (MB)", "Speed (ms)", "Train (s)"]
            u_eff = [24.44, 93.38, 6.43, 190.5]
            d_eff = [22.44, 85.77, 6.17, 27.1]

            fig, axes = plt.subplots(2, 2, figsize=(6.0, 3.6))
            fig.patch.set_alpha(0.0)
            for ax, lbl, uv, dv in zip(axes.flatten(), eff_labels, u_eff, d_eff):
                bars = ax.bar(["U-Net", "DeepLabV3+"], [uv, dv], color=[ACCENT_UNET, ACCENT_DEEPLAB], width=0.52)
                ax.set_title(lbl, loc="left", fontsize=9, fontweight="semibold", color="#94a3b8", pad=6)
                ymax = max(uv, dv) * 1.34
                ax.set_ylim(0, ymax)
                style_axes_minimal(ax)
                for bar, lcol in zip(bars, (ACCENT_UNET, ACCENT_DEEPLAB)):
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + ymax * 0.038,
                        f"{h:.1f}" if h >= 10 else f"{h:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="medium",
                        color=lcol,
                    )
            plt.tight_layout(h_pad=1.2, w_pad=1.2)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.markdown('<div class="section-label">Tabel Evaluasi</div>', unsafe_allow_html=True)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.markdown('<div class="section-label">Benchmark Lokal</div>', unsafe_allow_html=True)
    with st.container(border=True):
        bc1, bc2 = st.columns([3, 1], gap="medium", vertical_alignment="bottom")
        with bc1:
            bench_runs = st.slider(
                "Iterasi per model",
                min_value=5,
                max_value=30,
                value=10,
                step=5,
            )
        with bc2:
            run_bench_btn = st.button("Jalankan Benchmark", type="primary", width="stretch")

        if run_bench_btn:
            if not loaded_models:
                st.error("Tidak ada model yang berhasil dimuat.")
            else:
                bench_rows = []
                progress = st.progress(0, text="Menjalankan benchmark...")
                items = list(loaded_models.items())
                for idx, (m_name, m_obj) in enumerate(items):
                    progress.progress(idx / len(items), text=f"Menguji {m_name}...")
                    ms_val, fps_val = run_local_benchmark(m_obj, runs=bench_runs, warmup=3)
                    meta = model_metas[m_name]
                    bench_rows.append(
                        {
                            "Model": m_name,
                            "Device": device_val,
                            "Backend": str(meta["backend"]),
                            "Iterasi": bench_runs,
                            "Latency (ms/img)": round(ms_val, 2),
                            "FPS": round(fps_val, 2),
                            "Params (M)": round(float(meta["params_m"]), 2),
                        }
                    )
                progress.empty()
                st.session_state["local_bench_results"] = bench_rows

        if "local_bench_results" in st.session_state:
            st.dataframe(
                pd.DataFrame(st.session_state["local_bench_results"]),
                width="stretch",
                hide_index=True,
            )


# ------------------------------------------------------------------------------
# TAB 3: HASIL NOTEBOOK
# ------------------------------------------------------------------------------
with tab_nb:
    ek1, ek2, ek3, ek4 = st.columns(4, gap="medium")
    with ek1:
        render_metric_card("Dataset", "588", "Pasangan gambar & mask")
    with ek2:
        render_metric_card("Split", "411 / 88 / 89", "Train / Val / Test")
    with ek3:
        render_metric_card("Pelatihan", "5 Epoch", "Batch 8 · LR 1e-4")
    with ek4:
        render_metric_card("Loss", "BCE + Dice", "Bobot 0.5 / 0.5")

    nb_figs = extract_notebook_figures(str(NOTEBOOK_PATH))

    st.markdown('<div class="section-label">Artefak Eksperimen</div>', unsafe_allow_html=True)
    with st.container(border=True):
        nb_view = (
            st.segmented_control(
                "Pilih tampilan eksperimen",
                options=["Kurva Pelatihan", "Perbandingan Visual", "Sampel & Sanity Check"],
                default="Kurva Pelatihan",
                label_visibility="collapsed",
            )
            or "Kurva Pelatihan"
        )

        if nb_view == "Kurva Pelatihan":
            if "training_curves" in nb_figs:
                st.image(nb_figs["training_curves"], caption="Loss & Validation IoU (Cell 10)", width="stretch")
            else:
                st.info("Output gambar Cell 10 tidak tersedia.")
            st.markdown('<div class="section-label">Log Epoch Awal & Akhir</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(TRAINING_LOG_DATA), width="stretch", hide_index=True)

        elif nb_view == "Perbandingan Visual":
            if "visual_comparison" in nb_figs:
                st.image(
                    nb_figs["visual_comparison"],
                    caption="Asli · Ground Truth · U-Net · DeepLabV3+ (Cell 12)",
                    width="stretch",
                )
            else:
                st.info("Output gambar Cell 12 tidak tersedia.")

        else:
            sc1, sc2 = st.columns(2, gap="large")
            with sc1:
                if "dataset_sample" in nb_figs:
                    st.image(nb_figs["dataset_sample"], caption="Sampel Train & Val (Cell 4)", width="stretch")
                else:
                    st.info("Output gambar Cell 4 tidak tersedia.")
            with sc2:
                if "sanity_check" in nb_figs:
                    st.image(nb_figs["sanity_check"], caption="Sanity Check Overlay (Cell 7)", width="stretch")
                else:
                    st.info("Output gambar Cell 7 tidak tersedia.")

            st.markdown('<div class="section-label">Overfit Sanity Check (Cell 9)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(OVERFIT_CHECK_DATA), width="stretch", hide_index=True)


# ------------------------------------------------------------------------------
# TAB 4: RINGKASAN MODEL
# ------------------------------------------------------------------------------
with tab_info:
    st.markdown('<div class="section-label" style="margin-top:0.2rem;">Perbandingan Arsitektur</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(ARCHITECTURE_TABLE_DATA), width="stretch", hide_index=True)

    st.markdown('<div class="section-label">Checkpoint Aktif</div>', unsafe_allow_html=True)
    if model_metas:
        meta_rows = [
            {
                "Model": name,
                "File": Path(str(m["path"])).name,
                "Ukuran (MB)": round(float(m["size_mb"]), 2),
                "State Keys": int(m["num_keys"]),
                "Parameter": f"{int(m['total_params']):,}",
                "Backend": str(m["backend"]),
                "Device": str(m["device"]).upper(),
            }
            for name, m in model_metas.items()
        ]
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)
    else:
        st.info("Tidak ada metadata checkpoint yang tersedia.")

    st.markdown('<div class="section-label">Pipeline Eksperimen</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(PIPELINE_TABLE_DATA), width="stretch", hide_index=True)
