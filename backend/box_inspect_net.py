"""BoxInspectNet: Physics-Spectral Prior Gated Multi-Task Concept-Residual CORAL Network.

Architecture (approved in GPT-6.2-Sol sign-off + CVPR 2025/2026 explainable/spectral inspirations):
  - Backbone: MobileNetV3-Small 1.0 (timm, ~1.75M params, < 7 MB ONNX, < 10 ms on Intel i5-1240P CPU)
  - Input 1 (rgb):   (B, 3, 224, 224) ImageNet-normalized RGB semantic stream
  - Input 2 (prior): (B, 4, 224, 224) Physics-Spectral Prior stream (LAB local luminance drop,
                     chroma/moisture shift, Sobel crease energy, DoG+Laplacian spectral residual)
  - Innovation 1 (UniSpector-inspired): Lightweight Prior Encoder + Gated Channel-Spatial Cross-Modal Fusion
  - Innovation 2 (CBM + CORAL): Explainable Concept-Residual Monotonic CORAL Head:
        s(x) = sum_{c=1..7} w_c * p_c(x) + r(h(x)),  with w_c >= 0 strictly non-negative!
        Provides exact, faithful algebraic severity attribution across the 7 visual defect concepts
        (wet, collapse, tear, hole, corner, open_seam, abrasion) + bounded structural extent residual.
  - Innovation 3: 7-class multi-label defect head with masked loss for tri-state (present/absent/unknown)
  - Innovation 4: FPN Spatial Defect Heatmap Head (B, 3, 28, 28) [damage, wet, collapse] for
                  two-tier light-color semi-transparent overlay fallback when segmentation misses subtle defects.

Controlled ablation switches:
  - use_prior: True (physics-spectral dual-stream fusion) vs False (RGB-only same-backbone baseline)
  - use_coral: True (Concept-Residual Monotonic CORAL head) vs False (standard 4-class softmax CE head)
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFECT_NAMES = ("wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion")
GRADE_NAMES = ("完好", "轻度", "中度", "重度")
HEATMAP_NAMES = ("damage", "wet", "collapse")


class DepthwiseSepConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PriorEncoder(nn.Module):
    """Lightweight physics-spectral prior pyramid aligned with MobileNetV3-Small strides 8/16/32."""

    def __init__(self, in_ch: int = 4, out_channels: tuple[int, int, int] = (24, 48, 96)):
        super().__init__()
        c3, c4, c5 = out_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            DepthwiseSepConv(16, 20, stride=2),  # /4 (56x56)
        )
        self.stage3 = DepthwiseSepConv(20, c3, stride=2)  # /8 (28x28)
        self.stage4 = DepthwiseSepConv(c3, c4, stride=2)  # /16 (14x14)
        self.stage5 = DepthwiseSepConv(c4, c5, stride=2)  # /32 (7x7)

    def forward(self, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(prior)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5


class GatedCrossModalFusion(nn.Module):
    """Lightweight Channel + Spatial Gated Fusion between RGB semantic features and physics priors."""

    def __init__(self, rgb_ch: int, prior_ch: int):
        super().__init__()
        self.prior_proj = nn.Sequential(
            nn.Conv2d(prior_ch, rgb_ch, 1, bias=False),
            nn.BatchNorm2d(rgb_ch),
            nn.SiLU(inplace=True),
        )
        hidden = max(16, rgb_ch // 2)
        self.channel_gate = nn.Sequential(
            nn.Linear(rgb_ch * 2, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, rgb_ch),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(rgb_ch * 2, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, f_rgb: torch.Tensor, f_prior: torch.Tensor) -> torch.Tensor:
        p = self.prior_proj(f_prior)
        cat = torch.cat([f_rgb, p], dim=1)
        g_rgb = f_rgb.mean(dim=(2, 3))
        g_p = p.mean(dim=(2, 3))
        ch_w = self.channel_gate(torch.cat([g_rgb, g_p], dim=1)).unsqueeze(-1).unsqueeze(-1)
        sp_w = self.spatial_gate(cat)
        return f_rgb + self.res_scale * (p * ch_w * sp_w)


class ConceptResidualCoralHead(nn.Module):
    """Explainable Concept-Residual Monotonic CORAL Ordinal Head (4 severity levels: 0..3).

    Decomposes the continuous latent severity score s(x) into exact, additive, faithful parts:
      s(x) = sum_{c=1..7} w_c * defect_prob_c(x)  +  residual(embed)
    where w_c = softplus(raw_w_c) >= 0 guarantees every present defect increases severity monotonically,
    and thresholds t0 < t1 < t2 are strictly ordered so P(y>=1) >= P(y>=2) >= P(y>=3) always holds.
    """

    def __init__(self, in_dim: int, num_concepts: int = 7, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.num_concepts = num_concepts
        self.raw_concept_weights = nn.Parameter(torch.full((num_concepts,), 0.6))
        self.residual_fc = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, 1, bias=False),
        )
        self.residual_scale = nn.Parameter(torch.tensor(2.2))
        self.base_threshold = nn.Parameter(torch.tensor(0.8))
        self.threshold_gaps = nn.Parameter(torch.tensor([0.95, 0.95]))

    def forward(
        self, feat: torch.Tensor, defect_probs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_pos = F.softplus(self.raw_concept_weights)  # (7,) >= 0
        concept_terms = defect_probs * w_pos.unsqueeze(0)  # (B, 7) exact additive contribution
        residual = torch.tanh(self.residual_fc(feat)) * F.softplus(self.residual_scale)  # (B, 1) bounded extent
        score = concept_terms.sum(dim=1, keepdim=True) + residual  # (B, 1)
        contrib = torch.cat([concept_terms, residual], dim=1)  # (B, 8): [7 concepts, structural_residual]

        gaps = F.softplus(self.threshold_gaps) + 0.15
        t0 = self.base_threshold.unsqueeze(0)
        thresholds = torch.cat([t0, t0 + torch.cumsum(gaps, dim=0)], dim=0)  # (3,)
        cum_logits = score - thresholds.unsqueeze(0)  # (B, 3)
        cum_probs = torch.sigmoid(cum_logits)

        p0 = 1.0 - cum_probs[:, 0:1]
        p1 = cum_probs[:, 0:1] - cum_probs[:, 1:2]
        p2 = cum_probs[:, 1:2] - cum_probs[:, 2:3]
        p3 = cum_probs[:, 2:3]
        grade_probs = torch.clamp(torch.cat([p0, p1, p2, p3], dim=1), min=1e-6, max=1.0)
        grade_probs = grade_probs / grade_probs.sum(dim=1, keepdim=True)
        return cum_logits, cum_probs, grade_probs, contrib


class BoxInspectNet(nn.Module):
    """Multi-task lightweight parcel inspection network with controlled ablation switches."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        use_prior: bool = True,
        use_coral: bool = True,
        dropout: float = 0.25,
        num_defects: int = len(DEFECT_NAMES),
    ):
        super().__init__()
        self.use_prior = use_prior
        self.use_coral = use_coral
        self.num_defects = num_defects

        self.backbone = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3, 4),
        )
        chs = self.backbone.feature_info.channels()  # [24, 48, 576]
        c3, c4, c5 = int(chs[0]), int(chs[1]), int(chs[2])

        if use_prior:
            self.prior_encoder = PriorEncoder(in_ch=4, out_channels=(24, 48, 96))
            self.fuse3 = GatedCrossModalFusion(c3, 24)
            self.fuse4 = GatedCrossModalFusion(c4, 48)
            self.fuse5 = GatedCrossModalFusion(c5, 96)
        else:
            self.prior_encoder = None

        embed_dim = 256
        # Dual Avg+Max spatial pooling preserves localized water stains / tears that GAP alone dilutes
        self.neck = nn.Sequential(
            nn.Linear((c4 + c5) * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Direct multi-scale physics-prior readout for moisture/crease specialist heads (when use_prior=True)
        if use_prior:
            self.prior_readout = nn.Sequential(
                nn.Linear((24 + 48 + 96) * 2, 64),
                nn.LayerNorm(64),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout * 0.5),
            )
            defect_in = embed_dim + 64
        else:
            self.prior_readout = None
            defect_in = embed_dim

        # 7-class multi-label defect concept head (runs before Concept-Residual CORAL head)
        self.defect_head = nn.Sequential(
            nn.Linear(defect_in, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_defects),
        )

        if use_coral:
            self.coral_head = ConceptResidualCoralHead(embed_dim, num_concepts=num_defects, num_classes=4)
            self.ce_head = None
        else:
            self.coral_head = None
            self.ce_head = nn.Linear(embed_dim, 4)

        # Lightweight FPN spatial defect heatmap head at 28x28: [damage, wet, collapse]
        self.fpn_lat3 = nn.Conv2d(c3, 48, 1, bias=False)
        self.fpn_lat4 = nn.Conv2d(c4, 48, 1, bias=False)
        self.fpn_lat5 = nn.Conv2d(c5, 48, 1, bias=False)
        self.heatmap_head = nn.Sequential(
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            DepthwiseSepConv(48, 32, stride=1),
            nn.Conv2d(32, 3, kernel_size=1),
        )

    def forward(self, rgb: torch.Tensor, prior: torch.Tensor) -> dict[str, torch.Tensor]:
        f3, f4, f5 = self.backbone(rgb)
        p3 = p4 = p5 = None
        if self.use_prior and self.prior_encoder is not None:
            p3, p4, p5 = self.prior_encoder(prior)
            f3 = self.fuse3(f3, p3)
            f4 = self.fuse4(f4, p4)
            f5 = self.fuse5(f5, p5)

        g4_avg = f4.mean(dim=(2, 3))
        g4_max = f4.amax(dim=(2, 3))
        g5_avg = f5.mean(dim=(2, 3))
        g5_max = f5.amax(dim=(2, 3))
        embed = self.neck(torch.cat([g4_avg, g4_max, g5_avg, g5_max], dim=1))

        if self.use_prior and self.prior_readout is not None and p3 is not None and p4 is not None and p5 is not None:
            pr_vec = torch.cat(
                [
                    p3.mean(dim=(2, 3)), p3.amax(dim=(2, 3)),
                    p4.mean(dim=(2, 3)), p4.amax(dim=(2, 3)),
                    p5.mean(dim=(2, 3)), p5.amax(dim=(2, 3)),
                ],
                dim=1,
            )
            defect_feat = torch.cat([embed, self.prior_readout(pr_vec)], dim=1)
        else:
            defect_feat = embed

        defect_logits = self.defect_head(defect_feat)
        defect_probs = torch.sigmoid(defect_logits)

        if self.use_coral and self.coral_head is not None:
            cum_logits, cum_probs, grade_probs, concept_contrib = self.coral_head(embed, defect_probs)
            grade_logits = torch.log(torch.clamp(grade_probs, min=1e-6))
        else:
            grade_logits = self.ce_head(embed)
            grade_probs = F.softmax(grade_logits, dim=1)
            c1 = torch.clamp(grade_probs[:, 1:].sum(dim=1, keepdim=True), 1e-6, 1.0 - 1e-6)
            c2 = torch.clamp(grade_probs[:, 2:].sum(dim=1, keepdim=True), 1e-6, 1.0 - 1e-6)
            c3_p = torch.clamp(grade_probs[:, 3:], 1e-6, 1.0 - 1e-6)
            cum_probs = torch.cat([c1, c2, c3_p], dim=1)
            cum_logits = torch.logit(cum_probs)
            concept_contrib = torch.zeros(rgb.size(0), self.num_defects + 1, device=rgb.device, dtype=rgb.dtype)

        h5 = F.interpolate(self.fpn_lat5(f5), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        h4 = F.interpolate(self.fpn_lat4(f4), size=f3.shape[-2:], mode="bilinear", align_corners=False)
        h3 = self.fpn_lat3(f3)
        heatmap_logits = self.heatmap_head(h3 + h4 + h5)
        heatmaps = torch.sigmoid(heatmap_logits)

        return {
            "grade_logits": grade_logits,
            "grade_probs": grade_probs,
            "cum_logits": cum_logits,
            "cum_probs": cum_probs,
            "defect_logits": defect_logits,
            "defect_probs": defect_probs,
            "heatmap_logits": heatmap_logits,
            "heatmaps": heatmaps,
            "concept_contrib": concept_contrib,
        }


class BoxInspectOnnxWrapper(nn.Module):
    """Tuple-output wrapper for clean static/dynamic ONNX export (includes concept attributions)."""

    def __init__(self, model: BoxInspectNet):
        super().__init__()
        self.model = model

    def forward(
        self, rgb: torch.Tensor, prior: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(rgb, prior)
        return out["grade_probs"], out["cum_probs"], out["defect_probs"], out["heatmaps"], out["concept_contrib"]
