"""
ReliGaze: Reliability-aware in-vehicle gaze estimation (final model).

This is the final configuration reported in the paper: occlusion-conditioned
sparse mixture of experts (OCER, mode R2), i.e. a learnable level-to-expert
assignment matrix A together with a mutual-information regularizer.

The four modules are:
  1. trainable ResNet-18 multi-scale backbone  -> 196 grid tokens
  2. frozen CLIP ViT-B/16 semantic + patch branch -> 2 + 49 tokens
  3. frozen high-resolution ResNet-18 branch -> 49 tokens + occlusion prior c
  4. Transformer regression head with OC-MoE in the last 4 of 6 layers

Only the final method is included; ablation switches and visualization helper
code are intentionally omitted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from torchvision import models as tv_models

from .resnet import resnet18

# ---------------------------------------------------------------------------
# Final hyper-parameters (paper values)
# ---------------------------------------------------------------------------
C_MAX_SCALE = 1.0        # upper bound of the predicted occlusion prior
C_GAZE_SCALE = 5.0       # scale of c before concatenating to the gaze head
W_MIN = 0.5              # lower bound of the bounded soft weighting (LBSW)
LAMBDA_OCC = 1.0         # weight of the occlusion supervision loss
MOE_AUX_COEF = 0.05      # load-balancing auxiliary loss coefficient
MI_COEF = 0.02           # mutual-information regularizer coefficient
TRANS_IN = 128           # token / model dimension
CONV_DIMS = [64, 128, 256, 512]
TOK_H = TOK_W = 7
N_SCALE_TOK = 4 * TOK_H * TOK_W        # 196
N_CLIP_PATCH_TOK = 49
N_HIGHRES_TOK = 49
N_FUSION_TOK = N_SCALE_TOK + 2 + N_CLIP_PATCH_TOK + N_HIGHRES_TOK   # 296

# Five discrete occlusion levels -> four expert groups.
# (0, 2): clean; (2, 4): glasses; (4, 6): mask; (6, 8): heavy (levels 0.8/0.9).
GROUP_OF_LEVEL = [(0, 2), (2, 4), (4, 6), (6, 8), (6, 8)]


def angular_loss_per_sample(pred, target):
    """Per-sample geodesic loss 5*(1-cos) on 3D gaze directions.

    Monotone with the evaluation angle; avoids the unstable gradient of
    arccos near cos -> 1.
    """
    pp, yp = pred[:, 0], pred[:, 1]
    pt, yt = target[:, 0], target[:, 1]
    v1 = torch.stack([-torch.cos(pp) * torch.sin(yp), -torch.sin(pp),
                      -torch.cos(pp) * torch.cos(yp)], dim=-1)
    v2 = torch.stack([-torch.cos(pt) * torch.sin(yt), -torch.sin(pt),
                      -torch.cos(pt) * torch.cos(yt)], dim=-1)
    return 5.0 * (1.0 - (v1 * v2).sum(-1))


# ---------------------------------------------------------------------------
# Module 1: multi-scale grid tokens
# ---------------------------------------------------------------------------
class SELayer(nn.Module):
    def __init__(self, channel, reduction=8):
        super().__init__()
        hidden = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, channel), nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class Conv1x1(nn.Module):
    def __init__(self, in_planes, out_planes, use_se=True, reduction=8):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.se = SELayer(out_planes, reduction) if use_se else nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool2d((TOK_H, TOK_W))

    def forward(self, x):
        x = self.se(self.bn(self.conv(x)))
        return self.avgpool(x)


class MLEnhance(nn.Module):
    """Keep a 7x7 spatial grid at each of the four ResNet stages."""
    def __init__(self, input_nums, hidden_num, use_se=True, reduction=8):
        super().__init__()
        self.layers = nn.ModuleList(
            [Conv1x1(c, hidden_num, use_se=use_se, reduction=reduction) for c in input_nums])
        self.scale_embed = nn.Embedding(4, hidden_num)

    def forward(self, feature_list):
        out_list = []
        for i, f in enumerate(feature_list):
            x = self.layers[i](f)
            x = x.flatten(2).transpose(1, 2)
            sid = torch.tensor([i], device=x.device).long()
            x = x + self.scale_embed(sid).unsqueeze(1)
            out_list.append(x)
        feat_seq = torch.cat(out_list, dim=1).permute(1, 0, 2)
        return feat_seq, out_list


# ---------------------------------------------------------------------------
# Module 4: OC-MoE with OCER gating (final R2 configuration)
# ---------------------------------------------------------------------------
class Gate(nn.Module):
    """Occlusion-conditioned router.

    s = W_g x + alpha * w(c)^T A, where w(c) are five RBF level weights and
    A in R^{5x8} is a *learnable* level-to-expert assignment matrix (R2).
    A is block-initialized so that each occlusion level prefers its expert
    group from the start of training.
    """
    CENTERS = (0.0, 0.6, 0.7, 0.8, 0.9)

    def __init__(self, embed_dim, n_routed_experts, n_activated_experts):
        super().__init__()
        self.topk = n_activated_experts
        self.weight = nn.Parameter(torch.empty(n_routed_experts, embed_dim))
        nn.init.xavier_uniform_(self.weight)

        self.register_buffer("centers", torch.tensor(self.CENTERS))
        self.bin_tau = 0.06
        A = torch.full((len(self.CENTERS), n_routed_experts), -1.5)
        for b, (lo, hi) in enumerate(GROUP_OF_LEVEL):
            A[b, lo:hi] = 1.5
        self.assign = nn.Parameter(A)             # learnable: final R2
        self.lam = nn.Parameter(torch.tensor(1.0))
        self.last_probs = None

    def level_weights(self, c):
        c = c.view(-1, 1)
        d = (c - self.centers.view(1, -1)) ** 2
        w = torch.exp(-d / (2 * self.bin_tau ** 2))
        return w / (w.sum(1, keepdim=True) + 1e-9)

    def forward(self, x, occ_cond=None):
        scores = F.linear(x, self.weight)
        if occ_cond is not None:
            c = occ_cond.view(-1, 1)
            scores = scores + self.lam * (self.level_weights(c) @ self.assign)
        scores = scores - scores.max(dim=-1, keepdim=True)[0]
        probs = scores.softmax(dim=-1, dtype=torch.float32)
        self.last_probs = probs
        topk_w, topk_idx = torch.topk(probs, self.topk, dim=-1)
        weights = probs.gather(1, topk_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
        return weights, topk_idx


class Expert(nn.Module):
    def __init__(self, dim, inter_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim)
        self.w2 = nn.Linear(inter_dim, dim)
        self.w3 = nn.Linear(dim, inter_dim)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FeedForward(nn.Module):
    def __init__(self, dim, inter_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim)
        self.w2 = nn.Linear(inter_dim, dim)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class MoE(nn.Module):
    """Top-2 routed experts plus one always-active shared expert."""
    def __init__(self, embed_dim, n_routed_experts, n_activated_experts,
                 n_shared_experts, moe_inter_dim, aux_loss_coef=MOE_AUX_COEF):
        super().__init__()
        self.dim = embed_dim
        self.n_routed = n_routed_experts
        self.topk = n_activated_experts
        self.aux_loss_coef = aux_loss_coef
        self.mi_coef = MI_COEF
        self.gate = Gate(embed_dim, n_routed_experts, n_activated_experts)
        self.experts = nn.ModuleList(
            [Expert(embed_dim, moe_inter_dim) for _ in range(n_routed_experts)])
        self.shared_expert = FeedForward(embed_dim, n_shared_experts * moe_inter_dim)
        self.aux_loss = None

    def _mi_loss(self, cond):
        """min sum_b pi_b H(p_bar_b) - H(p_bar) == max I(expert; occlusion)."""
        p = self.gate.last_probs
        if p is None:
            return p.new_zeros(())
        w = self.gate.level_weights(cond)                          # [N,5]
        pb = (w.t() @ p) / (w.sum(0).unsqueeze(1) + 1e-9)          # [5,E]
        pbar = p.mean(0, keepdim=True)                             # [1,E]
        hb = -(pb * (pb + 1e-9).log()).sum(1)
        ha = -(pbar * (pbar + 1e-9).log()).sum()
        return (w.mean(0) * hb).sum() - ha

    def forward(self, x, occ_cond=None):
        shape = x.shape
        x_flat = x.view(-1, self.dim)
        cond_flat = occ_cond.repeat(shape[0], 1) if occ_cond is not None else None
        weights, indices = self.gate(x_flat, cond_flat)
        N, k = weights.shape
        flat_e, flat_w = indices.reshape(-1), weights.reshape(-1)
        order = flat_e.argsort()
        sorted_e, sorted_w = flat_e[order], flat_w[order]
        token_idx = order // k
        counts = torch.bincount(sorted_e, minlength=self.n_routed)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        y = torch.zeros_like(x_flat)
        for e in range(self.n_routed):
            s, t = offsets[e].item(), offsets[e + 1].item()
            if s == t:
                continue
            tok = token_idx[s:t]
            w = sorted_w[s:t].unsqueeze(-1)
            y.index_add_(0, tok, self.experts[e](x_flat[tok]) * w)
        y = y + self.shared_expert(x_flat)
        with torch.no_grad():
            f = counts.float() / (N * k)
        P = weights.new_zeros(self.n_routed)
        P.index_add_(0, flat_e, flat_w)
        P = P / (N * k)
        self.aux_loss = self.aux_loss_coef * (self.n_routed * (f * P).sum())
        if cond_flat is not None:
            self.aux_loss = self.aux_loss + self.mi_coef * self._mi_loss(cond_flat)
        return y.view(shape)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, ffn, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=False)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.ffn = ffn

    def forward(self, x, occ_cond=None):
        a = self.attn(x, x, x, need_weights=False)[0]
        x = self.norm1(x + self.drop1(a))
        out = self.ffn(x, occ_cond) if isinstance(self.ffn, MoE) else self.ffn(x)
        return self.norm2(x + self.drop2(out))


class Transformer(nn.Module):
    """6 layers: first 2 dense FFN, last 4 OC-MoE."""
    def __init__(self, input_dim, nhead=8, hidden_dim=512, layer_num=6,
                 n_dense_layers=2, n_routed_experts=8, n_activated_experts=2,
                 n_shared_experts=1, moe_inter_dim=256, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(layer_num):
            if i >= n_dense_layers:
                ffn = MoE(input_dim, n_routed_experts, n_activated_experts,
                          n_shared_experts, moe_inter_dim)
            else:
                ffn = FeedForward(input_dim, hidden_dim)
            layers.append(TransformerBlock(input_dim, nhead, ffn, dropout))
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(input_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, input_dim))
        self.token_pos = nn.Embedding(1, input_dim)
        self.pos = nn.Embedding(N_FUSION_TOK, input_dim)

    def moe_aux_loss(self):
        return sum(blk.ffn.aux_loss for blk in self.layers
                   if isinstance(blk.ffn, MoE) and blk.ffn.aux_loss is not None)

    def forward(self, feature, occ_cond=None):
        B, N = feature.size(1), feature.size(0)
        cls = self.cls_token.expand(1, B, -1)
        x = torch.cat([cls, feature], 0)
        pos = torch.cat([self.token_pos(torch.tensor([0], device=feature.device)),
                         self.pos(torch.arange(N, device=feature.device))], 0)
        x = x + pos.unsqueeze(1).expand(-1, B, -1)
        for blk in self.layers:
            x = blk(x, occ_cond)
        return self.norm(x)[0:1].squeeze(0)


# ---------------------------------------------------------------------------
# Module 2: frozen CLIP semantic prototypes + patch tokens
# ---------------------------------------------------------------------------
class CLIPProto(nn.Module):
    def __init__(self, clip_model, device):
        super().__init__()
        self.clip_model = clip_model
        texts = {
            "bg": ["indoor room background", "office background", "plain background"],
            "illum": ["bright light", "low light", "strong shadow"],
            "head": ["frontal face looking straight", "left profile face", "right profile face"],
            "acc": ["a face with eyeglasses", "a face without eyeglasses",
                    "a face with sunglasses", "a face without sunglasses",
                    "a face with mask", "a face without mask"],
            "label": ["A photo of a face looking left", "A photo of a face looking upper left",
                      "A photo of a face looking up", "A photo of a face looking upper right",
                      "A photo of a face looking right", "A photo of a face looking lower right",
                      "A photo of a face looking down", "A photo of a face looking lower left"],
        }
        with torch.no_grad():
            for key, t in texts.items():
                tok = clip.tokenize(t).to(device)
                f = clip_model.encode_text(tok).float()
                setattr(self, f"{key}_feat", f)
                setattr(self, f"{key}_norm", f / f.norm(dim=-1, keepdim=True))
        self.logit_scale = clip_model.logit_scale

    @torch.cuda.amp.autocast(enabled=False)
    def _patch_tokens(self, image):
        vis = self.clip_model.visual
        image = image.float()
        x = vis.conv1(image)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).permute(0, 2, 1)
        x = torch.cat([vis.class_embedding.reshape(1, 1, -1).expand(B, -1, -1), x], 1)
        x = (x + vis.positional_embedding)
        x = vis.ln_pre(x).permute(1, 0, 2)
        x = vis.transformer(x)[1:].permute(1, 0, 2)
        x = x.reshape(B, 14, 14, 768).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x, (7, 7)).flatten(2).permute(0, 2, 1)
        return x.float()

    def forward(self, image):
        feat = self.clip_model.encode_image(image).float()
        norm = feat / feat.norm(dim=-1, keepdim=True)
        scale = self.logit_scale.exp()

        def pick(key):
            sim = scale * norm @ getattr(self, f"{key}_norm").T
            return getattr(self, f"{key}_feat")[sim.argmax(-1)]

        f1 = feat + pick("illum") + pick("bg") + pick("head") + pick("acc")
        f1 = f1 / (f1.norm(dim=-1, keepdim=True) + 1e-8)
        f2 = feat + pick("label")
        f2 = f2 / (f2.norm(dim=-1, keepdim=True) + 1e-8)
        return f1, f2, self._patch_tokens(image)


# ---------------------------------------------------------------------------
# Module 3: frozen high-resolution branch + occlusion prior estimator
# ---------------------------------------------------------------------------
class HighResFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        try:
            base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT if pretrained else None)
        except AttributeError:
            base = tv_models.resnet18(pretrained=pretrained)
        self.features = nn.Sequential(*list(base.children())[:-2])
        for p in self.features.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        fm = self.features(x)
        B, C, H, W = fm.shape
        return fm.view(B, C, H * W).transpose(1, 2)


class Backbone(nn.Module):
    def __init__(self, device="cuda", use_se=True):
        super().__init__()
        self.base = resnet18(pretrained=True, input_dim=CONV_DIMS)
        self.mle = MLEnhance(CONV_DIMS, TRANS_IN, use_se=use_se)
        self.clip_proto = CLIPProto(clip.load("ViT-B/16", device=device)[0].float().eval(), device)
        for p in self.clip_proto.clip_model.parameters():
            p.requires_grad_(False)
        self.proj_clip1 = nn.Linear(512, TRANS_IN)
        self.proj_clip2 = nn.Linear(512, TRANS_IN)
        self.norm_clip1, self.norm_clip2 = nn.LayerNorm(TRANS_IN), nn.LayerNorm(TRANS_IN)
        self.proj_patch = nn.Linear(768, TRANS_IN)
        self.highres = HighResFeatureExtractor()
        self.proj_highres = nn.Linear(512, TRANS_IN)
        self.occ_head = nn.Sequential(nn.Linear(512, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))
        self.transformer = Transformer(TRANS_IN)

    def forward(self, image, image_clip=None, stage=2):
        feats = self.base(image)
        feat_seq, feat_list = self.mle(feats)
        hr = self.highres(image)
        c = torch.sigmoid(self.occ_head(hr.mean(1))) * C_MAX_SCALE
        cond = c if stage == 2 else None
        hr_seq = self.proj_highres(hr).permute(1, 0, 2)

        f1, f2, patches = self.clip_proto(image if image_clip is None else image_clip)
        s1 = self.norm_clip1(self.proj_clip1(f1).unsqueeze(0))
        s2 = self.norm_clip2(self.proj_clip2(f2).unsqueeze(0))
        patch_seq = self.proj_patch(patches).permute(1, 0, 2)
        full = torch.cat([feat_seq, s1, s2, patch_seq, hr_seq], 0)
        fused = self.transformer(full, occ_cond=cond)
        return fused, feat_list, c


class ReliGaze(nn.Module):
    """Final model: ReliGaze with occlusion-conditioned sparse MoE (R2)."""
    def __init__(self, device="cuda", use_se=True):
        super().__init__()
        self.backbone = Backbone(device=device, use_se=use_se)
        self.gaze_fc = nn.Linear(TRANS_IN + 1, 2)
        self.aux_fcs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(TRANS_IN, 64, 1), nn.ReLU(),
                          nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 2))
            for _ in range(4)])
        self.l1 = nn.L1Loss()
        self.lambda_occ = LAMBDA_OCC

    def forward(self, x_in, train=True, stage=2):
        """``x_in`` is the batch dict produced by ``data.reader_occ``.

        Keys used: ``norm_face`` (image for all branches) and, optionally,
        ``norm_face_clip`` (a separately normalized image for CLIP; falls
        back to ``norm_face`` when absent, as in the original code).
        """
        image = x_in["norm_face"]
        image_clip = x_in.get("norm_face_clip", image)
        fused, feat_list, c = self.backbone(image, image_clip, stage=stage)
        gaze = self.gaze_fc(torch.cat([fused, c.detach() * C_GAZE_SCALE], dim=1))
        aux = []
        if train:
            B = feat_list[0].size(0)
            for i, f in enumerate(feat_list):
                aux.append(self.aux_fcs[i](f.transpose(1, 2).view(B, TRANS_IN, TOK_H, TOK_W)))
        return dict(gaze=gaze, c=c, aux=aux)

    def compute_loss(self, x_in, label, stage=2):
        """Same call contract as the original: ``label.normGaze`` and
        ``x_in['occlusion']`` supply the gaze and occlusion targets."""
        out = self.forward(x_in, train=True, stage=stage)
        gaze_gt = label["normGaze"]
        per_sample = angular_loss_per_sample(out["gaze"], gaze_gt)
        w = torch.clamp(1.0 - out["c"].squeeze(1), min=W_MIN).detach()
        loss_gaze = (w * per_sample).mean() if stage == 2 else per_sample.mean()
        loss_aux = sum(self.l1(p, gaze_gt) for p in out["aux"])
        loss_occ = self.l1(out["c"].squeeze(1), x_in["occlusion"].view(-1))
        total = loss_gaze + loss_aux + self.lambda_occ * loss_occ + self.backbone.transformer.moe_aux_loss()
        return total, dict(gaze=loss_gaze.item(), aux=loss_aux.item(),
                           occ=loss_occ.item(), moe=self.backbone.transformer.moe_aux_loss().item())

    @torch.no_grad()
    def predict(self, x_in):
        return self.forward(x_in, train=False, stage=2)["gaze"]
