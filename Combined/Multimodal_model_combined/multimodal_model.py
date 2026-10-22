"""BGCA-Fusion multimodal model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from gated_cross_attention import GatedCrossAttention


class BGCAFusionModel(nn.Module):
    """Feature-level vision ensemble (CNN + ViT tokens) -> BGCA -> classifier."""

    def __init__(self, cnn_model, vit_model, text_model, fc_network,
                 cnn_dim=1024, vit_dim=768, text_dim=768, hidden_dim=512,
                 vit_distilled=True, freeze_encoders=True,
                 dropout=0.0, gate_bias=1.0):
        super().__init__()
        self.cnn_model = cnn_model
        self.vit_model = vit_model
        self.text_model = text_model
        self.fc_network = fc_network          # input size = 2 * hidden_dim
        self.vit_distilled = vit_distilled
        self.freeze_encoders = freeze_encoders

        # Feature-level vision ensemble
        self.cnn_proj = nn.Linear(cnn_dim, vit_dim)
        self.cnn_type = nn.Parameter(torch.zeros(1, 1, vit_dim))
        self.vit_type = nn.Parameter(torch.zeros(1, 1, vit_dim))
        self.vision_norm = nn.LayerNorm(vit_dim)
        self.text_norm = nn.LayerNorm(text_dim)

        # BGCA: both directions
        self.text_to_vision = GatedCrossAttention(text_dim, vit_dim, hidden_dim, dropout, gate_bias)
        self.vision_to_text = GatedCrossAttention(vit_dim, text_dim, hidden_dim, dropout, gate_bias)

    def train(self, mode=True):
        # frozen encoders stay in eval mode (no BatchNorm updates, no dropout)
        super().train(mode)
        if self.freeze_encoders:
            for enc in (self.cnn_model, self.vit_model, self.text_model):
                enc.eval()
        return self

    def cnn_tokens(self, x):
        # final conv feature map [B, C, H, W] -> [B, H*W, C]
        m = self.cnn_model
        if hasattr(m, "features"):                 # torchvision DenseNet
            fmap = F.relu(m.features(x))
        elif hasattr(m, "layer4"):                 # torchvision ResNet
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            fmap = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        else:                                      # timm models
            fmap = m.forward_features(x)
        return fmap.flatten(2).transpose(1, 2)

    def vit_tokens(self, x):
        out = self.vit_model(pixel_values=x, output_hidden_states=True, return_dict=True)
        return out.hidden_states[-1]               # class token(s) first, then patches

    def text_tokens(self, input_ids, attention_mask):
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask,
                              output_hidden_states=True, return_dict=True)
        return out.hidden_states[-1]

    def encode(self, image_input, input_ids, attention_mask):
        with torch.set_grad_enabled(not self.freeze_encoders and self.training):
            cnn = self.cnn_tokens(image_input)
            vit = self.vit_tokens(image_input)
            txt = self.text_tokens(input_ids, attention_mask)

        x_v = torch.cat([self.cnn_proj(cnn) + self.cnn_type,
                         vit + self.vit_type], dim=1)                # [B, N_c + N_d, d_v]
        self.n_cnn = cnn.shape[1]
        return self.vision_norm(x_v), self.text_norm(txt)

    def vision_summary(self, y_vt):
        n = self.n_cnn
        cnn_sum = y_vt[:, :n, :].mean(dim=1)
        vit_sum = (0.5 * (y_vt[:, n, :] + y_vt[:, n + 1, :])        # CLS + DIST
                   if self.vit_distilled else y_vt[:, n, :])
        return 0.5 * (cnn_sum + vit_sum)

    def forward(self, image_input, input_ids, attention_mask, return_attn=False):
        x_v, x_t = self.encode(image_input, input_ids, attention_mask)

        y_tv, a_tv, z_tv = self.text_to_vision(x_t, x_v)                               # [B, L, H]
        y_vt, a_vt, z_vt = self.vision_to_text(x_v, x_t, context_mask=attention_mask)  # [B, N_v, H]

        fused = torch.cat([y_tv[:, 0, :], self.vision_summary(y_vt)], dim=1)        
        logits = self.fc_network(fused)

        if return_attn:
            return logits, {"t2v_attn": a_tv, "v2t_attn": a_vt,
                            "t2v_gate": z_tv, "v2t_gate": z_vt}
        return logits