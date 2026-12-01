import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import densenet121
from transformers import (BertConfig, BertForSequenceClassification, BertTokenizer,
                          DeiTConfig, DeiTForImageClassification)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Combined" / "Multimodal_model_combined"))
from multimodal_model import BGCAFusionModel            # noqa: E402
from fully_connected_network import FullyConnectedNetwork  # noqa: E402

CHECKPOINT = ROOT / "final-model" / "combined-fused-model" / "best_model_seed_314.bin"
DEIT_NAME = "facebook/deit-base-distilled-patch16-224"
BERT_NAME = "bert-base-uncased"
CLASSES = ["Non-Malignant", "Malignant"]
MAX_LEN = 512
CNN_GRID, VIT_GRID = 7, 14          # 49 DenseNet tokens, 196 DeiT patch tokens
N_VIT_SPECIAL = 2                   # DeiT starts with [CLS] and [DIST]
MALIGNANT = CLASSES.index("Malignant")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---- loading -----------------------------------------------------------------
def load_model(device):
    cnn = densenet121(weights=None)
    cnn.classifier = nn.Identity()
    vit = DeiTForImageClassification(DeiTConfig.from_pretrained(DEIT_NAME))
    vit.classifier = nn.Identity()
    text = BertForSequenceClassification(BertConfig.from_pretrained(BERT_NAME, num_labels=2))

    model = BGCAFusionModel(cnn, vit, text, FullyConnectedNetwork(1024, 512, 2), cnn_dim=1024)
    state = torch.load(CHECKPOINT, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    problems = [k for k in missing + unexpected if "position_ids" not in k]
    assert not problems, f"Checkpoint does not match the model: {problems[:5]}"

    tokenizer = BertTokenizer.from_pretrained(BERT_NAME)
    return model.to(device).eval(), tokenizer


def load_image(file):
    image = Image.open(file)
    if image.mode in ("I", "I;16", "F"):   # 16-bit / float scans -> 8-bit
        arr = np.asarray(image, dtype=np.float32)
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        image = Image.fromarray(arr.astype(np.uint8))
    return image.convert("RGB")


# ---- prediction + explanations -----------------------------------------------
def analyze(model, tokenizer, image, report, device):
    img = TRANSFORM(image).unsqueeze(0).to(device)
    enc = tokenizer(report, padding="max_length", truncation=True,
                    max_length=MAX_LEN, return_tensors="pt").to(device)

    # Model weights are not changed; the gradients are only read.
    tokens = {}

    def keep(name, fn):
        def wrapped(*args):
            tokens[name] = fn(*args).detach().requires_grad_(True)
            return tokens[name]
        return wrapped

    model.cnn_tokens = keep("cnn", model.cnn_tokens)
    model.vit_tokens = keep("vit", model.vit_tokens)
    try:
        with torch.enable_grad():
            logits, text_part, image_part = fused_parts(model, img, enc["input_ids"], enc["attention_mask"])
            probs = logits.softmax(dim=-1)[0].detach().cpu()
            pred = int(probs.argmax())

            # Text vs image share: gradient x input on the two parts of the fused vector
            margin = logits[0, pred] - logits[0, 1 - pred]
            g = torch.autograd.grad(margin, text_part, retain_graph=True)[0]
            contrib = torch.stack([(g * text_part).sum(), (g * image_part).sum()]).abs()
            text_share = (contrib[0] / contrib.sum()).item()

            logits[0, MALIGNANT].backward()     # always explain the malignant score
    finally:
        del model.cnn_tokens, model.vit_tokens  # back to the original methods
        model.zero_grad(set_to_none=True)

    # Fused-output Grad-CAM on both image branches
    cnn, vit = tokens["cnn"], tokens["vit"]
    cnn_cam = grad_cam(cnn[0], cnn.grad[0], CNN_GRID)
    vit_cam = grad_cam(vit[0, N_VIT_SPECIAL:], vit.grad[0, N_VIT_SPECIAL:], VIT_GRID)

    # Breast-only map, scaled by P(malignant) so a benign case gives a weak map
    mask = grid_mask(image, VIT_GRID)
    heat = combine(cnn_cam, vit_cam, mask) * probs[MALIGNANT]

    return {
        "label": CLASSES[pred],
        "probs": dict(zip(CLASSES, probs.tolist())),
        "gradcam": heat,
        "text_share": text_share,
    }


def split_gate(block, query, context, mask=None):
    """Split a BGCA block output (Eq. 5) into its own-modality and attended parts."""
    y, _, z = block(query, context, mask)
    own = z * block.W_q_prime(query)
    return own, y - own


def fused_parts(model, img, input_ids, attention_mask):
    """Same forward pass as the model, with the fused vector split by modality of origin."""
    x_v, x_t = model.encode(img, input_ids, attention_mask)
    t_own, t_img = split_gate(model.text_to_vision, x_t, x_v)                   # text, image
    v_own, v_txt = split_gate(model.vision_to_text, x_v, x_t, attention_mask)   # image, text
    text_part = torch.cat([t_own[:, 0], model.vision_summary(v_txt)], dim=1)
    image_part = torch.cat([t_img[:, 0], model.vision_summary(v_own)], dim=1)
    logits = model.fc_network(text_part + image_part)     # text_part + image_part = fused vector
    return logits, text_part, image_part


def grad_cam(acts, grads, grid):
    """acts, grads: [N, C] token activations and their gradients -> [grid, grid] map."""
    weights = grads.mean(dim=0)                      # alpha_k: mean gradient per channel
    cam = F.relu((acts * weights).sum(dim=-1))       # ReLU(sum_k alpha_k A^k)
    return cam.detach().reshape(grid, grid).cpu()


def normalize(m):
    m = m.float()
    return (m - m.min()) / (m.max() - m.min() + 1e-8)


def breast_mask(image, threshold=15):
    """True on breast tissue, False on the black background."""
    return np.asarray(image.convert("L")) > threshold


def grid_mask(image, grid):
    """Fraction of breast pixels in each token cell."""
    mask = Image.fromarray(np.uint8(breast_mask(image) * 255)).resize((grid, grid), Image.BOX)
    return torch.from_numpy(np.asarray(mask, dtype=np.float32) / 255.0)


def combine(cnn_map, vit_map, mask):
    """Average the DenseNet (7x7) and DeiT (14x14) maps on the 14x14 grid, inside the breast."""
    cnn_up = F.interpolate(cnn_map[None, None].float().cpu(), size=(VIT_GRID, VIT_GRID),
                           mode="bilinear", align_corners=False)[0, 0]
    return 0.5 * (normalize(cnn_up * mask) + normalize(vit_map.cpu() * mask))


def overlay(image, heat, alpha=0.45):
    """Colour the breast by heat (0-1, no rescaling); the background is left as is."""
    heat = torch.as_tensor(heat).cpu().clamp(0, 1).numpy()
    heat = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize(image.size, Image.BILINEAR)) / 255.0
    colored = matplotlib.colormaps["jet"](heat)[..., :3] * 255
    a = alpha * breast_mask(image)[..., None]
    return Image.fromarray(np.uint8(np.asarray(image) * (1 - a) + colored * a))
