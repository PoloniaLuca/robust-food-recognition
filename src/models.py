import torch
import torch.nn as nn
from torchvision import models


def _build_backbone(arch: str, pretrained: bool = True):
    weights = "DEFAULT" if pretrained else None

    if arch == "resnet50":
        net = models.resnet50(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
    elif arch == "convnext_tiny":
        net = models.convnext_tiny(weights=weights)
        feat_dim = net.classifier[2].in_features
        net.classifier[2] = nn.Identity()
    elif arch == "efficientnet_b2":
        net = models.efficientnet_b2(weights=weights)
        feat_dim = net.classifier[1].in_features
        net.classifier[1] = nn.Identity()
    elif arch == "mobilenet_v3_large":
        net = models.mobilenet_v3_large(weights=weights)
        feat_dim = net.classifier[3].in_features
        net.classifier[3] = nn.Identity()
    else:
        raise ValueError(f"Architettura non supportata: {arch}")

    return net, feat_dim


class FoodClassifier(nn.Module):
    """
    Supporta 3 modalita':
      - 'single':    testa da 101 classi (Opzione #1)
      - 'multi':     testa da 227 ingredienti (Opzione #2)
      - 'multitask': doppia testa (Opzione #1 + Opzione #2 condivise)
    """
    def __init__(
        self,
        arch: str = "resnet50",
        task: str = "single",
        num_classes: int = 101,
        num_ingredients: int = 227,
        freeze_backbone: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.arch = arch
        self.task = task
        self.freeze_backbone = freeze_backbone

        self.backbone, feat_dim = _build_backbone(arch, pretrained=True)
        self.feat_dim = feat_dim

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.drop = nn.Dropout(p=dropout)
        if task in ("single", "multitask"):
            self.head_food = nn.Linear(feat_dim, num_classes)
        if task in ("multi", "multitask"):
            self.head_ingr = nn.Linear(feat_dim, num_ingredients)

    def train(self, mode: bool = True):
        super().train(mode)
        # Se il backbone e' congelato, manteniamo BatchNorm/Dropout del backbone in eval()
        # per non corrompere le statistiche pre-addestrate di ImageNet.
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone(x)
        else:
            feats = self.backbone(x)

        feats_d = self.drop(feats)
        out = {"features": feats}
        if self.task in ("single", "multitask"):
            out["logits_food"] = self.head_food(feats_d)
        if self.task in ("multi", "multitask"):
            out["logits_ingr"] = self.head_ingr(feats_d)
        return out