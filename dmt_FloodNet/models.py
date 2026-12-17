import segmentation_models_pytorch as smp

from data import NUM_CLASSES

MODELS = {
    "deeplabv3plus_r50": lambda w, c: smp.DeepLabV3Plus("resnet50", encoder_weights=w, classes=c),
    # same architecture, different pretraining (semi-weakly supervised on Instagram + ImageNet):
    # gives DMT's second DeepLab a different starting point, as the paper recommends
    "deeplabv3plus_r50_swsl": lambda w, c: smp.DeepLabV3Plus("resnet50", encoder_weights=w and "swsl", classes=c),
    "segformer_b2":      lambda w, c: smp.Segformer("mit_b2", encoder_weights=w, classes=c),
}


def make_model(name, num_classes=NUM_CLASSES, pretrained=True):
    """Build a segmentation model. Output: logits [B, num_classes, H, W]."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name]("imagenet" if pretrained else None, num_classes)
