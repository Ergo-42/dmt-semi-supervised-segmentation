import segmentation_models_pytorch as smp

MODELS = {
    "deeplabv3plus_r50": lambda w: smp.DeepLabV3Plus("resnet50", encoder_weights=w, classes=2),
    # same architecture, different pretraining (semi-weakly supervised on Instagram + ImageNet):
    # gives DMT's second DeepLab a different starting point, as the paper recommends
    "deeplabv3plus_r50_swsl": lambda w: smp.DeepLabV3Plus("resnet50", encoder_weights=w and "swsl", classes=2),
    "unet_r34":          lambda w: smp.Unet("resnet34", encoder_weights=w, classes=2),
    "segformer_b2":      lambda w: smp.Segformer("mit_b2", encoder_weights=w, classes=2),
}


def make_model(name: str, pretrained: bool = True):
    """Build a segmentation model. Output: logits [B, 2, H, W] (background, object)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name]("imagenet" if pretrained else None)