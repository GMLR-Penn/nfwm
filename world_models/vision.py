"""The exact ViT-tiny constructor used by both baseline encoders."""


def vit_tiny(
    size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False
):
    from transformers import ViTConfig, ViTModel

    if size != "tiny" or pretrained or use_mask_token:
        raise ValueError(
            "The release uses ViT-tiny trained from scratch without a mask token"
        )
    config = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        image_size=image_size,
        patch_size=patch_size,
    )
    model = ViTModel(config, add_pooling_layer=False, use_mask_token=False)
    model.config.interpolate_pos_encoding = True
    return model
