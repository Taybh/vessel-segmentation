import torch
import torch.nn as nn
from transformers import SamModel
from peft import LoraConfig, get_peft_model


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def build_sam_finetune_mask_decoder(model_name: str, **kwargs):
    model = SamModel.from_pretrained(model_name)

    # freeze image encoder and prompt encoder
    for name, param in model.named_parameters():
        if name.startswith("vision_encoder") or name.startswith("prompt_encoder"):
            param.requires_grad_(False)

    return model


def build_sam_finetune_lora(model_name: str, train_mask_decoder: bool = False, **kwargs):
    """
    LoRA (r=8) on the qkv attention layers of SAM's image encoder.

    train_mask_decoder=True: the mask decoder is trained as well (fully).
    Recommended for prompt-free training: without a prompt, the decoder's
    output tokens are the only "question" asked of the image, and the decoder
    has to learn that this constant question means "find the vessels".
    """
    model = SamModel.from_pretrained(model_name)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["qkv"],
        lora_dropout=0.05,
        bias="none",
        modules_to_save=["mask_decoder"] if train_mask_decoder else None,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


class BottleneckAdapter(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = dim // reduction
        self.down = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.up = nn.Linear(hidden, dim)
        nn.init.zeros_(self.up.weight)   # starts as identity, so pretrained SAM is unchanged at epoch 0
        nn.init.zeros_(self.up.bias)

    def forward(self, x):                # x: (B, H, W, C), channels-last in HF SAM
        return x + self.up(self.act(self.down(x)))


class MLPWithAdapter(nn.Module):
    def __init__(self, mlp, adapter):
        super().__init__()
        self.mlp = mlp
        self.adapter = adapter

    def forward(self, x):
        return self.adapter(self.mlp(x))


def build_sam_finetune_adapter(model_name: str, reduction: int = 4, train_mask_decoder: bool = False, **kwargs):
    model = SamModel.from_pretrained(model_name)

    for param in model.parameters():
        param.requires_grad_(False)

    dim = model.config.vision_config.hidden_size
    for layer in model.vision_encoder.layers:
        layer.mlp = MLPWithAdapter(layer.mlp, BottleneckAdapter(dim, reduction))

    for name, param in model.named_parameters():
        if ".adapter." in name or (train_mask_decoder and name.startswith("mask_decoder")):
            param.requires_grad_(True)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.2f}%)")
    return model


MODEL_BUILDERS = {
    "mask_decoder": build_sam_finetune_mask_decoder,
    "lora": build_sam_finetune_lora,
    "adapter": build_sam_finetune_adapter,
}


def build_model(config, fine_tune_method):
    if fine_tune_method not in MODEL_BUILDERS:
        raise ValueError(f"Unknown fine_tune_method: {fine_tune_method}")
    return MODEL_BUILDERS[fine_tune_method](
        config["model_name"],
        train_mask_decoder=bool(config.get("train_mask_decoder", False)),
    )


# ---------------------------------------------------------------------------
# Forward pass, shared by train.py and test.py
# ---------------------------------------------------------------------------

def predict_masks(model, batch, device):
    """
    Returns SAM's mask logits, shape (B, 1, 256, 256).

    - Batch with "input_boxes" (prompt_mode: gt_box): image + box prompt.
    - Batch without it (prompt_mode: none): image only. SAM's prompt encoder then
      uses its built-in "no prompt" embeddings. Hugging Face builds those for ONE
      image at a time, so each image of the batch is run separately and the
      results are stacked (same result and gradients as a real batch).
    """
    pixel_values = batch["pixel_values"].to(device)

    if "input_boxes" in batch:
        outputs = model(
            pixel_values=pixel_values,
            input_boxes=batch["input_boxes"].to(device),
            multimask_output=False,
        )
        pred = outputs.pred_masks
    else:
        preds = [
            model(pixel_values=pixel_values[i:i + 1], multimask_output=False).pred_masks
            for i in range(pixel_values.shape[0])
        ]
        pred = torch.cat(preds, dim=0)

    if pred.ndim == 5:          # (B, 1, 1, H, W) -> (B, 1, H, W)
        pred = pred.squeeze(2)
    return pred
