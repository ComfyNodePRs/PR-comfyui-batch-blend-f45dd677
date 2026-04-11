import torch


BLEND_MODES = [
    "normal",
    "add",
    "subtract",
    "multiply",
    "divide",
    "screen",
    "overlay",
    "soft_light",
    "hard_light",
    "difference",
    "exclusion",
    "darken",
    "lighten",
    "color_dodge",
    "color_burn",
]


def _apply_blend_mode(a: torch.Tensor, b: torch.Tensor, mode: str) -> torch.Tensor:
    """All ops work on full [B, H, W, C] tensors — no per-frame looping needed."""
    a = a.float()
    b = b.float()

    if mode == "normal":
        return b

    elif mode == "add":
        return torch.clamp(a + b, 0.0, 1.0)

    elif mode == "subtract":
        return torch.clamp(a - b, 0.0, 1.0)

    elif mode == "multiply":
        return a * b

    elif mode == "divide":
        return torch.clamp(a / (b + 1e-8), 0.0, 1.0)

    elif mode == "screen":
        return 1.0 - (1.0 - a) * (1.0 - b)

    elif mode == "overlay":
        low = 2.0 * a * b
        high = 1.0 - 2.0 * (1.0 - a) * (1.0 - b)
        return torch.where(a < 0.5, low, high)

    elif mode == "soft_light":
        # Pegtop formula
        return (1.0 - 2.0 * b) * a * a + 2.0 * b * a

    elif mode == "hard_light":
        low = 2.0 * a * b
        high = 1.0 - 2.0 * (1.0 - a) * (1.0 - b)
        return torch.where(b < 0.5, low, high)

    elif mode == "difference":
        return torch.abs(a - b)

    elif mode == "exclusion":
        return a + b - 2.0 * a * b

    elif mode == "darken":
        return torch.min(a, b)

    elif mode == "lighten":
        return torch.max(a, b)

    elif mode == "color_dodge":
        return torch.clamp(a / (1.0 - b + 1e-8), 0.0, 1.0)

    elif mode == "color_burn":
        return torch.clamp(1.0 - (1.0 - a) / (b + 1e-8), 0.0, 1.0)

    return b  # fallback


class ImageBatchBlend:
    """
    Blends two image batches frame-by-frame using vectorised tensor ops.
    Handles mismatched batch sizes by cycling the shorter batch.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "image_b": ("IMAGE",),
                "blend_mode": (BLEND_MODES, {"default": "normal"}),
                "blend_percentage": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "blend"
    CATEGORY = "image/batch"

    def blend(
        self,
        image_a: torch.Tensor,
        image_b: torch.Tensor,
        blend_mode: str,
        blend_percentage: float,
    ) -> tuple[torch.Tensor]:
        # image tensors are [B, H, W, C] in ComfyUI
        len_a = image_a.shape[0]
        len_b = image_b.shape[0]
        out_len = max(len_a, len_b)

        # Cycle the shorter batch so lengths match
        if len_a != out_len:
            repeats = (out_len + len_a - 1) // len_a
            image_a = image_a.repeat(repeats, 1, 1, 1)[:out_len]
        if len_b != out_len:
            repeats = (out_len + len_b - 1) // len_b
            image_b = image_b.repeat(repeats, 1, 1, 1)[:out_len]

        # Resize image_b spatial dims to match image_a if needed
        if image_a.shape[1:3] != image_b.shape[1:3]:
            # [B,H,W,C] -> [B,C,H,W] for interpolate, then back
            b_chw = image_b.permute(0, 3, 1, 2)
            b_chw = torch.nn.functional.interpolate(
                b_chw,
                size=(image_a.shape[1], image_a.shape[2]),
                mode="bilinear",
                align_corners=False,
            )
            image_b = b_chw.permute(0, 2, 3, 1)

        blended = _apply_blend_mode(image_a, image_b, blend_mode)
        result = torch.lerp(image_a.float(), blended.float(), blend_percentage)
        result = torch.clamp(result, 0.0, 1.0)
        return (result,)


NODE_CLASS_MAPPINGS = {
    "ImageBatchBlend": ImageBatchBlend,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageBatchBlend": "Image Batch Blend",
}
