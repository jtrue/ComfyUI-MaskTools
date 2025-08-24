# Mask / ColorToMask — pick a color & tolerance, make a mask (magic-wand style)
import math
import torch
import torch.nn.functional as F

def _ensure_bchw(img: torch.Tensor) -> torch.Tensor:
    if not isinstance(img, torch.Tensor):
        raise ValueError("ColorToMask: expected torch.Tensor IMAGE")
    if img.dim() == 3:  # [H,W,C] -> [1,C,H,W]
        img = img.unsqueeze(0).movedim(-1, 1).contiguous()
    elif img.dim() == 4:
        # Comfy images are usually [B,H,W,C]; move to [B,C,H,W] if needed
        if img.shape[-1] in (1, 3, 4):
            img = img.movedim(-1, 1).contiguous()
    else:
        raise ValueError(f"ColorToMask: unsupported IMAGE dims {tuple(img.shape)}")
    return img

class ColorToMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "r": ("INT",   {"default": 120, "min": 0, "max": 255}),
                "g": ("INT",   {"default": 180, "min": 0, "max": 255}),
                "b": ("INT",   {"default": 120, "min": 0, "max": 255}),
                # Tolerance ~ Photoshop “Magic Wand”. 20–60 is a good starting range.
                "threshold": ("INT", {"default": 40, "min": 0, "max": 255}),
                # Soft ramp *in color space* beyond threshold (not a spatial blur)
                "softness":  ("INT", {"default": 20, "min": 0, "max": 255}),
            },
            "optional": {
                "invert": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    CATEGORY = "Mask"

    def run(self, image, r, g, b, threshold, softness, invert=False):
        x = _ensure_bchw(image)        # [B,C,H,W]
        B, C, H, W = x.shape
        if C < 3:
            raise ValueError("ColorToMask: IMAGE requires 3 channels")

        # Work in 0..255 RGB whether source is 0..1 or 0..255
        rgb = x[:, :3, :, :].to(torch.float32)
        if float(rgb.max()) <= 1.5:
            rgb = rgb * 255.0

        device = rgb.device
        target = torch.tensor([r, g, b], dtype=torch.float32, device=device).view(1, 3, 1, 1)

        # Euclidean color distance
        diff = rgb - target
        dist = torch.sqrt(torch.clamp(diff.pow(2).sum(dim=1), min=0.0))  # [B,H,W]

        # Interpret threshold like “±t per channel” ⇒ scale by sqrt(3) for Euclidean
        tol = float(threshold) * math.sqrt(3.0)

        if softness <= 0:
            mask = (dist <= tol).to(torch.float32)
        else:
            # Soft ramp: 1 inside tol, then linearly falls to 0 over [tol, tol+softness]
            s = float(softness)
            ones = torch.ones_like(dist)
            zeros = torch.zeros_like(dist)
            inner = (dist <= tol)
            outer = (dist >= tol + s)
            mid = (~inner) & (~outer)
            mask = torch.where(inner, ones,
                               torch.where(outer, zeros, 1.0 - (dist - tol) / s))
            mask = mask.clamp(0.0, 1.0)

        if invert:
            mask = 1.0 - mask

        return (mask,)

NODE_CLASS_MAPPINGS = {"ColorToMask": ColorToMask}
NODE_DISPLAY_NAME_MAPPINGS = {"ColorToMask": "Mask / Color To Mask"}
