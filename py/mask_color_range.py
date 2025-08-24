# Mask / Color Range — build a MASK from HSV thresholds (optional limit_rect, softness)
import torch
import torch.nn.functional as F

def _ensure_bchw(img):
    # Accept [B,H,W,C] in 0..1 and convert to [B,C,H,W]
    if not isinstance(img, torch.Tensor):
        raise ValueError("MaskColorRange: expected torch.Tensor IMAGE")
    if img.dim() == 3:  # [H,W,C]
        img = img.unsqueeze(0)
    if img.dim() != 4:
        raise ValueError(f"MaskColorRange: unsupported IMAGE dims {tuple(img.shape)}")
    # ComfyUI images are [B,H,W,C]; move to [B,C,H,W]
    if img.shape[-1] in (1,3,4):
        img = img.movedim(-1, 1).contiguous()
    return img

def _rgb_to_hsv(rgb):
    # rgb: [B,3,H,W] in 0..1
    r, g, b = rgb[:,0], rgb[:,1], rgb[:,2]
    maxc, _ = torch.max(rgb, dim=1)  # [B,H,W]
    minc, _ = torch.min(rgb, dim=1)
    v = maxc
    deltac = maxc - minc + 1e-8
    # saturation
    s = torch.where(maxc > 0, deltac / (maxc + 1e-8), torch.zeros_like(maxc))
    # hue
    h = torch.zeros_like(maxc)
    mask = deltac > 1e-8
    rc = ((g - b) / (deltac + 1e-8)) % 6.0
    gc = ((b - r) / (deltac + 1e-8)) + 2.0
    bc = ((r - g) / (deltac + 1e-8)) + 4.0
    r_is_max = (maxc == r)
    g_is_max = (maxc == g)
    b_is_max = (maxc == b)
    h = torch.where(r_is_max & mask, rc, h)
    h = torch.where(g_is_max & mask, gc, h)
    h = torch.where(b_is_max & mask, bc, h)
    h = (h / 6.0) % 1.0  # normalize to [0,1)
    return h, s, v

def _gaussian_kernel1d(radius, sigma, device):
    xs = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(xs**2) / (2 * sigma * sigma))
    k /= k.sum().clamp_min(1e-8)
    return k

def _gaussian_blur(mask, radius):
    if radius < 1:
        return mask
    B, H, W = mask.shape
    device = mask.device
    sigma = max(0.5, radius / 2.5)
    k1d = _gaussian_kernel1d(radius, sigma, device)
    x = mask.unsqueeze(1)  # [B,1,H,W]
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kh)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, kv)
    return x.squeeze(1).clamp(0.0, 1.0)

def _apply_limit_rect(mask, rect):
    # mask: [B,H,W]
    try:
        x = int(rect.get("x", 0)); y = int(rect.get("y", 0))
        w = int(rect.get("w", 0)); h = int(rect.get("h", 0))
    except Exception:
        return mask
    B, H, W = mask.shape
    x = max(0, min(x, W)); y = max(0, min(y, H))
    w = max(0, min(w, W - x)); h = max(0, min(h, H - y))
    if w <= 0 or h <= 0:
        return torch.zeros_like(mask)
    region = torch.zeros_like(mask)
    region[:, y:y+h, x:x+w] = 1.0
    return (mask * region).contiguous()

class MaskColorRange:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "hue_center": ("INT", {"default": 120, "min": 0, "max": 360}),
                "hue_width":  ("INT", {"default": 30,  "min": 0, "max": 180}),
                "sat_min":    ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0}),
                "sat_max":    ("FLOAT", {"default": 1.00, "min": 0.0, "max": 1.0}),
                "val_min":    ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0}),
                "val_max":    ("FLOAT", {"default": 1.00, "min": 0.0, "max": 1.0}),
                "softness":   ("INT",   {"default": 4, "min": 0, "max": 64}),
            },
            "optional": {
                "limit_rect": ("RECT",),
                "invert": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    CATEGORY = "Mask"

    def run(self, image, hue_center, hue_width, sat_min, sat_max, val_min, val_max, softness, limit_rect=None, invert=False):
        # Move to [B,C,H,W]
        x = _ensure_bchw(image)
        B, C, H, W = x.shape
        device = x.device
        # Ensure RGB channels
        if C < 3:
            raise ValueError("MaskColorRange: IMAGE requires 3 channels")
        rgb = x[:, :3, :, :].clamp(0.0, 1.0)
        h, s, v = _rgb_to_hsv(rgb)

        hc = float(hue_center % 360) / 360.0
        hw = max(0.0, min(float(hue_width), 180.0)) / 360.0  # full window width in [0..0.5]
        half = hw * 0.5

        dh = torch.abs(h - hc)
        dh = torch.minimum(dh, 1.0 - dh)  # circular distance in [0..0.5]
        hue_ok = (dh <= half)

        sat_ok = (s >= float(sat_min)) & (s <= float(sat_max))
        val_ok = (v >= float(val_min)) & (v <= float(val_max))

        mask = (hue_ok & sat_ok & val_ok).to(torch.float32)  # [B,H,W]

        # Limit to rect if provided
        if limit_rect is not None:
            mask = _apply_limit_rect(mask, limit_rect)

        # Feather = gaussian blur
        if int(softness) > 0:
            mask = _gaussian_blur(mask, int(softness))

        if invert:
            mask = 1.0 - mask

        return (mask.clamp(0.0, 1.0),)

NODE_CLASS_MAPPINGS = {"MaskColorRange": MaskColorRange}
NODE_DISPLAY_NAME_MAPPINGS = {"MaskColorRange": "Mask / Color Range"}