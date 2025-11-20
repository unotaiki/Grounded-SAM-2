import torch

def box_cxcywh_to_xyxy(x):
    """
    (Center_x, Center_y, w, h) -> (x1, y1, x2, y2) への変換
    """
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)