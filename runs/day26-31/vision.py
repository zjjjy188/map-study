"""在同一进程按相同输入尺寸比较原图和均值色块图，保留模型实际输出形状。"""
import torch
from common import PILOT, setup, inputs, save

m, p = setup()
shapes = {}
def record(name):
    def hook(module, args, out):
        z = out if torch.is_tensor(out) else out[0]
        shapes[name] = list(z.shape)
    return hook

handles = [module.register_forward_hook(record(name)) for name, module in (
    ("vision", m.model.vision_model), ("connector", m.model.connector),
    ("decoder", m.model.text_model))]
rows = []
with torch.inference_mode():
    for row in PILOT:
        x = inputs(p, [row])
        def first():
            z = m(**x, use_cache=False).logits[0, -1].float()
            return z.softmax(0)
        original = first()
        # 在归一化后的输入张量中以逐通道均值替代像素，保留图像标记和掩码。
        x.pixel_values.copy_(x.pixel_values.mean((-1,-2), keepdim=True).expand_as(x.pixel_values).clone())
        flat = first()
        rows.append(dict(image=row["image"], **shapes,
                         image_tokens=int((x.input_ids==m.config.image_token_id).sum()),
                         top_original=int(original.argmax()), top_flat=int(flat.argmax()),
                         tv=float((original-flat).abs().sum()/2)))
for handle in handles:
    handle.remove()
save("vision.csv", rows)
print(rows[0], sum(r["tv"] for r in rows)/len(rows))
