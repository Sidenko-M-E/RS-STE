"""Собирает weights/vae.ckpt из weights/model.pth (снимает префикс vqgan.)."""
import torch

sd = torch.load("weights/model.pth", map_location="cpu")["state_dict"]
vae = {k[len("vqgan."):]: v for k, v in sd.items() if k.startswith("vqgan.")}
torch.save({"state_dict": vae}, "weights/vae.ckpt")
print(f"{len(vae)} tensors -> weights/vae.ckpt")
