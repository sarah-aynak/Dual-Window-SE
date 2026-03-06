# !/usr/bin/env python
# -*- coding: utf-8 -*- #
# ==================================================
# File Name:        train.py
# Author:           Qingzheng WANG
# Time:             2023/7/4 16:08
# Description:                       
# Function List:    
# ===================================================

# === monkey-patch: safe apply_complex to prevent inplace/autograd errors ===
# import subprocess
# import sys
# import os

# subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", "third_party/complexPyTorch"])
# sys.path.insert(0, os.path.join(os.getcwd(), "third_party"))
# import complexPyTorch
# import os
# print("Using complexPyTorch from:", os.path.dirname(complexPyTorch.__file__))

# import torch
# torch.autograd.set_detect_anomaly(True)

# from torch.utils.data import DataLoader
# from data.dataset import EdinburghTrainDataset
# from model.DNN import DNN
# from config.option import parse
# from model.loss import l_ri_mag, l_wav_mag

# opt_train = parse("config/train.yaml")

# DNN1 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN1", opt=opt_train).to(opt_train["device"])
# DNN2 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN2", opt=opt_train).to(opt_train["device"])

# optim1 = torch.optim.Adam(DNN1.parameters(), lr=opt_train["optim"]["lr"])
# optim2 = torch.optim.Adam(DNN2.parameters(), lr=opt_train["optim"]["lr"])
# def trainer(dataloader, model1, model2, loss1, loss2, optimizer1, optimizer2, opt, t):
#     with torch.autograd.set_detect_anomaly(True):
#         for b, (x, y1, y2) in enumerate(dataloader):
#             x = x.to(opt["device"])
#             y1 = y1.to(opt["device"])
#             y2 = y2.to(opt["device"])
#             print("x shape:", x.shape)  

#             # DNN1 forward + backward
#             y_pred1 = model1(x)
#             optimizer1.zero_grad()
#             l1 = loss1(y_pred1, y1).reshape(-1).mean()
#             l1.backward(retain_graph=True)
#             optimizer1.step()
#             print("Epoch{}>>>DNN1 batch: {}/{}, loss: {}".format(t, b, len(dataloader), l1.item()))

#             # DNN2 forward + backward
#             y_pred2 = model2(y_pred1)
#             optimizer2.zero_grad()
#             l2 = loss2(y_pred2, y2).reshape(-1).mean()
#             l2.backward()
#             optimizer2.step()
#             print("Epoch{}>>>DNN2 batch: {}/{}, loss: {}".format(t, b, len(dataloader), l2.item()))

#             if b % 1000 == 0:
#                 torch.save(model1.state_dict(), "model/DNN1_{}_{}.pth".format(t, b))
#                 torch.save(model2.state_dict(), "model/DNN2_{}_{}.pth".format(t, b))

# def tester(dataloader, model1, model2, loss1, loss2, opt):
#     l1 = 0.
#     l2 = 0.
#     sisdr_cur = 0.
#     sisdr_fut = 0.
#     with torch.no_grad():
#         for b, (x, y1, y2) in enumerate(dataloader):
#             x = x.to(opt["device"])
#             y1 = y1.to(opt["device"])
#             y2 = y2.to(opt["device"])
#             y_pred1 = model1(x)
#             l1 += loss1(y_pred1, y1).reshape(-1).mean()
#             sisdr_cur += sisdr(y_pred1, y1)
#             print("DNN1 batch: {}, loss: {}".format(b, l1.item()))


#             y_pred2 = model2(y_pred1)
#             l2 += loss2(y_pred2, y2).reshape(-1).mean()
#             print("DNN2 batch: {}, loss: {}".format(b, l2.item()))

# def train():
#     print(opt_train["device"])

#     try:
#         DNN1.load_state_dict(torch.load("model/DNN1_0_14000.pth", map_location=opt_train["device"]))
#         DNN2.load_state_dict(torch.load("model/DNN2_0_14000.pth", map_location=opt_train["device"]))
#         print("Loaded pretrained models successfully.")
#     except Exception as e:
#         print("⚠️ Could not load pretrained models, training from scratch:", e)
#     torch.autograd.set_detect_anomaly(True)
#     for t in range(opt_train["train"]["epoch"]):
#         print(f"epoch: {t}")

#         dataset = EdinburghTrainDataset(
#             noisy_speech_dir=opt_train["dataset"]["train"]["source"],
#             clean_speech_dir=opt_train["dataset"]["train"]["target"]
#         )

#         dataloader = DataLoader(
#             dataset,
#             batch_size=opt_train["train"]["batch_size"],
#             shuffle=opt_train["dataset"]["dataloader"]["shuffle"]
#         )
#         for x, y1, y2 in dataloader:
#             print("x shape:", x.shape)
#             print("y1 shape:", y1.shape)
#             print("y2 shape:", y2.shape)
#             break
#         trainer(dataloader, DNN1, DNN2, l_ri_mag, l_wav_mag, optim1, optim2, opt_train, t)

#         torch.save(DNN1.state_dict(), f"model/params/DNN1_{t}.pth")
#         torch.save(DNN2.state_dict(), f"model/params/DNN2_{t}.pth")


# if __name__ == "__main__":
#     train()

import os
import sys
import subprocess
import torch
from torch.utils.data import DataLoader
from data.dataset import EdinburghTrainDataset
from model.DNN import DNN
from config.option import parse
from model.loss import l_ri_mag, l_wav_mag

# Install custom dependency
subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", "third_party/complexPyTorch"])
sys.path.insert(0, os.path.join(os.getcwd(), "third_party"))
import complexPyTorch
print("Using complexPyTorch from:", os.path.dirname(complexPyTorch.__file__))

opt_train = parse("config/train.yaml")

# === Paths ===
checkpoint_dir = os.environ.get("SM_CHECKPOINT_DIR", "/opt/ml/checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)

# === Model & Optimizer ===
device = opt_train["device"]
DNN1 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN1", opt=opt_train).to(device)
DNN2 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN2", opt=opt_train).to(device)
optim1 = torch.optim.Adam(DNN1.parameters(), lr=opt_train["optim"]["lr"])
optim2 = torch.optim.Adam(DNN2.parameters(), lr=opt_train["optim"]["lr"])

# === Checkpoint Loading ===
start_epoch = 0
checkpoint_path = os.path.join(checkpoint_dir, "latest.pt")
if os.path.exists(checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location=device)
    DNN1.load_state_dict(ckpt["DNN1"])
    DNN2.load_state_dict(ckpt["DNN2"])
    optim1.load_state_dict(ckpt["optim1"])
    optim2.load_state_dict(ckpt["optim2"])
    start_epoch = ckpt["epoch"] + 1
    print(f"✅ Resumed training from epoch {start_epoch}")
else:
    print("⚠️ No checkpoint found, training from scratch")

# === AMP for speed ===
scaler = torch.cuda.amp.GradScaler()

def save_checkpoint(epoch):
    torch.save({
        "epoch": epoch,
        "DNN1": DNN1.state_dict(),
        "DNN2": DNN2.state_dict(),
        "optim1": optim1.state_dict(),
        "optim2": optim2.state_dict(),
    }, checkpoint_path)
    print(f"💾 Saved checkpoint at epoch {epoch}, to {checkpoint_path}")

def trainer(dataloader, epoch):
    DNN1.train()
    DNN2.train()
    for b, (x, y1, y2) in enumerate(dataloader):
        x, y1, y2 = x.to(device), y1.to(device), y2.to(device)

        with torch.cuda.amp.autocast():
            y_pred1 = DNN1(x)
            l1 = l_ri_mag(y_pred1, y1).reshape(-1).mean()
            y_pred2 = DNN2(y_pred1)
            l2 = l_wav_mag(y_pred2, y2).reshape(-1).mean()

        optim1.zero_grad()
        optim2.zero_grad()
        scaler.scale(l1 + l2).backward()
        scaler.step(optim1)
        scaler.step(optim2)
        scaler.update()

        if b % 100 == 0:
            print(f"[Epoch {epoch}] Batch {b}/{len(dataloader)} | Loss1: {l1.item():.4f}, Loss2: {l2.item():.4f}")

        # Periodic checkpoint saving
        if b % 1000 == 0 and b > 0:
            save_checkpoint(epoch)

def train():
    for epoch in range(start_epoch, opt_train["train"]["epoch"]):
        dataset = EdinburghTrainDataset(
            noisy_speech_dir=opt_train["dataset"]["train"]["source"],
            clean_speech_dir=opt_train["dataset"]["train"]["target"]
        )

        dataloader = DataLoader(
            dataset,
            batch_size=opt_train["train"]["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        trainer(dataloader, epoch)
        save_checkpoint(epoch)

if __name__ == "__main__":
    train()
