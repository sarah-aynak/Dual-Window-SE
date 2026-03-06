import torch
from torch.utils.data import DataLoader
from data.dataset import EdinburghTrainDataset
from model.DNN import DNN
from config.option import parse
from model.loss import l_ri_mag, l_wav_mag

# Load config
opt_train = parse("config/train.yaml")

# Instantiate models
DNN1 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN1", opt=opt_train).to(opt_train["device"])
DNN2 = DNN(iFM=1, oFM=1, T=1, F=129, type="DNN2", opt=opt_train).to(opt_train["device"])

# Load dataset
dataset = EdinburghTrainDataset(
    noisy_speech_dir=opt_train["dataset"]["train"]["source"],
    clean_speech_dir=opt_train["dataset"]["train"]["target"]
)
dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

# Enable anomaly detection
torch.autograd.set_detect_anomaly(True)

batch_index = 0
for x, y1, y2 in dataloader:
    print(f"Batch {batch_index} — Starting")

    x, y1, y2 = x.to(opt_train["device"]), y1.to(opt_train["device"]), y2.to(opt_train["device"])

    print(f"Batch {batch_index} — x shape: {x.shape}")
    print(f"Batch {batch_index} — y1 shape: {y1.shape}")
    print(f"Batch {batch_index} — y2 shape: {y2.shape}")

    with torch.autograd.detect_anomaly():
        try:
            y_pred1 = DNN1(x)
            print(f"Batch {batch_index} — y_pred1 shape: {y_pred1.shape}")

            y_pred2 = DNN2(y_pred1)
            print(f"Batch {batch_index} — y_pred2 shape: {y_pred2.shape}")

            l1 = l_ri_mag(y_pred1, y1).mean()
            l2 = l_wav_mag(y_pred2, y2).mean()

            print(f"Batch {batch_index} — loss1: {l1.item()} loss2: {l2.item()}")

            # Backward to check anomaly
            l1.backward(retain_graph=True)
            l2.backward()

        except RuntimeError as e:
            print(f"⚠️ Batch {batch_index} — RuntimeError detected: {e}")
            raise e

    batch_index += 1
