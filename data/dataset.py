#!/usr/bin/env python
# -*- coding: utf-8 -*- #
# ==================================================
# File Name:        dataset.py
# Author:           Qingzheng WANG
# Time:             2023/7/4 10:44
# Description:                       
# Function List:    
# ===================================================
from torch.utils.data import Dataset
import os
import librosa


class EdinburghTrainDataset(Dataset):
    """
    Edinburgh dataset for training,
    each noisy speech epoch(source) is corresponding to a clean speech epoch(target),
    when trainer use the dataloader to get the data as source or target,
    it gets the batch of frames(spectrum) of noisy speech and clean speech
    """

    def __init__(self, noisy_speech_dir, clean_speech_dir):
        """

        :param noisy_speech_dir: the path of noisy speech directory
        :param clean_speech_dir: the path of clean speech directory
        """
        super(EdinburghTrainDataset).__init__()
        self.noisy_speech_dir = noisy_speech_dir
        self.clean_speech_dir = clean_speech_dir
        self.uttrs = os.listdir(self.noisy_speech_dir) # get the utterance list
        self.noisy_speech_list = [os.path.join(self.noisy_speech_dir, uttr) for uttr in self.uttrs]
        self.clean_speech_list = [os.path.join(self.clean_speech_dir, uttr) for uttr in self.uttrs]
        self.source = self.get_frames("source")
        self.target = self.get_frames("target")

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        if index < len(self.target) - 1:
            return self.source[index], self.target[index], self.target[index + 1]
        else:
            return self.source[index], self.target[index], self.target[index]

    def get_frames(self, s_or_t):
        frames = []
        if s_or_t == "source":
            l = self.noisy_speech_list
        else:
            l = self.clean_speech_list
        for ns in l:
            ns, sr = librosa.load(ns, sr=16000)
            ns_stft = librosa.stft(ns, n_fft=256, hop_length=32, win_length=256, window='tukey')
            ns_stft = ns_stft.transpose((1, 0)) # the original is (freq, time), transpose to (time, freq)
            frames.extend([ns_stft[i, :].reshape(1, ns_stft.shape[1]) for i in range(ns_stft.shape[0])])
        # reshape to (1, freq, time) below
        frames = [f.reshape(1, f.shape[0], f.shape[1]) for f in frames]
        return frames


# from torch.utils.data import Dataset
# import os
# import librosa
# import torch

# class EdinburghTrainDataset(Dataset):
#     """
#     Edinburgh dataset for training,
#     each noisy speech epoch (source) corresponds to a clean speech epoch (target).
#     """

#     def __init__(self, noisy_speech_dir, clean_speech_dir):
#         super().__init__()
#         self.noisy_speech_dir = noisy_speech_dir
#         self.clean_speech_dir = clean_speech_dir
#         self.uttrs = os.listdir(self.noisy_speech_dir)

#         self.noisy_speech_list = [os.path.join(self.noisy_speech_dir, uttr) for uttr in self.uttrs]
#         self.clean_speech_list = [os.path.join(self.clean_speech_dir, uttr) for uttr in self.uttrs]

#         # Slice STFT to 127 frequency bins to match the model
#         self.source = self.get_frames("source")
#         self.target = self.get_frames("target")

#     def __len__(self):
#         return len(self.source)

#     def __getitem__(self, index):
#         # Returning current frame, target frame, and next frame
#         if index < len(self.target) - 1:
#             return self.source[index], self.target[index], self.target[index + 1]
#         else:
#             return self.source[index], self.target[index], self.target[index]  # fallback

#     def get_frames(self, s_or_t, frame_len=256, hop_len=128):
#         frames = []
#         file_list = self.noisy_speech_list if s_or_t == "source" else self.clean_speech_list

#         for file_path in file_list:
#             waveform, sr = librosa.load(file_path, sr=16000)

#         # Compute STFT
#             stft = librosa.stft(
#             waveform, n_fft=256, hop_length=32, win_length=256, window='tukey'
#             )[1:-1, :]  # shape (127, time)

#             stft = stft.T  # (time, 127)

#         # Chop into fixed-size blocks
#             for start in range(0, stft.shape[0] - frame_len, hop_len):
#                 seg = stft[start:start + frame_len, :]  # (frame_len, 127)

#             # Convert to tensor (1, frame_len, 127)
#                 frames.append(torch.tensor(seg, dtype=torch.float32).unsqueeze(0))

#         return frames

#     # def get_frames(self, s_or_t):
#     #     frames = []
#     #     file_list = self.noisy_speech_list if s_or_t == "source" else self.clean_speech_list

#     #     for file_path in file_list:
#     #         waveform, sr = librosa.load(file_path, sr=16000)

#     #         # Compute STFT
#     #         stft = librosa.stft(waveform, n_fft=256, hop_length=32, win_length=256, window='tukey')

#     #         # Drop DC and Nyquist bins → 127 bins
#     #         stft = stft[1:-1, :]

#     #         # Transpose to (time, freq)
#     #         stft = stft.T

#     #         # Split into frames and add channel dimension
#     #         frames.extend([stft[i, :].reshape(1, stft.shape[1]) for i in range(stft.shape[0])])

#     #     # Final shape for each frame: (1, freq=127, time=1)
#     #     frames = [torch.tensor(f, dtype=torch.float32).reshape(1, f.shape[0], f.shape[1]) for f in frames]
#     #     return frames



# from torch.utils.data import Dataset
# import os
# import librosa
# import torch

# class EdinburghTrainDataset(Dataset):
#     """
#     Streaming dataset: each sample is **one STFT frame**.
#     """

#     def __init__(self, noisy_speech_dir, clean_speech_dir):
#         super().__init__()
#         self.noisy_speech_list = sorted([os.path.join(noisy_speech_dir, f) for f in os.listdir(noisy_speech_dir)])
#         self.clean_speech_list = sorted([os.path.join(clean_speech_dir, f) for f in os.listdir(clean_speech_dir)])

#         self.frames = []  # (file_idx, time_idx)
#         for idx, file_path in enumerate(self.noisy_speech_list):
#             waveform, _ = librosa.load(file_path, sr=16000)
#             stft = librosa.stft(waveform, n_fft=256, hop_length=32, win_length=256, window="tukey")[1:-1, :]
#             for t in range(stft.shape[1]-1):  # up to second-to-last for target+1
#                 self.frames.append((idx, t))

#     def __len__(self):
#         return len(self.frames)

#     def __getitem__(self, idx):
#         file_idx, t = self.frames[idx]

#         noisy_wave, _ = librosa.load(self.noisy_speech_list[file_idx], sr=16000)
#         clean_wave, _ = librosa.load(self.clean_speech_list[file_idx], sr=16000)

#         noisy_stft = librosa.stft(noisy_wave, n_fft=256, hop_length=32, win_length=256, window="tukey")[1:-1, :].T
#         clean_stft = librosa.stft(clean_wave, n_fft=256, hop_length=32, win_length=256, window="tukey")[1:-1, :].T

#         # one frame per sample
#         noisy_frame = noisy_stft[t, :].reshape(1, 1, -1)        # (1, 1, F)
#         clean_frame1 = clean_stft[t, :].reshape(1, 1, -1)
#         clean_frame2 = clean_stft[t+1, :].reshape(1, 1, -1)     # next frame

#         # convert to complex
#         noisy_frame = torch.tensor(noisy_frame, dtype=torch.complex64)
#         clean_frame1 = torch.tensor(clean_frame1, dtype=torch.complex64)
#         clean_frame2 = torch.tensor(clean_frame2, dtype=torch.complex64)

#         return noisy_frame, clean_frame1, clean_frame2
