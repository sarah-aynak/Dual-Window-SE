#!/usr/bin/env python
# -*- coding: utf-8 -*- #
# ==================================================
# File Name:        loss.py
# Author:           Qingzheng WANG
# Time:             2023/7/4 11:50
# Description:      define loss functions
# ===================================================


import torch

# def l_ri_mag(y16_pred, y16_true):
#     """
#     loss function for every 16ms frames
#     :param y16_pred: 16ms spectrum, predicted current frame
#     :param y16_true: 16ms spectrum, current frame
#     :param opt: train.yaml, configure
#     :return: loss
#     """
#     a = torch.norm(y16_pred.real-y16_true.real, p=1, dim=-1)
#     b = torch.norm(y16_pred.imag-y16_true.imag, p=1, dim=-1)
#     c = torch.norm(torch.sqrt(torch.square(y16_pred.real)+torch.square(y16_pred.imag))
#                    -torch.abs(y16_true), p=1, dim=-1)
#     return (a + b + c).reshape(a.shape[0])


# def l_wav_mag(y4_oa_pred, y4_oa_true):
#     """
#     loss function for the current 4ms frame
#     overlap-added with the predicted future 4ms frame(s)
#     :param y4_oa_pred: 4ms current wav overlap-add with the predicted future 4ms wav(s)
#     :param y4_oa_true: the original place wav
#     :param opt: train.yaml, configure
#     :return: loss
#     """
#     a = torch.norm(y4_oa_pred - y4_oa_true, p=1, dim=-1)
#     b = torch.norm(torch.stft(y4_oa_pred, n_fft=64, hop_length=32,
#                               win_length=64, window=torch.hann_window(64).cuda(),
#                               return_complex=True).abs()-
#                    torch.stft(y4_oa_true, n_fft=64, hop_length=32,
#                               win_length=64, window=torch.hann_window(64).cuda(),
#                               return_complex=True).abs(), p=1, dim=-1)
#     return a + b

#!/usr/bin/env python
# -*- coding: utf-8 -*- #
# ==================================================
# File Name:        loss.py
# Author:           Qingzheng WANG
# Time:             2023/7/4 11:50
# Description:      define loss functions
# ===================================================

# import torch

# _debug_counter = {"wav_mag": 0}  # global counter for debug prints


# def l_ri_mag(y16_pred, y16_true):
#     """
#     loss function for every 16ms frames
#     :param y16_pred: 16ms spectrum, predicted current frame
#     :param y16_true: 16ms spectrum, current frame
#     :return: loss
#     """
#     a = torch.norm(y16_pred.real - y16_true.real, p=1, dim=-1)
#     b = torch.norm(y16_pred.imag - y16_true.imag, p=1, dim=-1)
#     c = torch.norm(
#         torch.sqrt(torch.square(y16_pred.real) + torch.square(y16_pred.imag))
#         - torch.abs(y16_true),
#         p=1,
#         dim=-1,
#     )
#     return (a + b + c).reshape(a.shape[0])


# def _flatten_waveform(x: torch.Tensor) -> torch.Tensor:
#     """
#     Ensure input is shaped [B, T] before STFT.
#     Handles [B, 1, 1, T], [B, 1, T], or [B, T].
#     """
#     if x.ndim > 2:
#         x = x.view(x.size(0), -1)  # flatten all but batch
#     return x


# def l_wav_mag(y4_oa_pred: torch.Tensor, y4_oa_true: torch.Tensor) -> torch.Tensor:
#     """
#     loss function for the current 4ms frame
#     overlap-added with the predicted future 4ms frame(s)
#     :param y4_oa_pred: 4ms current wav overlap-add with the predicted future 4ms wav(s)
#     :param y4_oa_true: the original place wav
#     :return: loss
#     """
#     global _debug_counter

#     # Reshape to [B, T]
#     y4_oa_pred = _flatten_waveform(y4_oa_pred)
#     y4_oa_true = _flatten_waveform(y4_oa_true)

#     # Hann window
#     window = torch.hann_window(64, device=y4_oa_pred.device)

#     # Time-domain L1
#     a = torch.norm(y4_oa_pred - y4_oa_true, p=1, dim=-1)

#     # Frequency-domain L1
#     spec_pred = torch.stft(
#         y4_oa_pred, n_fft=64, hop_length=32,
#         win_length=64, window=window, return_complex=True
#     ).abs()
#     spec_true = torch.stft(
#         y4_oa_true, n_fft=64, hop_length=32,
#         win_length=64, window=window, return_complex=True
#     ).abs()

#     b = torch.norm(spec_pred - spec_true, p=1, dim=(-2, -1))

#     # Debug log (only first 2 calls)
#     if _debug_counter["wav_mag"] < 2:
#         print("[DEBUG:l_wav_mag]")
#         print(f"  y4_oa_pred shape (flattened): {tuple(y4_oa_pred.shape)}")
#         print(f"  y4_oa_true shape (flattened): {tuple(y4_oa_true.shape)}")
#         print(f"  spec_pred shape: {tuple(spec_pred.shape)}")
#         print(f"  spec_true shape: {tuple(spec_true.shape)}")
#         print(f"  a shape: {tuple(a.shape)}")
#         print(f"  b shape: {tuple(b.shape)}")
#         _debug_counter["wav_mag"] += 1

#     return a + b


import torch

_debug_counter = {"wav_mag": 0}


def _flatten_waveform(x: torch.Tensor) -> torch.Tensor:
    if x.ndim > 2:
        x = x.reshape(x.size(0), -1).clone()
    return x

def l_ri_mag(y16_pred, y16_true):
    a = torch.norm(y16_pred.real - y16_true.real, p=1, dim=-1)
    b = torch.norm(y16_pred.imag - y16_true.imag, p=1, dim=-1)
    c = torch.norm(
        torch.sqrt(torch.square(y16_pred.real) + torch.square(y16_pred.imag))
        - torch.abs(y16_true),
        p=1,
        dim=-1,
    )
    return (a + b + c).reshape(a.shape[0])

def l_wav_mag(y4_oa_pred: torch.Tensor, y4_oa_true: torch.Tensor) -> torch.Tensor:
    """
    Loss function for the current 4ms frame overlap-added with predicted future frames,
    handling complex tensors correctly.
    """
    global _debug_counter

    # Flatten waveform if needed
    y4_oa_pred = _flatten_waveform(y4_oa_pred)
    y4_oa_true = _flatten_waveform(y4_oa_true)

    # Hann window
    window = torch.hann_window(64, device=y4_oa_pred.device)

    # Time-domain L1 loss
    a = torch.norm((y4_oa_pred - y4_oa_true).abs(), p=1, dim=-1)

    # Frequency-domain L1 loss (handle complex tensors)
    spec_pred = torch.stft(
        y4_oa_pred, n_fft=64, hop_length=32,
        win_length=64, window=window, return_complex=True
    )

    spec_true = torch.stft(
        y4_oa_true, n_fft=64, hop_length=32,
        win_length=64, window=window, return_complex=True
    )

    # Magnitude loss
    mag_pred = spec_pred.abs()
    mag_true = spec_true.abs()
    b = torch.norm((mag_pred - mag_true).abs(), p=1, dim=(-2, -1))

    # Debug prints (only first two calls)
    if _debug_counter["wav_mag"] < 2:
        print("[DEBUG:l_wav_mag]")
        print(f"  y4_oa_pred shape (flattened): {tuple(y4_oa_pred.shape)}")
        print(f"  y4_oa_true shape (flattened): {tuple(y4_oa_true.shape)}")
        print(f"  spec_pred shape: {tuple(spec_pred.shape)}")
        print(f"  spec_true shape: {tuple(spec_true.shape)}")
        print(f"  a shape: {tuple(a.shape)}")
        print(f"  b shape: {tuple(b.shape)}")
        _debug_counter["wav_mag"] += 1

    return (a + b).mean()
