# #!/usr/bin/env python
# # -*- coding: utf-8 -*- #
# # ==================================================
# # File Name:        ComplexLSTM.py
# # Author:           Qingzheng WANG
# # Time:             2023/7/5 15:56
# # Description:                       
# # Function List:    
# # ===================================================

import torch
import torch.nn as nn
from torch import stack

class ComplexLSTM(nn.Module):
  def __init__(self, in_channels, hidden_size, num_layers):
    super(ComplexLSTM, self).__init__()
    self.in_channels = in_channels
    self.hidden_size = hidden_size
    self.num_layers = num_layers


    self.re_LSTM = nn.LSTM(self.in_channels, self.hidden_size,
                           self.num_layers, batch_first=True, proj_size=1)
    self.im_LSTM = nn.LSTM(self.in_channels, self.hidden_size,
                           self.num_layers, batch_first=True, proj_size=1)


  # def forward(self, x):
  #       x_re = x[..., 0].real
  #       x_re = torch.unsqueeze(x_re, -1)
  #       x_im = x[..., 0].imag
  #       x_im = torch.unsqueeze(x_im, -1)

  #       out_re1, (hn_re1, cn_re1) =  self.re_LSTM(x_re)
  #       out_re2, (hn_re2, cn_re2) =  self.im_LSTM(x_im)
  #       out_re = out_re1 - out_re2
  #       # hn_re  = hn_re1  - hn_re2
  #       # cn_re  = cn_re1  - cn_re2

  #       out_im1, (hn_im1, cn_im1) =  self.re_LSTM(x_re)
  #       out_im2, (hn_im2, cn_im2) =  self.im_LSTM(x_im)
  #       out_im = out_im1 + out_im2
  #       # hn_im  = hn_im1  + hn_im2
  #       # cn_im  = cn_im1  + cn_im2

  #       out = torch.complex(out_re, out_im)
  #       # hn = stack([hn_re, hn_im], -1)
  #       # cn = stack([cn_re, cn_im], -1)

  #       return out
  # def forward(self, x):
  #   x_re = x[..., 0].real.clone()  # clone for safety
  #   x_re = torch.unsqueeze(x_re, -1)
  #   x_im = x[..., 0].imag.clone()
  #   x_im = torch.unsqueeze(x_im, -1)

  #   out_re1, (hn_re1, cn_re1) = self.re_LSTM(x_re)
  #   out_re2, (hn_re2, cn_re2) = self.im_LSTM(x_im)
  #   out_re = torch.sub(out_re1, out_re2)  # out-of-place subtraction

  #   out_im1, (hn_im1, cn_im1) = self.re_LSTM(x_re)
  #   out_im2, (hn_im2, cn_im2) = self.im_LSTM(x_im)
  #   out_im = torch.add(out_im1, out_im2)  # out-of-place addition

  #   out = torch.complex(out_re, out_im)

  #   return out

  def forward(self, x):
    # Make safe copies of real/imag parts (avoid views)
    # Expect x shape: (batch, channel, time*freq) or similar; original code uses x[..., 0]
    x_re = x[..., 0].real.clone()   # <- important
    x_re = torch.unsqueeze(x_re, -1)  # shape (batch, seq_len, 1)
    x_im = x[..., 0].imag.clone()   # <- important
    x_im = torch.unsqueeze(x_im, -1)

    # Run through LSTMs (out, (hn, cn))
    out_re1, _ = self.re_LSTM(x_re)
    out_re2, _ = self.im_LSTM(x_im)
    # out_re: out-of-place subtraction
    out_re = torch.sub(out_re1, out_re2)

    out_im1, _ = self.re_LSTM(x_re)
    out_im2, _ = self.im_LSTM(x_im)
    out_im = torch.add(out_im1, out_im2)

    # build complex output
    out = torch.complex(out_re, out_im)
    return out



# class ComplexLSTM(nn.Module):
#     def __init__(self, in_channels, hidden_size, num_layers):
#         super(ComplexLSTM, self).__init__()
#         self.in_channels = in_channels
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers

#         # Separate LSTMs for real and imaginary parts
#         self.re_LSTM = nn.LSTM(
#             input_size=self.in_channels,
#             hidden_size=self.hidden_size,
#             num_layers=self.num_layers,
#             batch_first=True
#         )
#         self.im_LSTM = nn.LSTM(
#             input_size=self.in_channels,
#             hidden_size=self.hidden_size,
#             num_layers=self.num_layers,
#             batch_first=True
#         )

#     def forward(self, x):
#         """
#         x: (batch, channels, seq_len)
#         """
#         if torch.is_complex(x):
#             x_re = x.real
#             x_im = x.imag
#         else:
#             x_re = x
#             x_im = torch.zeros_like(x)

#         # Permute: (B, C, seq_len) → (B, seq_len, C) for LSTM
#         x_re = x_re.permute(0, 2, 1)
#         x_im = x_im.permute(0, 2, 1)

#         # Run LSTMs only once
#         out_re, _ = self.re_LSTM(x_re)  # Real part
#         out_im, _ = self.im_LSTM(x_im)  # Imag part

#         # Combine outputs using complex arithmetic rules
#         real_part = out_re - out_im
#         imag_part = out_re + out_im

#         # Combine into complex tensor
#         out = torch.complex(real_part, imag_part)

#         # Permute back: (B, seq_len, C) → (B, C, seq_len)
#         out = out.permute(0, 2, 1)

#         return out
