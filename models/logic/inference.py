"""Build the single-reference inference graph from loaded bot checkpoints."""
import torch
from torch import nn


class FixedModulation(nn.Module):
    def __init__(self, layer, code):
        super().__init__()
        weight = layer._compute_weight(layer.weight * layer.wscale, code, 1)
        self.conv = nn.Conv2d(layer.in_c, layer.out_c, layer.ksize,
                              padding=layer.padding, bias=False, device='meta')
        self.conv.weight = nn.Parameter(layer._reshape_weight(weight, 1).contiguous(), requires_grad=False)
        self.bias = layer.bias
        self.activate = layer.activate
        self.scale = float(layer.activate_scale)

    def forward(self, x):
        x = self.conv(x) + self.bias.view(1, -1, 1, 1)
        return self.activate(x) * self.scale


class Residual(nn.Sequential):
    def forward(self, x):
        return super().forward(x) + x


@torch.no_grad()
def fixed_model(generator, alias, reference):
    """Consume the two loaded networks, adjusting the alias decoder in place."""
    decoder = generator.RGBDec
    codes = generator.MLP(generator.PBEnc(reference)).chunk(8, dim=1)
    # RGBDecoder.forward uses mod_conv_1 once, then mod_conv_2 seven times.
    layers = [FixedModulation(decoder.mod_conv_1 if i == 0 else decoder.mod_conv_2, code)
              for i, code in enumerate(codes)]
    blocks = [Residual(*layers[i:i+2]) for i in range(0, 8, 2)]

    # PIL nearest 4:1 keeps centers 2, 6, 10, ... . The 7x7 kernel therefore
    # needs one reflected pixel before and two after each image dimension.
    final = alias.RGBDec.conv_3
    final.pad = nn.ReflectionPad2d((1, 2, 1, 2))
    final.conv.stride = (4, 4)
    return nn.Sequential(generator.RGBEnc, *blocks, decoder.upsample_block1,
                         decoder.conv_1, decoder.upsample_block2, decoder.conv_2,
                         decoder.conv_3, alias).eval()
