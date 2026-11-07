import torch
from torch import nn
from torch.nn import functional as F


class SimpleLinear(nn.Module):
    """Linear classifier that returns the framework's standard logits mapping."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, nonlinearity="linear")
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, input):
        return {"logits": F.linear(input, self.weight, self.bias)}
