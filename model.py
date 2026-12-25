"""The small CNN used in this project (shared by the notebook and the demo app)."""
import torch.nn as nn

CLASSES = ["Crazing", "Inclusion", "Patches", "Pitted", "Rolled", "Scratches"]
IMG_SIZE = 128


def conv_block(in_ch, out_ch):
    """Find patterns (conv) -> stabilise (batch norm) -> non-linearity -> halve the size (pool)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=6, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(   # input:  1 x 128 x 128
            conv_block(1, 16),           #        16 x  64 x  64
            conv_block(16, 32),          #        32 x  32 x  32
            conv_block(32, 64),          #        64 x  16 x  16
            conv_block(64, 128),         #       128 x   8 x   8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)      # average each of the 128 maps to one number
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))
