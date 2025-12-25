import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_H, IMAGE_W, INPUT_CHANNELS = 32, 32, 3
NUMBER_OF_CLASSES = 10


class Net_v1(nn.Module):
    # Basic conv->pool->relu 32x32 -> 1x1
    # Test score: 64.13 %

    def __init__(self):
        super(Net_v1, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv5(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v2(nn.Module):
    # Same as V1 but double conv layers in each block
    # Test score: 60.84 %

    def __init__(self):
        super(Net_v2, self).__init__()

        base_width = 8

        # Block 1: 3->8->8
        self.conv1a = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.conv1b = nn.Conv2d(base_width, base_width, 3, 1, 1)

        # Block 2: 8->16->16
        self.conv2a = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.conv2b = nn.Conv2d(base_width * 2, base_width * 2, 3, 1, 1)

        # Block 3: 16->32->32
        self.conv3a = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.conv3b = nn.Conv2d(base_width * 4, base_width * 4, 3, 1, 1)

        # Block 4: 32->64->64
        self.conv4a = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.conv4b = nn.Conv2d(base_width * 8, base_width * 8, 3, 1, 1)

        # Block 5: 64->128->128
        self.conv5a = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.conv5b = nn.Conv2d(base_width * 16, base_width * 16, 3, 1, 1)

        # Final classification layer
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        # Block 1
        x = self.conv1a(x)
        x = F.relu(x)
        x = self.conv1b(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 2
        x = self.conv2a(x)
        x = F.relu(x)
        x = self.conv2b(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 3
        x = self.conv3a(x)
        x = F.relu(x)
        x = self.conv3b(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 4
        x = self.conv4a(x)
        x = F.relu(x)
        x = self.conv4b(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 5
        x = self.conv5a(x)
        x = F.relu(x)
        x = self.conv5b(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Classification
        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v3(nn.Module):
    # Same as V1 but add batch norm layers after conv
    # Test score: 67.61 %

    def __init__(self):
        super(Net_v3, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(base_width * 2)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(base_width * 4)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(base_width * 8)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.bn5 = nn.BatchNorm2d(base_width * 16)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v4(nn.Module):
    # Same as V1 but 3x3 conv replaced with 1x3 conv + 3x1 conv
    # Test score: 54.82 %

    def __init__(self):
        super(Net_v4, self).__init__()

        base_width = 8

        # Block 1: INPUT_CHANNELS -> base_width
        self.conv1_vertical = nn.Conv2d(INPUT_CHANNELS, base_width, (3, 1), 1, (1, 0))
        self.conv1_horizontal = nn.Conv2d(base_width, base_width, (1, 3), 1, (0, 1))

        # Block 2: base_width -> base_width * 2
        self.conv2_vertical = nn.Conv2d(base_width, base_width * 2, (3, 1), 1, (1, 0))
        self.conv2_horizontal = nn.Conv2d(base_width * 2, base_width * 2, (1, 3), 1, (0, 1))

        # Block 3: base_width * 2 -> base_width * 4
        self.conv3_vertical = nn.Conv2d(base_width * 2, base_width * 4, (3, 1), 1, (1, 0))
        self.conv3_horizontal = nn.Conv2d(base_width * 4, base_width * 4, (1, 3), 1, (0, 1))

        # Block 4: base_width * 4 -> base_width * 8
        self.conv4_vertical = nn.Conv2d(base_width * 4, base_width * 8, (3, 1), 1, (1, 0))
        self.conv4_horizontal = nn.Conv2d(base_width * 8, base_width * 8, (1, 3), 1, (0, 1))

        # Block 5: base_width * 8 -> base_width * 16
        self.conv5_vertical = nn.Conv2d(base_width * 8, base_width * 16, (3, 1), 1, (1, 0))
        self.conv5_horizontal = nn.Conv2d(base_width * 16, base_width * 16, (1, 3), 1, (0, 1))

        # Final classification layer
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        # Block 1
        x = self.conv1_vertical(x)
        x = F.relu(x)
        x = self.conv1_horizontal(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 2
        x = self.conv2_vertical(x)
        x = F.relu(x)
        x = self.conv2_horizontal(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 3
        x = self.conv3_vertical(x)
        x = F.relu(x)
        x = self.conv3_horizontal(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 4
        x = self.conv4_vertical(x)
        x = F.relu(x)
        x = self.conv4_horizontal(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 5
        x = self.conv5_vertical(x)
        x = F.relu(x)
        x = self.conv5_horizontal(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Classification
        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v5(nn.Module):
    # Same as V1 but max pooling replaced with strided conv
    # Test score: 55.16 %

    def __init__(self):
        super(Net_v5, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, stride=2, padding=1)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = F.relu(x)

        x = self.conv3(x)
        x = F.relu(x)

        x = self.conv4(x)
        x = F.relu(x)

        x = self.conv5(x)
        x = F.relu(x)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v6(nn.Module):
    # Same as V1 but max pooling replaced with average pooling
    # Test score: 58.98 %

    def __init__(self):
        super(Net_v6, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv2(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv3(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv4(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv5(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v7(nn.Module):
    # Same as V1 but with parallel branches (3x3 + 1x1 convs per block)
    # Test score: 64.14 %

    def __init__(self):
        super(Net_v7, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

        self.pr1 = nn.Conv2d(INPUT_CHANNELS, base_width, 1)
        self.pr2 = nn.Conv2d(base_width, base_width * 2, 1)
        self.pr3 = nn.Conv2d(base_width * 2, base_width * 4, 1)
        self.pr4 = nn.Conv2d(base_width * 4, base_width * 8, 1)
        self.pr5 = nn.Conv2d(base_width * 8, base_width * 16, 1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.pr1(x)
        x = x1 + x2
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x1 = self.conv2(x)
        x2 = self.pr2(x)
        x = x1 + x2
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x1 = self.conv3(x)
        x2 = self.pr3(x)
        x = x1 + x2
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x1 = self.conv4(x)
        x2 = self.pr4(x)
        x = x1 + x2
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x1 = self.conv5(x)
        x2 = self.pr5(x)
        x = x1 + x2
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v8(nn.Module):
    # Same as V1 but with depthwise separable convolutions
    # Test score: 53.94 %

    def __init__(self):
        super(Net_v8, self).__init__()

        base_width = 8

        # Depthwise separable convolutions: depthwise + pointwise
        # Block 1: 3->8
        self.dw1 = nn.Conv2d(INPUT_CHANNELS, INPUT_CHANNELS, 3, 1, 1, groups=INPUT_CHANNELS)
        self.pw1 = nn.Conv2d(INPUT_CHANNELS, base_width, 1, 1, 0)

        # Block 2: 8->16
        self.dw2 = nn.Conv2d(base_width, base_width, 3, 1, 1, groups=base_width)
        self.pw2 = nn.Conv2d(base_width, base_width * 2, 1, 1, 0)

        # Block 3: 16->32
        self.dw3 = nn.Conv2d(base_width * 2, base_width * 2, 3, 1, 1, groups=base_width * 2)
        self.pw3 = nn.Conv2d(base_width * 2, base_width * 4, 1, 1, 0)

        # Block 4: 32->64
        self.dw4 = nn.Conv2d(base_width * 4, base_width * 4, 3, 1, 1, groups=base_width * 4)
        self.pw4 = nn.Conv2d(base_width * 4, base_width * 8, 1, 1, 0)

        # Block 5: 64->128
        self.dw5 = nn.Conv2d(base_width * 8, base_width * 8, 3, 1, 1, groups=base_width * 8)
        self.pw5 = nn.Conv2d(base_width * 8, base_width * 16, 1, 1, 0)

        # Final classification
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        # Block 1: Depthwise + Pointwise
        x = self.dw1(x)
        x = self.pw1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 2: Depthwise + Pointwise
        x = self.dw2(x)
        x = self.pw2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 3: Depthwise + Pointwise
        x = self.dw3(x)
        x = self.pw3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 4: Depthwise + Pointwise
        x = self.dw4(x)
        x = self.pw4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 5: Depthwise + Pointwise
        x = self.dw5(x)
        x = self.pw5(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Classification
        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v9(nn.Module):
    # Same as V1 but with reduce channels with 1x1 conv followed by 3x3 conv
    # Test score: 50.73 %

    def __init__(self):
        super(Net_v9, self).__init__()

        base_width = 8

        self.pr1 = nn.Conv2d(INPUT_CHANNELS, base_width // 2, 1)
        self.conv1 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)

        self.pr2 = nn.Conv2d(base_width, base_width // 2, 1)
        self.conv2 = nn.Conv2d(base_width // 2, base_width * 2, 3, 1, 1)
        
        self.pr3 = nn.Conv2d(base_width * 2, base_width, 1)
        self.conv3 = nn.Conv2d(base_width, base_width * 4, 3, 1, 1)
        
        self.pr4 = nn.Conv2d(base_width * 4, base_width * 2, 1)
        self.conv4 = nn.Conv2d(base_width * 2, base_width * 8, 3, 1, 1)
        
        self.pr5 = nn.Conv2d(base_width * 8, base_width * 4, 1)
        self.conv5 = nn.Conv2d(base_width * 4, base_width * 16, 3, 1, 1)
        
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.pr1(x)
        x = F.relu(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr2(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr3(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr4(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr5(x)
        x = F.relu(x)
        x = self.conv5(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v10(nn.Module):
    # Same as V9 but same width in each block
    # Test score: 58.61 %

    def __init__(self):
        super(Net_v10, self).__init__()

        base_width = 32

        self.pr1 = nn.Conv2d(INPUT_CHANNELS, base_width // 2, 1)
        self.conv1 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)

        self.pr2 = nn.Conv2d(base_width, base_width // 2, 1)
        self.conv2 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)
        
        self.pr3 = nn.Conv2d(base_width, base_width // 2, 1)
        self.conv3 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)
        
        self.pr4 = nn.Conv2d(base_width, base_width // 2, 1)
        self.conv4 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)
        
        self.pr5 = nn.Conv2d(base_width, base_width // 2, 1)
        self.conv5 = nn.Conv2d(base_width // 2, base_width, 3, 1, 1)
        
        self.conv6 = nn.Conv2d(base_width, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.pr1(x)
        x = F.relu(x)
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr2(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr3(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr4(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.pr5(x)
        x = F.relu(x)
        x = self.conv5(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v11(nn.Module):
    # Same as V1 but add batch norm layers and avr pooling
    # Test score: 67.61 %

    def __init__(self):
        super(Net_v11, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(base_width * 2)
        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(base_width * 4)
        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(base_width * 8)
        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.bn5 = nn.BatchNorm2d(base_width * 16)
        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x


class Net_v12(nn.Module):
    # Same as V1 but add batch norm layers, avg pooling, and dropout for regularization
    # Test score: TBD

    def __init__(self, dropout_rate=0.2):
        super(Net_v12, self).__init__()

        base_width = 8

        self.conv1 = nn.Conv2d(INPUT_CHANNELS, base_width, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.dropout1 = nn.Dropout2d(dropout_rate)

        self.conv2 = nn.Conv2d(base_width, base_width * 2, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(base_width * 2)
        self.dropout2 = nn.Dropout2d(dropout_rate)

        self.conv3 = nn.Conv2d(base_width * 2, base_width * 4, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(base_width * 4)
        self.dropout3 = nn.Dropout2d(dropout_rate)

        self.conv4 = nn.Conv2d(base_width * 4, base_width * 8, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(base_width * 8)
        self.dropout4 = nn.Dropout2d(dropout_rate)

        self.conv5 = nn.Conv2d(base_width * 8, base_width * 16, 3, 1, 1)
        self.bn5 = nn.BatchNorm2d(base_width * 16)
        self.dropout5 = nn.Dropout2d(dropout_rate)

        self.conv6 = nn.Conv2d(base_width * 16, NUMBER_OF_CLASSES, 1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout3(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.dropout4(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv5(x)
        x = self.bn5(x)
        x = F.relu(x)
        x = self.dropout5(x)
        x = F.avg_pool2d(x, 2)

        x = self.conv6(x)
        x = torch.flatten(x, 1)

        x = F.log_softmax(x, dim=1)

        return x