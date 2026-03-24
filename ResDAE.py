import torch
# 脉冲波
import torch.nn as nn
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)  # 保证宽度不变
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)  # 保证宽度不变
        self.bn2 = nn.BatchNorm1d(out_channels)
        # 如果输入和输出的通道数不一致，我们需要使用1x1卷积来调整输入的形状
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1,
                                  padding=0) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x += self.shortcut(identity)  # 残差连接
        return x

class ResDAE(nn.Module):
    def __init__(self):
        super(ResDAE, self).__init__()

        self.model1 = nn.Sequential(
            ResidualBlock(1, 16),  # 输入通道1，输出通道16
            ResidualBlock(16, 32),  # 输入通道16，输出通道32
            ResidualBlock(32, 64),  # 输入通道32，输出通道64
        )

        # 转置卷积
        self.model2 = nn.Sequential(
            nn.ConvTranspose1d(64, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, out_channels=1, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(1),
        )

    def forward(self, input):
        x = self.model1(input)
        x = self.model2(x)
        return x


# 测试模型结构
if __name__ == "__main__":
    input_data = torch.randn(50, 1, 512)  # batch_size=50, seq_length=512
    model = ResDAE()
    output = model(input_data)
    print(f"Final output shape: {output.shape}")  # (50, 1, 512)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")




