import torch
import torch.nn as nn
import torch.nn.functional as F

class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.sign(input)
        out[out == 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input[0].ge(1)] = 0
        grad_input[input[0].le(-1)] = 0
        return grad_input


def _sign_no_zero(input):
    out = torch.sign(input)
    out[out == 0] = 1.0
    return out


def _centered_weight_stats(weight, dims, *, keepdim=True):
    mean = weight.mean(dim=dims, keepdim=keepdim)
    centered = weight - mean
    alpha = centered.abs().mean(dim=dims, keepdim=keepdim)
    return mean, centered, alpha


def _reset_binary_scale(scale, weight, dims):
    with torch.no_grad():
        _, _, alpha = _centered_weight_stats(weight, dims)
        scale.copy_(alpha.clamp_min(1e-4))


def _set_binary_direct(module, enabled, dims):
    module.direct = enabled
    module._fixed_weight = None
    if enabled:
        with torch.no_grad():
            mean = module.weight.mean(dim=dims, keepdim=True)
            module.weight.copy_(_sign_no_zero(module.weight - mean))
        module.weight.requires_grad_(False)
    else:
        module.weight.requires_grad_(True)


def _fixed_binary_weight(module):
    if module.direct:
        scale = module.scale.abs()
        if not getattr(module, "direct_scale_grad", True):
            scale = scale.detach()
        return module.weight * scale
    if module._fixed_weight is None:
        with torch.no_grad():
            module._fixed_weight = module.bin_weight().detach()
    return module._fixed_weight


def _scaled_binary_weight(module, dims):
    mean, w_centered, alpha = _centered_weight_stats(module.weight, dims)
    alpha = module.scale.abs() if module.direct else alpha.detach()
    bw = SignSTE.apply(w_centered)
    return bw * alpha


class RSign2d(nn.Module):
    """
    Channel-wise learnable activation threshold.
    """
    def __init__(self, channels):
        super().__init__()
        self.threshold = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        return SignSTE.apply(x - self.threshold)


class RPReLU2d(nn.Module):
    """
    ReActNet-style shifted PReLU for binary feature distribution correction.
    """
    def __init__(self, channels):
        super().__init__()
        self.shift_in = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.prelu = nn.PReLU(channels)
        self.shift_out = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        return self.prelu(x - self.shift_in) + self.shift_out


class BinaryConv2d(nn.Conv2d):
    """
    Conv2d layer with Binary weights {-1, 1}.
    """
    def __init__(self, *args, **kwargs):
        super(BinaryConv2d, self).__init__(*args, **kwargs)
        self.scale = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
        self.direct = False
        self.direct_scale_grad = True
        self._fixed_weight = None
        self.reset_scale()

    def reset_scale(self):
        _reset_binary_scale(self.scale, self.weight, dims=(1, 2, 3))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._fixed_weight = None
        else:
            self.fixed_weight()
        return self

    def set_direct(self, enabled=True, *, scale_grad=True):
        self.direct_scale_grad = scale_grad
        _set_binary_direct(self, enabled, dims=(1, 2, 3))

    def fixed_weight(self):
        return _fixed_binary_weight(self)
                
    def bin_weight(self):
        return _scaled_binary_weight(self, dims=(1, 2, 3))

    def forward(self, input):
        if self.direct:
            out = F.conv2d(
                input,
                self.weight,
                None,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
            scale = self.scale.abs()
            if not self.direct_scale_grad:
                scale = scale.detach()
            out = out * scale.view(1, -1, 1, 1)
            if self.bias is not None:
                out = out + self.bias.view(1, -1, 1, 1)
            return out

        if not self.training:
            bw = self.fixed_weight()
            return F.conv2d(input, bw, self.bias, self.stride,
                            self.padding, self.dilation, self.groups)

        # Shadow weight clamping to keep weights within effective STE range
        if self.training:
            self.weight.data.clamp_(-1.5, 1.5)
            
        bw = self.bin_weight()
        return F.conv2d(input, bw, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)


class BinaryLinear(nn.Linear):
    """
    Linear layer with Binary weights {-1, 1}.
    """
    def __init__(self, *args, **kwargs):
        super(BinaryLinear, self).__init__(*args, **kwargs)
        self.scale = nn.Parameter(torch.ones(self.out_features, 1))
        self.direct = False
        self.direct_scale_grad = True
        self._fixed_weight = None
        self.reset_scale()

    def reset_scale(self):
        _reset_binary_scale(self.scale, self.weight, dims=1)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._fixed_weight = None
        else:
            self.fixed_weight()
        return self

    def set_direct(self, enabled=True, *, scale_grad=True):
        self.direct_scale_grad = scale_grad
        _set_binary_direct(self, enabled, dims=1)

    def fixed_weight(self):
        return _fixed_binary_weight(self)
                
    def bin_weight(self):
        return _scaled_binary_weight(self, dims=1)

    def forward(self, input):
        if self.direct:
            out = F.linear(input, self.weight, None)
            scale = self.scale.abs()
            if not self.direct_scale_grad:
                scale = scale.detach()
            out = out * scale.view(1, -1)
            if self.bias is not None:
                out = out + self.bias
            return out

        if not self.training:
            bw = self.fixed_weight()
            return F.linear(input, bw, self.bias)

        if self.training:
            self.weight.data.clamp_(-1.5, 1.5)
            
        bw = self.bin_weight()
        return F.linear(input, bw, self.bias)


def configure_binary_layers_for_ising(model, enabled=True, *, scale_grad=True):
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            module.set_direct(enabled, scale_grad=scale_grad)


def iter_binary_weight_parameters(model):
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            yield module.weight


def iter_binary_scale_parameters(model):
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            yield module.scale

def asymmetric_quantize(x, bits=8):
    """
    Asymmetric quantization for activations (BNext style).
    Maps [min, max] to [0, 2^bits-1].
    """
    if bits == 32: return x
    min_val = x.min()
    max_val = x.max()
    alpha = (max_val - min_val).detach()
    delta = 1e-8
    
    x_norm = (x - min_val) / (alpha + delta)
    s = (2**bits - 1)
    x_q = torch.round(x_norm * s) / s
    # STE: gradient flows through the round
    x_q = x + (x_q * alpha + min_val - x).detach()
    return x_q

class QuantizeINT8Conv2d(nn.Conv2d):
    """
    Conv2d with strict BNext-style 8-bit quantization:
    - Dynamic Weight Scaling & Symmetric Normalization
    - Asymmetric Activation Quantization
    """
    def __init__(self, *args, **kwargs):
        super(QuantizeINT8Conv2d, self).__init__(*args, **kwargs)
        
    def get_quantized_weight(self):
        # 1. BNext Multi-level scaling
        # scaling_factor = 2 * mean(|W|)
        W = self.weight
        scaling_factor = 2.0 * torch.mean(torch.abs(W), dim=(1, 2, 3), keepdim=True).detach()
        W_norm = W / (scaling_factor + 1e-8)
        
        # 2. Dynamic Symmetric clipping
        # Find max of normalized weight per channel
        max_val = torch.amax(torch.abs(W_norm), dim=(1, 2, 3), keepdim=True).detach()
        step_size = 127.0 / (max_val + 1e-8)
        
        # 3. Rounding with STE
        W_q_norm = torch.round(W_norm * step_size) / step_size
        W_q = W_q_norm * scaling_factor
        
        if self.training:
            return W + (W_q - W).detach()
        return W_q

    def forward(self, input):
        # 8-bit Activation Quantization (BNext stem/head standard)
        if self.training:
            input = asymmetric_quantize(input, bits=8)
            
        wq = self.get_quantized_weight()
        return F.conv2d(input, wq, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

class MNISTTinyCNN(nn.Module):
    """
    A ridiculously small BNN for fast software Ising simulation validation.
    Uses basic CNN blocks, Residual connections, and FP32 layers at both ends.
    """
    def __init__(self, num_classes=10, stem_dropout=0.08, head_dropout=0.2):
        super(MNISTTinyCNN, self).__init__()
        # Input 28x28. Updated to INT8 Fixed-Point for Ising acceleration.
        self.conv1 = QuantizeINT8Conv2d(1, 16, kernel_size=3, padding=1, bias=False) 
        self.bn1 = nn.BatchNorm2d(16)
        # Keep dropout on the higher-precision path so it regularizes feature
        # formation without perturbing the binary convolution weights directly.
        self.stem_drop = nn.Dropout2d(p=stem_dropout)
        
        # Block 1: Binary Conv with Residual (Dimensions remain 16x28x28)
        self.conv2 = BinaryConv2d(16, 16, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)
        self.add_bn2 = nn.BatchNorm2d(16)
        self.act2 = RSign2d(16)
        self.prelu2 = RPReLU2d(16)
        self.skip_scale2 = 0.5
        
        self.pool1 = nn.AvgPool2d(2) # 14x14
        
        # Block 2: Binary Conv with Channel Expansion Residual (16 -> 32)
        self.conv3 = BinaryConv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(32)
        self.add_bn3 = nn.BatchNorm2d(32)
        self.act3 = RSign2d(16)
        self.prelu3 = RPReLU2d(32)
        self.skip_scale3 = 0.5
        
        # 1x1 FP32 Convolution purely to align dimensions for the residual shortcut
        # Keeping this FP32 for now as it's a small shortcut
        self.skip3 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32)
        )
        
        self.pool2 = nn.AvgPool2d(2) # 7x7

        # Block 3: one extra binary convolutional stage before the compact head.
        self.conv4 = BinaryConv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(64)
        self.add_bn4 = nn.BatchNorm2d(64)
        self.act4 = RSign2d(32)
        self.prelu4 = RPReLU2d(64)
        self.skip_scale4 = 0.5
        self.skip4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
        )

        self.pool3 = nn.AdaptiveAvgPool2d((2, 2))
        
        self.flatten = nn.Flatten()
        self.head_drop = nn.Dropout(p=head_dropout)
        # Keep the classifier head in FP32 to avoid compounding quantization
        # noise at the final logits, which is especially harmful on small
        # datasets like MNIST.
        self.fc = nn.Linear(256, num_classes, bias=False)
        
    def forward(self, x):
        # Normalize grayscale inputs into the symmetric range expected by
        # binary activations so the first quantized layer sees steadier stats.
        x = x * 2.0 - 1.0

        # 1. FP32 Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.stem_drop(x)
        
        # 2. Res-Binary Block 1 (Pre-activation SignSTE)
        res1 = x
        x_bin1 = self.act2(x)
        x = self.conv2(x_bin1)
        x = self.bn2(x)
        x = self.add_bn2(x + self.skip_scale2 * res1)
        x = self.prelu2(x)
        
        x = self.pool1(x)
        
        # 3. Res-Binary Block 2 (Pre-activation SignSTE)
        res2 = self.skip3(x)
        x_bin2 = self.act3(x)
        x = self.conv3(x_bin2)
        x = self.bn3(x)
        x = self.add_bn3(x + self.skip_scale3 * res2)
        x = self.prelu3(x)
        
        x = self.pool2(x)

        # 4. Res-Binary Block 3 (32 -> 64)
        res3 = self.skip4(x)
        x_bin3 = self.act4(x)
        x = self.conv4(x_bin3)
        x = self.bn4(x)
        x = self.add_bn4(x + self.skip_scale4 * res3)
        x = self.prelu4(x)

        x = self.pool3(x)
        
        # 5. FP32 Head
        x = self.flatten(x)
        x = self.head_drop(x)
        x = self.fc(x)
        return x


class MNISTSimpleNoRes3Conv(nn.Module):
    """
    Simple MNIST BNN with three total convolution layers and no residual paths.
    """
    def __init__(self, num_classes=10, stem_dropout=0.08, head_dropout=0.2):
        super(MNISTSimpleNoRes3Conv, self).__init__()
        self.conv1 = QuantizeINT8Conv2d(1, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.stem_drop = nn.Dropout2d(p=stem_dropout)

        self.act2 = RSign2d(16)
        self.conv2 = BinaryConv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.prelu2 = RPReLU2d(32)
        self.pool1 = nn.AvgPool2d(2)

        self.act3 = RSign2d(32)
        self.conv3 = BinaryConv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)
        self.prelu3 = RPReLU2d(64)
        self.pool2 = nn.AdaptiveAvgPool2d((2, 2))

        self.flatten = nn.Flatten()
        self.head_drop = nn.Dropout(p=head_dropout)
        self.fc = nn.Linear(256, num_classes, bias=False)

    def forward(self, x):
        x = x * 2.0 - 1.0

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.stem_drop(x)

        x = self.act2(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.prelu2(x)
        x = self.pool1(x)

        x = self.act3(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.prelu3(x)
        x = self.pool2(x)

        x = self.flatten(x)
        x = self.head_drop(x)
        x = self.fc(x)
        return x

class BNextBlock(nn.Module):
    """
    BNext-inspired ResNet BasicBlock.
    Features the "Sign-Conv-BN" pre-activation pattern to maximize 
    information flow and ensure input to BinaryConv is discrete.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(BNextBlock, self).__init__()
        self.act1 = RSign2d(in_channels)
        self.conv1 = BinaryConv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.prelu1 = RPReLU2d(out_channels)
        self.act2 = RSign2d(out_channels)
        self.conv2 = BinaryConv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.prelu2 = RPReLU2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # We use an FP32 1x1 conv shortcut for dimensionality alignment. 
            # This is critical for propagating high-precision gradients to earlier layers.
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        res = self.shortcut(x)
        
        # Pre-activation block 1
        out = self.act1(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.prelu1(out)
        
        # Pre-activation block 2
        out = self.act2(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        return self.prelu2(out + res)

class BResNet20(nn.Module):
    """
    ResNet-20 Architecture designed for CIFAR-10.
    1 FP32 Conv stem + 9 Binary Residual Blocks (18 Binary Conv layers) + 1 FP32 Linear head.
    Total ~270k parameters. Perfect for tracking Ising performance.
    """
    def __init__(self, num_classes=10):
        super(BResNet20, self).__init__()
        self.in_channels = 16
        
        # CIFAR-10 Stem: Updated to INT8 Fixed-Point
        self.conv1 = QuantizeINT8Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # Stages
        self.layer1 = self._make_layer(16, blocks=3, stride=1)
        self.layer2 = self._make_layer(32, blocks=3, stride=2)
        self.layer3 = self._make_layer(64, blocks=3, stride=2)
        
        # Head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        # Keep the classifier head in FP32 for more stable logit formation.
        self.fc = nn.Linear(64, num_classes, bias=False)
        
    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(BNextBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BNextBlock(self.in_channels, out_channels, 1))
        return nn.Sequential(*layers)
        
    def forward(self, x):
        # 1. FP32 Stem
        x = self.conv1(x)
        x = self.bn1(x)
        
        # 2. BNN Body
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # 3. FP32 Head
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


class CIFARShallowWideBNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 32
        self.conv1 = QuantizeINT8Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(32, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, blocks=1, stride=2)
        self.layer3 = self._make_layer(112, blocks=1, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(112, num_classes, bias=False)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BNextBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        layers.extend(BNextBlock(out_channels, out_channels, 1) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.flatten(self.pool(x)))


class InfoRCP2d(nn.Module):
    """Lightweight BNext-style Information-Recoupling channel attention gate.

    Recouples full-precision pre-binarization channel context with the binary
    convolution output using a small continuous bottleneck (reduction=8,
    adding ~3.4% parameters to CIFARShallowWideBNext while keeping >91%
    of total weights binary).
    """

    def __init__(self, in_channels: int, out_channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(out_channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, hidden, kernel_size=1, bias=True)
        self.act = nn.Hardswish(inplace=True)
        self.fc2 = nn.Conv2d(hidden, out_channels, kernel_size=1, bias=True)
        self.gate = nn.Hardsigmoid(inplace=True)

    def forward(self, x_fp: torch.Tensor, y_bin: torch.Tensor) -> torch.Tensor:
        scale = self.gate(self.fc2(self.act(self.fc1(self.pool(x_fp)))))
        return y_bin * scale


class BNextInfoRCPBlock(nn.Module):
    """True BNext-aligned residual block with per-conv shortcuts and Info-RCP gating."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, reduction: int = 8):
        super().__init__()
        self.act1 = RSign2d(in_channels)
        self.conv1 = BinaryConv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.rcp1 = InfoRCP2d(in_channels, out_channels, reduction=reduction)
        self.prelu1 = RPReLU2d(out_channels)

        self.act2 = RSign2d(out_channels)
        self.conv2 = BinaryConv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.rcp2 = InfoRCP2d(out_channels, out_channels, reduction=reduction)
        self.prelu2 = RPReLU2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride) if stride != 1 else nn.Identity(),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res1 = self.shortcut(x)
        out = self.bn1(self.conv1(self.act1(x)))
        out = self.prelu1(self.rcp1(x, out) + res1)

        res2 = out
        out = self.bn2(self.conv2(self.act2(out)))
        out = self.prelu2(self.rcp2(res2, out) + res2)
        return out


class CIFARShallowWideBNext(nn.Module):
    """Shallow-wide CIFAR-10 BNext architecture matching CIFARShallowWideBNN's binary backbone.

    Uses widths [32, 64, 112], blocks [2, 1, 1] (8 binary 3x3 convolutions,
    269,568 binary weights) upgraded with per-conv shortcuts and BNext Info-RCP
    recoupling gates.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_channels = 32
        self.conv1 = QuantizeINT8Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(32, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, blocks=1, stride=2)
        self.layer3 = self._make_layer(112, blocks=1, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(112, num_classes, bias=False)

    def _make_layer(self, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BNextInfoRCPBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        layers.extend(BNextInfoRCPBlock(out_channels, out_channels, 1) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.conv1(x))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.flatten(self.pool(x)))
