import torch.nn as nn
import MinkowskiEngine as ME

from models.modules.common import ConvType, NormType, conv, get_norm
from models.modules.resnet_block import BasicBlock


class GrowSPFPN18(nn.Module):
    """GrowSP SemanticKITTI FPN with checkpoint-compatible parameter names."""

    PLANES = (32, 64, 128, 256)
    LAYERS = (2, 2, 2, 2)

    def __init__(self, in_channels=3, output_dim=128, conv1_kernel_size=5, bn_momentum=0.02):
        super().__init__()
        self.inplanes = 32
        self.conv0p1s1 = conv(
            in_channels,
            self.inplanes,
            kernel_size=conv1_kernel_size,
            stride=1,
            dilation=1,
            conv_type=ConvType.SPATIAL_HYPERCUBE,
            D=3,
        )
        self.bn0 = get_norm(NormType.BATCH_NORM, self.inplanes, 3, bn_momentum=bn_momentum)

        self.conv1p1s2 = conv(
            self.inplanes,
            self.inplanes,
            kernel_size=2,
            stride=2,
            conv_type=ConvType.SPATIAL_HYPERCUBE,
            D=3,
        )
        self.bn1 = get_norm(NormType.BATCH_NORM, self.inplanes, 3, bn_momentum=bn_momentum)
        self.block1 = self._make_layer(self.PLANES[0], self.LAYERS[0], bn_momentum)

        self.conv2p2s2 = conv(
            self.inplanes,
            self.inplanes,
            kernel_size=2,
            stride=2,
            conv_type=ConvType.SPATIAL_HYPERCUBE,
            D=3,
        )
        self.bn2 = get_norm(NormType.BATCH_NORM, self.inplanes, 3, bn_momentum=bn_momentum)
        self.block2 = self._make_layer(self.PLANES[1], self.LAYERS[1], bn_momentum)

        self.conv3p4s2 = conv(
            self.inplanes,
            self.inplanes,
            kernel_size=2,
            stride=2,
            conv_type=ConvType.SPATIAL_HYPERCUBE,
            D=3,
        )
        self.bn3 = get_norm(NormType.BATCH_NORM, self.inplanes, 3, bn_momentum=bn_momentum)
        self.block3 = self._make_layer(self.PLANES[2], self.LAYERS[2], bn_momentum)

        self.conv4p8s2 = conv(
            self.inplanes,
            self.inplanes,
            kernel_size=2,
            stride=2,
            conv_type=ConvType.SPATIAL_HYPERCUBE,
            D=3,
        )
        self.bn4 = get_norm(NormType.BATCH_NORM, self.inplanes, 3, bn_momentum=bn_momentum)
        self.block4 = self._make_layer(self.PLANES[3], self.LAYERS[3], bn_momentum)

        self.delayer1 = ME.MinkowskiLinear(256, output_dim, bias=False)
        self.delayer2 = ME.MinkowskiLinear(128, output_dim, bias=False)
        self.delayer3 = ME.MinkowskiLinear(64, output_dim, bias=False)
        self.delayer4 = ME.MinkowskiLinear(32, output_dim, bias=False)
        self.relu = ME.MinkowskiReLU(inplace=True)
        self._initialize_batch_norm()

    def _make_layer(self, planes, blocks, bn_momentum):
        downsample = None
        if self.inplanes != planes:
            downsample = nn.Sequential(
                conv(self.inplanes, planes, kernel_size=1, stride=1, bias=False, D=3),
                get_norm(NormType.BATCH_NORM, planes, 3, bn_momentum=bn_momentum),
            )
        layers = [
            BasicBlock(
                self.inplanes,
                planes,
                downsample=downsample,
                conv_type=ConvType.SPATIAL_HYPERCUBE_TEMPORAL_HYPERCROSS,
                bn_momentum=bn_momentum,
                D=3,
            )
        ]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(
                BasicBlock(
                    self.inplanes,
                    planes,
                    conv_type=ConvType.SPATIAL_HYPERCUBE_TEMPORAL_HYPERCROSS,
                    bn_momentum=bn_momentum,
                    D=3,
                )
            )
        return nn.Sequential(*layers)

    def _initialize_batch_norm(self):
        for module in self.modules():
            if isinstance(module, ME.MinkowskiBatchNorm):
                nn.init.constant_(module.bn.weight, 1)
                nn.init.constant_(module.bn.bias, 0)

    def forward(self, field):
        sparse = field.sparse()
        out = self.relu(self.bn0(self.conv0p1s1(sparse)))
        out_p1 = out

        out = self.relu(self.bn1(self.conv1p1s2(out)))
        out_b1p2 = self.block1(out)
        out = self.relu(self.bn2(self.conv2p2s2(out_b1p2)))
        out_b2p4 = self.block2(out)
        out = self.relu(self.bn3(self.conv3p4s2(out_b2p4)))
        out_b3p8 = self.block3(out)
        out = self.relu(self.bn4(self.conv4p8s2(out_b3p8)))
        out_b4p16 = self.block4(out)

        features = self.delayer1(out_b4p16).interpolate(field).F
        features = features + self.delayer2(out_b3p8).interpolate(field).F
        features = features + self.delayer3(out_b2p4).interpolate(field).F
        features = features + self.delayer4(out_b1p2).interpolate(field).F
        return features
