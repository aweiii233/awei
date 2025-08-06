import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url

from compressai.models import (
    Cheng2020Anchor,
)
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.layers import (
    ResidualBlock,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
from detectron2.layers import (
    Conv2d,
    DeformConv,
    FrozenBatchNorm2d,
    ModulatedDeformConv,
    ShapeSpec,
    get_norm,
)

cfgs = {
    1: (128,),
    2: (128,),
    3: (128,),
    4: (192,),
    5: (192,),
    6: (192,),
}

class E0ToE3CompressModel(nn.Module):
    def __init__(self, N=128):
        super(E0ToE3CompressModel, self).__init__()
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
        )

    def forward(self, x):
        y = self.g_a(x)
        return y

    def inference(self, x):
        y = self.g_a(x)
        return y

class Adapter(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Adapter, self).__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.adapter = Conv2d(self.in_channel, self.out_channel, kernel_size=3, padding=1)

    def forward(self, x):
        out = F.relu(self.adapter(x))
        return out

class CodingNet(Cheng2020Anchor):
    def __init__(self, N=128, parallel_computing=True,**kwargs):
        super().__init__(N=N, **kwargs)
        self.g_a = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            conv3x3(N, N, stride=2),
        )

        self.h_a = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N, stride=2),
        )

        self.h_s = nn.Sequential(
            conv3x3(N, N),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N, N, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N, N * 3 // 2),
            nn.LeakyReLU(inplace=True),
            subpel_conv3x3(N * 3 // 2, N * 3 // 2, 2),
            nn.LeakyReLU(inplace=True),
            conv3x3(N * 3 // 2, N * 2),
        )

        self.g_s = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
            ResidualBlock(N, N),
        )
        self.parallel_computing = parallel_computing

    def compress(self, x):
        if next(self.parameters()).device != torch.device("cpu"):
            warnings.warn(
                "Inference on GPU is not recommended for the autoregressive "
                "models (the entropy coder is run sequentially on CPU).",
                stacklevel=2,
            )

        y = self.g_a(x)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        params = self.h_s(z_hat)

        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

        y_hat = F.pad(y, (padding, padding, padding, padding))

        y_strings = []
        for i in range(y.size(0)):
            if self.parallel_computing:
                string = self._compress_ar_accelerate(
                    y_hat[i : i + 1],
                    params[i : i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            else:
                string = self._compress_ar(
                    y_hat[i: i + 1],
                    params[i: i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            y_strings.append(string)
        return {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def _compress_ar_accelerate(self, y_hat, params, height, width, kernel_size, padding):
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()

        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []

        # Warning, this is slow...
        # TODO: profile the calls to the bindings...
        masked_weight = self.context_prediction.weight * self.context_prediction.mask

        y_q_res = []
        index_res = []
        basew = -1
        count = 0
        for h in range(height):
            for w in range(basew, width):
                cal_ar_nodes = []
                cal_ar_params = []
                y_raw_values = []
                ar_nodes_idx = []
                n = 0
                while True:
                    i = h + n
                    j = w - (padding + 1) * n + 1
                    if i >= 0 and i < height and j >= 0 and j < width:
                        y_crop = y_hat[:, :, i: i + kernel_size, j: j + kernel_size]
                        cal_ar_nodes.append(y_crop)
                        y_raw_values.append(y_crop[:, :, padding, padding].unsqueeze(-1))
                        cal_ar_params.append(params[:, :, i: i + 1, j: j + 1])
                        ar_nodes_idx.append([i, j])
                        n += 1
                    else:
                        break
                if len(cal_ar_nodes) > 0:
                    count += len(cal_ar_nodes)
                    y_crops = torch.cat(cal_ar_nodes, 2)
                    ctx_p = F.conv2d(
                        y_crops,
                        masked_weight,
                        bias=self.context_prediction.bias,
                        stride=kernel_size,
                    )
                    p = torch.cat(cal_ar_params, 2)
                    gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                    gaussian_params = gaussian_params.squeeze(3)
                    scales_hat, means_hat = gaussian_params.chunk(2, 1)
                    indexes = self.gaussian_conditional.build_indexes(scales_hat)
                    y_crop = torch.cat(y_raw_values, 2)
                    y_q = self.gaussian_conditional.quantize(y_crop, "symbols", means_hat)
                    for k in range(len(ar_nodes_idx)):
                        y_hat[:, :, ar_nodes_idx[k][0] + padding, ar_nodes_idx[k][1] + padding] = y_q[:, :,
                                                                                                  k] + means_hat[
                                                                                                       :, :, k]
                        y_q_res.extend(y_q[:, :, k].int().flatten().tolist())
                        index_res.extend(indexes[:, :,k].int().flatten().tolist())

                if w == width - 2 and h != height - 1:
                    basew = ar_nodes_idx[1][1]
        symbols_list.extend(y_q_res)
        indexes_list.extend(index_res)

        encoder.encode_with_indexes(
            symbols_list, indexes_list, cdf, cdf_lengths, offsets
        )

        string = encoder.flush()
        return string

    def decompress(self, strings, shape):
        assert isinstance(strings, list) and len(strings) == 2

        if next(self.parameters()).device != torch.device("cpu"):
            warnings.warn(
                "Inference on GPU is not recommended for the autoregressive "
                "models (the entropy coder is run sequentially on CPU)."
            )

        # FIXME: we don't respect the default entropy coder and directly call the
        # range ANS decoder
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)

        params = self.h_s(z_hat)
        s = 4  # scaling factor between z and y
        kernel_size = 5  # context prediction kernel size
        padding = (kernel_size - 1) // 2

        y_height = z_hat.size(2) * s
        y_width = z_hat.size(3) * s

        # initialize y_hat to zeros, and pad it so we can directly work with
        # sub-tensors of size (N, C, kernel size, kernel_size)
        y_hat = torch.zeros(
            (z_hat.size(0), self.M, y_height + 2 * padding, y_width + 2 * padding),
            device=z_hat.device,
        )
        for i, y_string in enumerate(strings[0]):
            if self.parallel_computing:
                self._decompress_ar_accelerate(
                    y_string,
                    y_hat[i: i + 1],
                    params[i: i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
            else:
                self._decompress_ar(
                    y_string,
                    y_hat[i: i + 1],
                    params[i: i + 1],
                    y_height,
                    y_width,
                    kernel_size,
                    padding,
                )
        y_hat = F.pad(y_hat, (-padding, -padding, -padding, -padding))

        x_hat = self.g_s(y_hat)
        return {"x_hat": x_hat}

    def _decompress_ar_accelerate(
            self, y_string, y_hat, params, height, width, kernel_size, padding
    ):
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.tolist()
        offsets = self.gaussian_conditional.offset.tolist()

        decoder = RansDecoder()
        decoder.set_stream(y_string)

        # Warning: this is slow due to the auto-regressive nature of the
        # decoding... See more recent publication where they use an
        # auto-regressive module on chunks of channels for faster decoding...
        # accelerate
        basew = -1
        count = 0
        for h in range(height):
            for w in range(basew, width):
                cal_ar_nodes = []
                cal_ar_params = []
                ar_nodes_idx = []
                n = 0
                while True:
                    i = h + n
                    j = w - (padding + 1) * n + 1
                    if i >= 0 and i < height and j >= 0 and j < width:
                        y_crop = y_hat[:, :, i: i + kernel_size, j: j + kernel_size]
                        cal_ar_nodes.append(y_crop)
                        cal_ar_params.append(params[:, :, i: i + 1, j: j + 1])
                        ar_nodes_idx.append([i, j])
                        n += 1
                    else:
                        break
                if len(cal_ar_nodes) > 0:
                    count += len(cal_ar_nodes)
                    y_crops = torch.cat(cal_ar_nodes, 2)
                    ctx_p = F.conv2d(
                        y_crops,
                        self.context_prediction.weight,
                        bias=self.context_prediction.bias,
                        stride=kernel_size,
                    )
                    p = torch.cat(cal_ar_params, 2)
                    gaussian_params = self.entropy_parameters(torch.cat((p, ctx_p), dim=1))
                    gaussian_params = gaussian_params.squeeze(3)
                    scales_hat, means_hat = gaussian_params.chunk(2, 1)
                    indexes = self.gaussian_conditional.build_indexes(scales_hat)

                    rvs = []
                    for i in range(indexes.shape[2]):
                        rv = decoder.decode_stream(
                            indexes[:,:,i].squeeze().tolist(), cdf, cdf_lengths, offsets
                        )
                        rv = torch.Tensor(rv).reshape(1, -1, 1)
                        rvs.append(rv)
                    rvs = torch.cat(rvs, 2)
                    rvs = self.gaussian_conditional.dequantize(rvs, means_hat)
                    for k in range(len(ar_nodes_idx)):
                        hp = ar_nodes_idx[k][0] + padding
                        wp = ar_nodes_idx[k][1] + padding
                        y_hat[:, :, hp, wp] = rvs[:,:,k]
                if w == width - 2 and h != height - 1:
                    basew = ar_nodes_idx[1][1]


def _load_model(
        metric, quality, pretrained=False, progress=True, **kwargs
):
    if quality not in cfgs:
        raise ValueError(f'Invalid quality value "{quality}"')

    if pretrained:
        if (
                architecture not in model_urls
                or metric not in model_urls[architecture]
                or quality not in model_urls[architecture][metric]
        ):
            raise RuntimeError("Pre-trained model not yet available")

        url = model_urls[architecture][metric][quality]
        state_dict = load_state_dict_from_url(url, progress=progress)
        state_dict = load_pretrained(state_dict)
        model = model_architectures[architecture].from_state_dict(state_dict)
        return model

    model = CodingNet(*cfgs[quality], **kwargs)
    # logger = logging.getLogger("detectron2")
    # logger.info("CompressAI's net constructure is:\n{}".format(model))
    return model


def build_feature_coding(quality, metric="mse", pretrained=False, progress=True, **kwargs):
    r"""Self-attention model variant from `"Learned Image Compression with
    Discretized Gaussian Mixture Likelihoods and Attention Modules"
    <https://arxiv.org/abs/2001.01568>`_, by Zhengxue Cheng, Heming Sun, Masaru
    Takeuchi, Jiro Katto.

    Args:
        quality (int): Quality levels (1: lowest, highest: 6)
        metric (str): Optimized metric, choose from ('mse', 'ms-ssim')
        pretrained (bool): If True, returns a pre-trained model
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    if metric not in ("mse", "ms-ssim"):
        raise ValueError(f'Invalid metric "{metric}"')

    if quality < 1 or quality > 6:
        raise ValueError(f'Invalid quality "{quality}", should be between (1, 6)')

    return _load_model(
        metric, quality, pretrained, progress, **kwargs
    )


def build_feature_extractor():
    model = E0ToE3CompressModel()
    return model

def build_feature_adapter(in_channel, out_channel):
    model = Adapter(in_channel, out_channel)
    # logger = logging.getLogger("detectron2")
    # logger.info("Adapter's net constructure is:\n{}".format(model))
    return model