# -*- coding: utf-8 -*-

import argparse
import datetime
import glob
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

sys.path.append('.')

import cv2
import einops
import models
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchac
import torchvision
import tqdm
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from models.utils.mylib import (generate_local_region_msk, load_coco_labels,
                                load_img, pack_bool, pack_string, pack_strings,
                                pack_uints, pack_ushorts, parse_instance,
                                quality2lambda, unpack_bool, unpack_string,
                                unpack_strings, unpack_uints, unpack_ushorts,
                                write_log)
from models.utils.pytorch_msssim import MSSSIMLoss, ms_ssim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR
import bitstring
from bitstring import Bits, BitStream

import shutil
import compressai
from detectron2.config import get_cfg
from detectron2.data import DatasetMapper
from detectron2.structures import ImageList
from detectron2.utils.logger import setup_logger
from detectron2.data.detection_utils import read_image
from models.MIK_codecs import build_feature_adapter
from models.MIK_MCM_codecs import build_feature_coding_Mean_MCM_Scale, build_feature_extractor
from models.rec.rec import build_rec_model
from models.rec.common import png_to_yuv
from models.rate_control.build_q_decision_net import build_rate_control_net

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

torch.set_num_threads(4)

models = {
    "ours_spatialvbr_imgcomnet": models.CLIC_based_codecs.Spatially_adaptive_ImgComNet,
}

coco_map_dict = load_coco_labels()

parser = argparse.ArgumentParser(description="Compress image to bit-stream")
# basic setting.
parser.add_argument('--mode', type=str, choices=['compress', 'decompress'])
parser.add_argument('--device', type=str, default='gpu', choices=['cpu', 'gpu'])
parser.add_argument('--save', '-s', default='./logs/default/ssic/debug', type=str, help='directory for saving')
parser.add_argument('--texture-codec-idx', type=int, default=0, choices=[0, 1],
                    help='0 (default): learned based codec' \
                         '1: vvc codec')

# semantic strucutred image coding setting.
parser.add_argument('--ss-enabled-flag', action='store_true')
parser.add_argument('--ss-block-size', type=int, default=64,
                    help='the size of minimal basic units that constructing the image.')
parser.add_argument('--ss-fg-only', action='store_true',
                    help='only compress groups with foreground.')
parser.add_argument('--ss-det-human', action='store_true',
                    help='only detect human.')
parser.add_argument('--ss-w-bboxes-flag', action='store_true',
                    help='compress bounding boxes or not.')
parser.add_argument('--ss-expand-bbox-factor', type=int, default=0,
                    help='expand the bounding box to generate the group mask.')

# codec setting
parser.add_argument("--model", type=str, default="ours_meanscalehyper", help="Model")
parser.add_argument("--transform-channels", type=int, nargs='+',
                    default=[128, 128, 128, 192], help="Transform channels.")
parser.add_argument("--hyper-channels", type=int, nargs='+',
                    default=None, help="Transform channels.")
parser.add_argument('--resume', type=str, default='ckpts/ours_spatialvbr_imgcomnet_vbr_mse_msssim/2000000.pth',
                    help='Checkpoint path')

# vbr setting
parser.add_argument('--qmap-factor', type=float, default=0.5)
parser.add_argument('--qmap-dir', type=str, default='')

# vvc setting
parser.add_argument('--vvc-qp', type=int, default=42)

# inputs, bins, and outputs
# single file
parser.add_argument("--input-files-path", type=str, default="../logs/samples/000000384616.jpg",
                    help="Input image path")
parser.add_argument('--byte-stream-path', type=str, default='../workspace/bitstream')
parser.add_argument("--output-files-path", type=str, default="../workspace/rec",
                    help="Output binary file")
# dir
parser.add_argument("--input-files-dir", type=str, default="",
                    help="Input image path")
parser.add_argument('--byte-stream-dir', type=str, default='')
parser.add_argument("--output-files-dir", type=str, default="",
                    help="Output binary file")
parser.add_argument("--rec-imgs-dir", type=str, default="",
                    help="Output images file")
# detection setting
parser.add_argument('--det-cfg-file', type=str,
                    default='COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml')
parser.add_argument('--det-weights', type=str,
                    default='./packages/Model/Detector_model/model_final_68b088.pkl')

parser.add_argument('--det-threshold', type=float, default=0.05)
parser.add_argument('--quality',
                    type=int,
                    default=1,
                    help='quality of model weight')

# image_resize(only encoder)
parser.add_argument('--image_resize_xmin',
                    type=int,
                    default=800,
                    help='image resize xmin')
parser.add_argument('--image_resize_xmax',
                    type=int,
                    default=1333,
                    help='image resize xmax')

# use other feature adapter(only decoder)
parser.add_argument('--other_feature_adapter_flag', action='store_true')
parser.add_argument('--other_feature_adapter_path', type=str,
                    default=None,
                    help='other feature adapter model path')

parser.add_argument(
    "--mik_model_path",
    default="./packages/Model/MIKcodec_model",
    help="path to MIKcodec",
)
parser.add_argument(
    "--mik_mcm_model_path",
    default="./packages/Model/MIKcodec_MCM_model",
    help="path to MIKcodec_MCM",
)
parser.add_argument(
    "--rec_model_path",
    default="./packages/Model/REC_model/model_rec.pt",
    help="path to REC_model",
)
parser.add_argument(
    "--rate_control_model_path",
    default="./packages/Model/Rate_Control_model/rate_control.pth",
    help="path to Rate_Control_model",
)
parser.add_argument(
    "--config_file",
    default="./packages/Environment/detectron2-0.5/configs/COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml",
    metavar="FILE",
    help="path to config file",
)
parser.add_argument(
    "--confidence_threshold",
    type=float,
    default=0.5,
    help="Minimum score for instance predictions to be shown (PANOPTIC_FPN)",
)
parser.add_argument(
    "--score_threshold",
    type=float,
    default=0.05,
    help="Minimum score for instance predictions to be shown (ROI_HEADS, RETINANET)",
)
parser.add_argument(
    "-c",
    "--coder",
    choices=compressai.available_entropy_coders(),
    default=compressai.available_entropy_coders()[0],
    help="Entropy coder (default: %(default)s)",
)
parser.add_argument(
    "--opts",
    help="Modify config options using the command-line 'KEY VALUE' pairs",
    default=['MODEL.WEIGHTS', './ckpts/detector/model_final_68b088.pkl'],
    nargs=argparse.REMAINDER,
)

# parallel_computing
parser.add_argument('--parallel_computing', type=str, default='true')
# reconstruction
parser.add_argument('--rec_img', type=str, default='true')
parser.add_argument('--rec_image_format', type=str, default="sRGB", choices=["yuv420p", "yuv422p", "yuv444p", "sRGB"],
                    help="Rec_img must be set to true.")
parser.add_argument('--rec_yuv_bit_depth', type=int, default=8, choices=[8, 10],
                    help="If rec_image_format is not sRGB,rec_yuv_bit_depth need to be set.")
# rate control tool
parser.add_argument('--rate_control_flag', action='store_true', help="rate control tool flag")
parser.add_argument('--rate_control_target_bit', type=float, default=100000, help="target bitrate size(bit)")

args = parser.parse_args()
rec_image_format_table = {0: "yuv420p", 1: "yuv422p", 2: "yuv444p", 3: "sRGB"}
rec_yuv_bit_depth_table = {0: 8, 1: 10}
rate_control_index_table = {
    0: 0.200,
    1: 0.222,
    2: 0.243,
    3: 0.265,
    4: 0.286,
    5: 0.308,
    6: 0.330,
    7: 0.351,
    8: 0.373,
    9: 0.395,
    10: 0.416,
    11: 0.438,
    12: 0.459,
    13: 0.481,
    14: 0.503,
    15: 0.524,
    16: 0.546,
    17: 0.567,
    18: 0.589,
    19: 0.611,
    20: 0.632,
    21: 0.654,
    22: 0.675,
    23: 0.697,
    24: 0.719,
    25: 0.740,
    26: 0.762,
    27: 0.784,
    28: 0.805,
    29: 0.827,
    30: 0.848,
    31: 0.870,
}


class dtmVBase():
    def __init__(self):
        self.build_logger()

    def build_logger(self):
        os.makedirs(args.save, exist_ok=True)
        # self.p_log = os.path.join(args.save,
        #     '{}.txt'.format(str(datetime.datetime.now()).replace(':', '-')[:-7]))
        # write_log(self.p_log, str(args).replace(', ', ',\n\t') + '\n')

    # def log(self, content):
    #     return write_log(self.p_log, content)


class SemanticStructuredBase(dtmVBase):
    def __init__(self):
        super().__init__()

        # build detector to detect bounding boxes (coordinates and category)
        if args.ss_enabled_flag and args.mode == 'compress':
            if args.mode == 'compress':
                self.detector = self.build_detector()

    def build_detector(self):
        cfg = get_cfg()
        cfg_file = args.det_cfg_file
        cfg.merge_from_file(model_zoo.get_config_file(cfg_file))
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.det_threshold  # set threshold for this model
        cfg.MODEL.WEIGHTS = args.det_weights
        detector = DefaultPredictor(cfg)
        return detector

    def get_cdf_group_msk(self, h, w, ss_block_size):
        """ get the cdf to compress group mask

        Args:
            h (int): the height of the image.
            w (int): the width of the image.
            ss_block_size (_type_): block size for grouping, default is 16.

        Returns:
            cdf_group_msk (Torch.tensor): the cdf to compress group mask
        """
        # --- use Normal distribution.
        dist_normal = torch.distributions.Normal(0, 16)
        cdf_group_msk = dist_normal.cdf(torch.arange(1, self.max_group_numbers + 1))
        cdf_group_msk = (cdf_group_msk - .5) * 2
        cdf_group_msk = einops.repeat(cdf_group_msk, 'Lp -> b c h w Lp',
                                      b=1, c=1, h=int(h / ss_block_size), w=int(w / ss_block_size))

        cdf_group_msk = F.pad(cdf_group_msk, (1, 0))
        return cdf_group_msk

    def detect_bboxes(self, detector, img_p, img_id=0):
        """detect bounding boxes of the corresponding image.

        Args:
            detector (_type_):
            img_p (_type_): path of the image to be detected.
            img_id (int, optional): _description_. Defaults to 0.

        Returns:
            list: the detected results.
        """
        img = cv2.imread(img_p)
        predictions = detector(img)
        instances = predictions['instances'].to("cpu")
        instances_list = []

        for i in range(len(instances)):
            instance = parse_instance(instances[i])
            instances_list.append({
                'image_path': img_p,
                'image_id': img_id,
                'category_id': coco_map_dict[instance['pred_class']],
                'bbox': [
                    instance['pred_boxes'][0],
                    instance['pred_boxes'][1],
                    instance['pred_boxes'][2],
                    instance['pred_boxes'][3]
                ],
                'score': instance['scores'],
            })

        h, w, c = img.shape
        return instances_list, h, w

    def get_group_msk(self, h, w, instances_list, mode='bbox'):
        """
        Generate the group mask based on detected results.
        Here only includes the pipeline based on bounding boxes.

        Args:
            h (int): the height of the image
            w (int): the width of the image
            instances_list (_type_): the detected instances information.
            mode (str, optional): the mode based on to generate group mask. Defaults to 'bbox'.

        Raises:
            NotImplementedError: If the mode is not implemented.

        Returns:
            _type_: _description_
        """
        msk_objects = np.zeros((h, w), dtype=np.uint8)
        msks = []

        if mode == 'bbox':
            for instance in instances_list:
                x1, y1, x2, y2 = instance['bbox']
                if args.ss_expand_bbox_factor:
                    factor = args.ss_expand_bbox_factor
                    x1 = np.clip(x1 - factor, 0, w)
                    x2 = np.clip(x2 + factor, 0, w)
                    y1 = np.clip(y1 - factor, 0, h)
                    y2 = np.clip(y2 + factor, 0, h)
                score = instance['score']
                if score < args.det_threshold:
                    continue
                if args.ss_det_human:
                    if instance['category_id'] != 1:
                        continue

                msk_objects[int(y1):int(y2), int(x1):int(x2)] = 1
                x1 = (np.floor(x1 / args.ss_block_size) * args.ss_block_size).astype(np.int32)
                x2 = (np.ceil(x2 / args.ss_block_size) * args.ss_block_size).astype(np.int32)
                y1 = (np.floor(y1 / args.ss_block_size) * args.ss_block_size).astype(np.int32)
                y2 = (np.ceil(y2 / args.ss_block_size) * args.ss_block_size).astype(np.int32)
                instance_msk = torch.zeros((h, w))
                instance_msk[y1:y2, x1:x2] = 1
                msks.append(instance_msk.unsqueeze(0))
        else:
            raise NotImplementedError

        # generate the msk of groups.
        dh = self.padding_factor * math.ceil(h / self.padding_factor) - h
        dw = self.padding_factor * math.ceil(w / self.padding_factor) - w

        if len(msks) > 0:
            msks = torch.cat(msks, dim=0).float()

            # pad the msk
            msks = F.pad(msks, (0, dw, 0, dh))

            # Process the msk: If the block contains more than 1 pixels that belong to a object.
            # Set it as 1.
            msks = msks.sum(dim=0)
            # This is faster, which aviod loops.
            msks = einops.rearrange(msks,
                                    '(h h_grid) (w w_grid) -> h w (h_grid w_grid)',
                                    h_grid=args.ss_block_size, w_grid=args.ss_block_size)
            msks = msks.sum(dim=-1)
            new_msk = msks
            new_msk[new_msk != 0] = 1

            new_msk = new_msk.numpy().astype(np.uint8) * 255

            # generate the connected components
            num_labels, group_msk, stats, centroids = cv2.connectedComponentsWithStats(
                new_msk, connectivity=4)  # group_msk is the original labels
            # use a larger bounding box to deal with the overlapped situation
            if 'groupvit' not in args.model:
                new_msk = np.zeros_like(group_msk)
                for i in range(1, len(stats)):
                    bbox = stats[i]
                    xb, yb, wb, hb, _ = bbox
                    new_msk[yb:yb + hb, xb:xb + wb] = 1

            new_msk = cv2.resize(new_msk, (w + dw, h + dh), interpolation=cv2.INTER_NEAREST)[:h, :w] / 255
            new_msk[new_msk != 0] = 1
            w_group_msk = int((w + dw) / 16)
            h_group_msk = int((h + dh) / 16)
            group_msk = cv2.resize(group_msk, (w_group_msk, h_group_msk), interpolation=cv2.INTER_NEAREST)
            if group_msk.sum() == int(group_msk.shape[0] * group_msk.shape[1]):
                group_msk *= 0
            return new_msk.astype(np.uint8), group_msk.astype(np.uint8), msk_objects
        else:
            h_group_msk = int((h + dh) / 16)
            w_group_msk = int((w + dw) / 16)
            if args.ss_det_human:
                # TODO: optimize this temperary solution, which only compresses the left-top block for simplicity.
                new_msk = np.zeros((h, w), dtype=np.uint8)
                new_msk[:args.ss_block_size, :args.ss_block_size] = 1
                group_msk = np.zeros((h_group_msk, w_group_msk), dtype=np.uint8)
                group_msk[:args.ss_block_size // 16, :args.ss_block_size // 16] = 1
                msk_objects = np.zeros((h, w), dtype=np.uint8)
                msk_objects[:args.ss_block_size, :args.ss_block_size] = 1
                return new_msk, group_msk, msk_objects
            else:
                group_msk = np.zeros((h_group_msk, w_group_msk), dtype=np.uint8)
                return np.ones((h, w), dtype=np.uint8), group_msk, np.ones((h, w), dtype=np.uint8)


class SemanticStructuredImageCoding(SemanticStructuredBase):
    def __init__(self):
        super().__init__()
        # build codec
        self.codec = self.build_codec()
        self.max_group_numbers = 64
        self.padding_factor = 64

    def build_codec(self):
        if args.device == 'cpu':
            args.device = torch.device("cpu")
        elif args.device == 'gpu':
            assert args.texture_codec_idx != 1
            args.device = torch.device("cuda")
        else:
            raise NotImplementedError

        if args.texture_codec_idx == 0:
            codec = self.build_learned_based_codec()
        if args.texture_codec_idx == 1:
            raise NotImplementedError
        return codec

    def build_learned_based_codec(self):
        if 'ours' in args.model:
            if args.model == 'ours_spatialvbr_imgcomnet':
                args.N, args.M = 192, 320
                model = models['ours_spatialvbr_imgcomnet'](args)
            else:
                model = models[args.model](args.transform_channels, args.hyper_channels)
        elif 'groupvit' in args.model:
            model = models[args.model](
                args.hyper_channels, window_size=args.groupvit_window_size)
        else:
            model = models[args.model](args.N, args.M)

        ckpt = torch.load(args.resume, map_location='cpu')

        # load the cdf_shape first, then initialize tables with cdf_shape,
        # finally load the _cdf, _cdf_offset, _cdf_length, e.t.c.
        model.load_state_dict(ckpt['parameters'], strict=False)
        model.init_tables()
        msg = model.load_state_dict(ckpt['parameters'], strict=True)

        # self.log('resume the ckpt from : {} and the message is {}\n'.format(
        #     args.resume, msg))
        model.to(args.device).eval()

        return model

    def compress(self, input_p, bin_p, group_msk=None, instances_list=None):
        # * compress header.
        x, hx, wx = load_img(input_p, padding=True, factor=self.padding_factor)
        _, c, h, w = x.shape
        if c != 3:
            # self.log('{} with invalid shape of: {}, ' \
            #         'take the first 3 channels to be an RGB image.\n'.format(
            #     input_p, x.shape))
            # x = x[:,:3,...]
            raise ValueError

        x = x.to(args.device)
        if args.device == 'cuda':
            torch.cuda.synchronize()

        # * compress header
        bs_header = self.enc_header(
            hx, wx, h, w, args.ss_enabled_flag, group_msk,
            instances_list, args.ss_w_bboxes_flag, args.texture_codec_idx)
        byte_stream = bs_header

        # * compress texture.
        if args.qmap_dir:
            assert args.texture_codec_idx == 0
            p_qmap = os.path.join(args.qmap_dir, input_p.split('/')[-1][:-4] + '.png')
        else:
            p_qmap = None

        if args.ss_enabled_flag:
            byte_stream, bs_texture = self.enc_ssic_texture(
                byte_stream, x, group_msk, args.texture_codec_idx, p_qmap)
        else:
            byte_stream, bs_texture = self.enc_full_texture(
                byte_stream, x, args.texture_codec_idx, p_qmap)

        with open(str(bin_p), "wb") as f:
            f.write(byte_stream)

        with open(str(bin_p), "rb") as f:
            string = f.read()
            f.close()
        # self.log('file size: {} bits.\n'.format(len(string) * 8))
        # calcualte bit per pixel.
        num_pixels = hx * wx
        bpp_header = len(bs_header) * 8. / num_pixels
        bpp_texture = len(bs_texture) * 8. / num_pixels
        bpp = len(string) * 8. / num_pixels
        # self.log('Encoded: {} -> {}. ' \
        #     'Bpp(header): {:.4f}, Bpp(texture): {:.4f}, Bpp(full): {:.4f}\n'.format(
        #           input_p, bin_p, bpp_header, bpp_texture, bpp))

    def decompress(self, bin_p, rec_p, groups_tobe_decode=None):
        with open(str(bin_p), "rb") as f:
            byte_stream = f.read()
        # print(len(byte_stream) * 8)
        # * decompress header.
        header, byte_stream = self.dec_header(byte_stream)
        # print(header, byte_stream)

        # * decompress texture.
        shape = (header['hx'], header['wx'])
        if header['ss_enabled_flag']:
            x_hat = self.dec_ssic_texture(
                shape, byte_stream,
                header['group_msk'], groups_tobe_decode, header['texture_codec_idx'])
        else:
            x_hat = self.dec_full_texture(
                shape, byte_stream,
                header['texture_codec_idx'])

        ## save image
        x_hat = x_hat[:, :, :shape[0], :shape[1]].clamp(0, 1).mul(255).round()
        x_hat = x_hat.squeeze(0).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
        x_hat = Image.fromarray(x_hat)
        x_hat.save(rec_p)

    def enc_header(
            self, hx, wx, h, w, ss_enabled_flag, group_msk,
            instances_list, ss_w_bboxes_flag, texture_codec_idx):
        # h, w
        bs_hx_wx = pack_uints((hx, wx))
        byte_stream = bs_hx_wx

        # - texture codec
        bs_texture_codec_idx = pack_uints((texture_codec_idx,))
        byte_stream += bs_texture_codec_idx

        # - semantic_structured_enabled_flag
        byte_stream += pack_bool(ss_enabled_flag)

        if ss_enabled_flag:
            # - group mask's block-size
            ss_block_size = args.ss_block_size
            assert ss_block_size in [16, 32, 64, 128]
            bs_ss_block_size = pack_uints((ss_block_size,))
            byte_stream += bs_ss_block_size

            # - group msk
            group_msk_scale = ss_block_size // 16
            group_msk = torch.nn.functional.interpolate(
                group_msk, scale_factor=1 / group_msk_scale, mode='nearest')
            assert len(group_msk.unique()) < self.max_group_numbers
            cdf_group_msk = self.get_cdf_group_msk(h, w, ss_block_size)
            sym = group_msk.short() + 1  # -1 means not compress.
            # todo : change not compress to not transmit.
            bs_group_msk = torchac.encode_float_cdf(cdf_group_msk, sym, check_input_bounds=True)
            group_msk_length = len(bs_group_msk)
            bs_group_msk_length = pack_uints((group_msk_length,))
            byte_stream += bs_group_msk_length
            byte_stream += bs_group_msk

            # - bounding boxes
            byte_stream += pack_bool(ss_w_bboxes_flag)

            if ss_w_bboxes_flag:
                n_bboxes = len(instances_list)
                bs_n_bboxes = pack_uints((n_bboxes,))
                byte_stream += bs_n_bboxes
                for instance in instances_list:
                    bbox = [round(each) for each in instance['bbox']]
                    x, y, w, h = bbox
                    category_id = instance['category_id']

                    bs_bbox = pack_uints((x, y, w, h, category_id))
                    byte_stream += bs_bbox

        return byte_stream

    def dec_header(self, byte_stream):
        header = {}
        # - decode h, w first.
        shape, byte_stream = unpack_uints(byte_stream, 2)
        hx, wx = shape
        header['hx'], header['wx'] = hx, wx

        # - texture codec
        texture_codec_idx, byte_stream = unpack_uints(byte_stream, 1)
        texture_codec_idx = texture_codec_idx[0]
        header['texture_codec_idx'] = texture_codec_idx

        # - decode semantic_structured_enabled_flag
        ss_enabled_flag, byte_stream = unpack_bool(byte_stream)
        ss_enabled_flag = ss_enabled_flag[0]
        header['ss_enabled_flag'] = ss_enabled_flag

        if ss_enabled_flag:
            # - decode group mask's block-size
            ss_block_size, byte_stream = unpack_uints(byte_stream, 1)
            ss_block_size = ss_block_size[0]

            # - decode group msk
            group_msk_length, byte_stream = unpack_uints(byte_stream, 1)
            group_msk_length = group_msk_length[0]
            bs_group_msk = byte_stream[:group_msk_length]
            h = int(np.ceil(hx / self.padding_factor) * self.padding_factor)
            w = int(np.ceil(wx / self.padding_factor) * self.padding_factor)
            cdf_group_msk = self.get_cdf_group_msk(h, w, ss_block_size)
            byte_stream = byte_stream[group_msk_length:]
            group_msk = torchac.decode_float_cdf(cdf_group_msk, bs_group_msk) - 1
            group_msk_scale = ss_block_size // 16
            group_msk = torch.nn.functional.interpolate(
                group_msk.float(), scale_factor=group_msk_scale, mode='nearest').short()
            header['group_msk'] = group_msk

            # - decode bounding boxes
            ss_w_bboxes_flag, byte_stream = unpack_bool(byte_stream)
            ss_w_bboxes_flag = ss_w_bboxes_flag[0]
            header['ss_w_bboxes_flag'] = ss_w_bboxes_flag
            if ss_w_bboxes_flag:
                header['bboxes'] = []
                n_bboxes, byte_stream = unpack_uints(byte_stream, 1)
                n_bboxes = n_bboxes[0]
                for i in range(n_bboxes):
                    bbox, byte_stream = unpack_uints(byte_stream, 5)
                    header['bboxes'].append(bbox)
        return header, byte_stream

    def enc_full_texture(self, byte_stream, x, texture_codec_idx, p_qmap=None):
        if texture_codec_idx == 0:  # learned based codec
            if args.model == 'ours_spatialvbr_imgcomnet':  # vbr model
                if p_qmap:
                    strings = self.codec.compress(x, p_qmap)
                else:
                    strings = self.codec.compress(x, args.qmap_factor)
            else:
                strings = self.codec.compress(x)
        elif texture_codec_idx == 1:  # traditional codec.
            strings = self.codec.compress(x, args.vvc_qp)
        else:
            raise NotImplementedError
        bs_texture = pack_strings(strings)
        byte_stream += bs_texture

        return byte_stream, bs_texture

    def dec_full_texture(self, shape, byte_stream, texture_codec_idx):
        if texture_codec_idx == 0:
            num_strings = 2
            if args.model == 'ours_spatialvbr_imgcomnet':
                num_strings += 1
            strings, byte_stream = unpack_strings(byte_stream, num_strings)
            x_hat = self.codec.decompress(strings, shape)  # de-transform
        elif texture_codec_idx == 1:
            num_strings = 1
            strings, byte_stream = unpack_strings(byte_stream, num_strings)

            factor = 64
            shape = [int(math.ceil(s / factor)) * factor for s in shape]
            x_hat = self.codec.decompress(strings, shape)  # de-transform
        else:
            raise NotImplementedError
        return x_hat

    def enc_ssic_texture(self, byte_stream, x, group_msk, texture_codec_idx, p_qmap=None):
        if texture_codec_idx == 0:  # learned based codec
            if args.model == 'ours_spatialvbr_imgcomnet':
                if p_qmap:
                    strings = self.codec.group_compress(x, group_msk, p_qmap)
                else:
                    strings = self.codec.group_compress(x, group_msk, args.qmap_factor)
            else:
                strings = self.codec.group_compress(x, group_msk)
        elif texture_codec_idx == 1:  # traditional codec.
            strings = self.codec.group_compress(x, group_msk, args.vvc_qp)
        else:
            raise NotImplementedError
        bs_texture = pack_strings(strings)
        byte_stream += bs_texture
        return byte_stream, bs_texture

    def dec_ssic_texture(self, shape, byte_stream, group_msk, groups_tobe_decode, texture_codec_idx):
        num_groups = len(group_msk.unique())
        if -1 in group_msk.unique():
            num_groups -= 1

        if groups_tobe_decode:
            for group in groups_tobe_decode:
                assert group in group_msk.unique()

        if texture_codec_idx == 0:
            if args.model == 'ours_spatialvbr_imgcomnet':
                num_groups *= 2
            num_strings = num_groups + 1  # side_string
        elif texture_codec_idx == 1:
            num_strings = num_groups
        else:
            raise NotImplementedError
        strings, byte_stream = unpack_strings(byte_stream, num_strings)
        x_hat = self.codec.group_decompress(strings, shape, group_msk,
                                            groups_tobe_decode)

        return x_hat


def preprocess_image_data(images, pixel_mean, pixel_std, device):
    # 1、resize
    h, w, _ = images.shape
    images = Image.fromarray(images)
    size = args.image_resize_xmin
    max_size = args.image_resize_xmax
    scale = size * 1.0 / min(h, w)

    if h < w:
        newh, neww = size, scale * w
    else:
        newh, neww = scale * h, size
    if max(newh, neww) > max_size:
        scale = max_size * 1.0 / max(newh, neww)
        newh = newh * scale
        neww = neww * scale
    neww = int(neww + 0.5)
    newh = int(newh + 0.5)

    images = images.resize((neww, newh))
    images = np.asarray(images)
    images = torch.as_tensor(images.astype("float32").transpose(2, 0, 1)).unsqueeze(dim=0).to(device)

    # 2、normalization
    images = (images - pixel_mean) / pixel_std

    # 3、padding
    [batches, C, H, W] = images.shape

    padding_bottom = (H // 64 + 1) * 64 - H if not H % 64 == 0 else 0
    padding_right = (W // 64 + 1) * 64 - W if not W % 64 == 0 else 0
    after_padding_W = W + padding_right
    after_padding_H = H + padding_bottom
    if device == "cuda":
        new_image = torch.cuda.FloatTensor(batches, C, after_padding_H, after_padding_W)
    else:  # cpu
        new_image = torch.FloatTensor(batches, C, after_padding_H, after_padding_W)

    for i in range(0, batches):
        image = images[i]
        image = F.pad(
            image,
            (0, padding_right, 0, padding_bottom),
            mode="constant",
            value=0,
        )
        new_image[i] = image

    return new_image


def find_closest_value(q_map_factor, table):
    return min(table.items(), key=lambda x: abs(x[1] - q_map_factor))


class MIKImageEncoder(nn.Module):
    def __init__(self, feature_extractor, feature_coding):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.feature_coding = feature_coding

    def forward(self, image, q_map_encoder, rate_control_flag):
        features = self.feature_extractor(image)
        out_enc = self.feature_coding.compress(features, q_map_encoder, rate_control_flag)
        return out_enc

class MIKImageDecoder(nn.Module):
    def __init__(self, feature_coding, feature_adapter):
        super().__init__()
        self.feature_coding = feature_coding
        self.feature_adapter = feature_adapter

    def forward(self, strings, shape, q_map_decoder):
        out_dec = self.feature_coding.decompress(strings, shape, q_map_decoder)
        # feature_out = self.feature_adapter(out_dec["x_hat"])
        return out_dec["x_hat"]


class RateControlNet(nn.Module):
    def __init__(self, rate_control_net):
        super().__init__()
        self.rate_control_net = rate_control_net

    def forward(self, image_feature, rate_control_target_bit_tensor):
        q_pred = self.rate_control_net(image_feature, rate_control_target_bit_tensor)
        mikEncoder_encode_quality, _ = find_closest_value(q_pred, rate_control_index_table)
        return mikEncoder_encode_quality


class SemanticStructuredFeatureCoding(SemanticStructuredBase):
    def __init__(self):
        super().__init__()
        self.max_group_numbers = 64
        self.padding_factor = 64
        if args.device == 'gpu':
            args.device = torch.device("cuda")
        else:
            args.device = torch.device("cpu")

    def setup_cfg(self, args):
        # load config from file and command-line arguments
        cfg = get_cfg()
        cfg.merge_from_file(args.config_file)
        cfg.merge_from_list(args.opts)
        # Set score_threshold for builtin models
        cfg.MODEL.RETINANET.SCORE_THRESH_TEST = args.score_threshold  # default: 0.05
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.score_threshold  # default: 0.05
        cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = args.confidence_threshold  # default: 0.5
        cfg.freeze()
        return cfg

    def write_uints(self, fd, values, fmt=">{:d}I"):
        fd.write(struct.pack(fmt.format(len(values)), *values))

    def write_bytes(self, fd, values, fmt=">{:d}s"):
        if len(values) == 0:
            return
        fd.write(struct.pack(fmt.format(len(values)), values))

    def write_uchars(self, fd, values, fmt=">{:d}B"):
        fd.write(struct.pack(fmt.format(len(values)), *values))

    def read_uints(self, fd, n, fmt=">{:d}I"):
        sz = struct.calcsize("I")
        return struct.unpack(fmt.format(n), fd.read(n * sz))

    def read_bytes(self, fd, n, fmt=">{:d}s"):
        sz = struct.calcsize("s")
        return struct.unpack(fmt.format(n), fd.read(n * sz))[0]

    def read_uchars(self, fd, n, fmt=">{:d}B"):
        sz = struct.calcsize("B")
        return struct.unpack(fmt.format(n), fd.read(n * sz))

    def enc_Semantic_information(self, mikEncoder_input_image_path):
        # 1、get Semantic information
        if args.device == 'cuda':
            torch.cuda.synchronize()
        if args.ss_enabled_flag:
            instances_list, h1, w1 = self.detect_bboxes(self.detector, mikEncoder_input_image_path)
            msk, group_msk, msk_objects = self.get_group_msk(h1, w1, instances_list)
            group_msk = torch.from_numpy(group_msk).unsqueeze(0).unsqueeze(0).float()
            if args.ss_fg_only:
                if group_msk.sum() != 0:
                    group_msk[group_msk == 0] = -1
        else:
            group_msk, instances_list = None, None

        # 2、compress Semantic information
        x, hx, wx = load_img(mikEncoder_input_image_path, padding=True, factor=self.padding_factor)
        _, c, h, w = x.shape
        bs_header = self.enc_header(
            hx, wx, h, w, args.ss_enabled_flag, group_msk,
            instances_list, args.ss_w_bboxes_flag, args.texture_codec_idx)

        return bs_header

    def enc_header(
            self, hx, wx, h, w, ss_enabled_flag, group_msk,
            instances_list, ss_w_bboxes_flag, texture_codec_idx):
        # # h, w
        # bs_hx_wx = pack_uints((hx, wx))
        # byte_stream = bs_hx_wx

        # # - texture codec
        # bs_texture_codec_idx = pack_uints((texture_codec_idx,))
        # byte_stream = bs_texture_codec_idx

        # - semantic_structured_enabled_flag
        byte_stream = pack_bool(ss_enabled_flag)

        if ss_enabled_flag:
            # - group mask's block-size
            ss_block_size = args.ss_block_size
            assert ss_block_size in [16, 32, 64, 128]
            bs_ss_block_size = pack_uints((ss_block_size,))
            byte_stream += bs_ss_block_size

            # - group msk
            group_msk_scale = ss_block_size // 16
            group_msk = torch.nn.functional.interpolate(
                group_msk, scale_factor=1 / group_msk_scale, mode='nearest')
            assert len(group_msk.unique()) < self.max_group_numbers
            cdf_group_msk = self.get_cdf_group_msk(h, w, ss_block_size)
            sym = group_msk.short() + 1  # -1 means not compress.
            # todo : change not compress to not transmit.
            bs_group_msk = torchac.encode_float_cdf(cdf_group_msk, sym, check_input_bounds=True)
            group_msk_length = len(bs_group_msk)
            bs_group_msk_length = pack_uints((group_msk_length,))
            byte_stream += bs_group_msk_length
            byte_stream += bs_group_msk

            # - bounding boxes
            byte_stream += pack_bool(ss_w_bboxes_flag)

            if ss_w_bboxes_flag:
                n_bboxes = len(instances_list)
                bs_n_bboxes = pack_uints((n_bboxes,))
                byte_stream += bs_n_bboxes
                for instance in instances_list:
                    bbox = [round(each) for each in instance['bbox']]
                    x, y, w, h = bbox
                    category_id = instance['category_id']

                    bs_bbox = pack_uints((x, y, w, h, category_id))
                    byte_stream += bs_bbox
        return byte_stream

    def dec_header(self, byte_stream, wx, hx):
        header = {}
        # - decode h, w first.
        # shape, byte_stream = unpack_uints(byte_stream, 2)
        # hx, wx = shape
        header['hx'], header['wx'] = hx, wx

        # # - texture codec
        # texture_codec_idx, byte_stream = unpack_uints(byte_stream, 1)
        # texture_codec_idx = texture_codec_idx[0]
        # header['texture_codec_idx'] = texture_codec_idx

        # - decode semantic_structured_enabled_flag
        ss_enabled_flag, byte_stream = unpack_bool(byte_stream)
        ss_enabled_flag = ss_enabled_flag[0]
        header['ss_enabled_flag'] = ss_enabled_flag

        if ss_enabled_flag:
            # - decode group mask's block-size
            ss_block_size, byte_stream = unpack_uints(byte_stream, 1)
            ss_block_size = ss_block_size[0]

            # - decode group msk
            group_msk_length, byte_stream = unpack_uints(byte_stream, 1)
            group_msk_length = group_msk_length[0]
            bs_group_msk = byte_stream[:group_msk_length]
            h = int(np.ceil(hx / self.padding_factor) * self.padding_factor)
            w = int(np.ceil(wx / self.padding_factor) * self.padding_factor)
            cdf_group_msk = self.get_cdf_group_msk(h, w, ss_block_size)
            byte_stream = byte_stream[group_msk_length:]
            group_msk = torchac.decode_float_cdf(cdf_group_msk, bs_group_msk) - 1
            group_msk_scale = ss_block_size // 16
            group_msk = torch.nn.functional.interpolate(
                group_msk.float(), scale_factor=group_msk_scale, mode='nearest').short()
            header['group_msk'] = group_msk

            # - decode bounding boxes
            ss_w_bboxes_flag, byte_stream = unpack_bool(byte_stream)
            ss_w_bboxes_flag = ss_w_bboxes_flag[0]
            header['ss_w_bboxes_flag'] = ss_w_bboxes_flag
            if ss_w_bboxes_flag:
                header['bboxes'] = []
                n_bboxes, byte_stream = unpack_uints(byte_stream, 1)
                n_bboxes = n_bboxes[0]
                for i in range(n_bboxes):
                    bbox, byte_stream = unpack_uints(byte_stream, 5)
                    header['bboxes'].append(bbox)
        return header, byte_stream


class SemanticStructuredFeatureCoding_MCM(SemanticStructuredFeatureCoding):
    def __init__(self, device):
        super().__init__()
        self.device = device
        # bitstream structure
        ## image header
        self.bsFormatIH1Enc = '''
          hex:32=icm_header_start_code,
          hex:4=profile_id,
          uint:8=z_width_minus1,
          uint:8=z_height_minus1,
          uint:1=marker_bit,
          uint:8=feature_type_id,
          bool:1=image_structure_enabled_flag,
          bool:1=image_rec_enabled_flag,
          uint:1=marker_bit,
        '''
        self.bsFormatIH1Dec = '''
          hex:32,
          hex:4,
          uint:8,
          uint:8,
          uint:1,
          uint:8,
          bool:1,
          bool:1,
          uint:1,
        '''
        self.bsFormatIH2Enc = '''
          uint:16=image_height_minus1,
          uint:1=marker_bit,
          uint:16=image_width_minus1,
        '''
        self.bsFormatIH2Dec = '''
          uint:16,
          uint:1,
          uint:16,
        '''
        self.bsFormatIHextEnc = '''
          bool:1=imh_extension_flag,
        '''
        self.bsFormatIHextDec = '''
          bool:1,
        '''
        self.bsFormatIHnoStructEnc = self.bsFormatIH1Enc + self.bsFormatIHextEnc
        self.bsFormatIHwithStructEnc = self.bsFormatIH1Enc + self.bsFormatIH2Enc + self.bsFormatIHextEnc
        ## image structure data
        self.bsFormatIS1Enc = '''
          uint:4=group_mask_block_size_id,
        '''
        self.bsFormatIS1Dec = '''
          uint:4,
        '''
        ### Note: group_mask_value is in loop and will be signaled in the write process.
        self.bsFormatIS3Enc = '''
          bool:1=bounding_boxes_enabled_flag,
        '''
        self.bsFormatIS3Dec = '''
          bool:1,
        '''
        self.bsFormatIS4Enc = '''
          uint:16=bounding_boxes_num_minus1,
        '''
        self.bsFormatIS4Dec = '''
          uint:16,
        '''
        self.bsFormatIS5LoopEnc = '''
          uint:14=bounding_box_x,
          uint:14=bounding_box_y,
          uint:14=bounding_box_h,
          uint:14=bounding_box_w,
          uint:14=bounding_box_category_id,
        '''
        self.bsFormatIS5LoopDec = '''
          uint:14,
          uint:14,
          uint:14,
          uint:14,
          uint:14,
        '''
        self.bsFormatISextEnc = '''
          bool:1=isd_extension_flag,
        '''
        self.bsFormatISextDec = '''
          bool:1,
        '''
        ## image feature data
        self.bsFormatIF1Enc = '''
          uint:5=rate_control_q_id,
        '''
        self.bsFormatIF1Dec = '''
          uint:5,
        '''
        ### Note: z and y are in loop and will be signaled in the write process.
        self.bsFormatIFextEnc = '''
          bool:1=ifd_extension_flag
        '''
        self.bsFormatIFextDec = '''
          bool:1
        '''
        ## image rec data
        self.bsFormatIREnc = '''
          uint:6=crop_left_size,
          uint:6=crop_right_size,
          uint:6=crop_upper_size,
          uint:6=crop_bottom_size,
          uint:4=rec_image_format_id,
          uint:1=bit_depth_id,
        '''
        self.bsFormatIRDec = '''
          uint:6,
          uint:6,
          uint:6,
          uint:6,
          uint:4,
          uint:1,
        '''

    def compress(self,
                 dtmV_input_files_dir,
                 dtmV_output_bitstream_dir,
                 mikEncoder_encode_quality,
                 mikEncoder_logdir,
                 rec_img, rec_image_format, rec_yuv_bit_depth,
                 rate_control_flag, rate_control_target_bit, rate_control_model_path,
                 parallel_computing=True):

        # 1、Load model weight and related parameters
        cfg = self.setup_cfg(args)
        logger = setup_logger(name="Encoder")
        compressai.set_entropy_coder(args.coder)
        # network structure
        feature_extractor = build_feature_extractor()
        feature_coding = build_feature_coding_Mean_MCM_Scale(quality=3, parallel_computing=parallel_computing)
        encode_model = MIKImageEncoder(feature_extractor, feature_coding)
        encode_model.to(self.device)
        if rate_control_flag:
            rate_control_net = build_rate_control_net(M=64)
            rate_control_net_model = RateControlNet(rate_control_net)
            rate_control_net_model.to(self.device)

        # model weight
        model_path = os.path.join(mikCodec_model_path, "dtm-V_entropy_vm_1_270000.pth")
        checkpoint = torch.load(model_path, map_location=self.device)
        encode_model.feature_extractor.load_state_dict(checkpoint['feature_extractor'])
        encode_model.feature_coding.gaussian_conditional.scale_table = feature_coding.gaussian_conditional.scale_table.to(
            torch.int32)  # add
        encode_model.feature_coding.load_state_dict(checkpoint['feature_coding'])
        if rate_control_flag:
            rate_control_checkpoint = torch.load(rate_control_model_path, map_location=self.device)
            rate_control_net_model.rate_control_net.load_state_dict(rate_control_checkpoint['q_decision_net'])
            rate_control_net_model.eval()

        # 2、Quantitative model weight related parameter
        loaded_per_channel_shifts = checkpoint['per_channel_shifts']
        loaded_feature_coding_per_channel_shifts = loaded_per_channel_shifts['feature_coding']
        encode_model.feature_coding._update_per_channel_shifts(loaded_feature_coding_per_channel_shifts)
        encode_model.eval()

        # 3、Start encode
        print(
            "***************************************************************************************************************")
        logger.info("Start encode...")
        for img_file in os.listdir(dtmV_input_files_dir):
            dtm_v_encoder_start_time_all = time.time()
            image_name = img_file.split(".")[0]
            dtmV_input_image_path = os.path.join(dtmV_input_files_dir, img_file)  # Encoder input image path
            dtmV_output_bitstream_path = os.path.join(dtmV_output_bitstream_dir,
                                                      f"{image_name}.bin")  # Encoder bitstream path

            # (1) Get and compress Semantic information
            bs_header = self.enc_Semantic_information(dtmV_input_image_path)

            # (2) Image preprocess
            input_image = read_image(dtmV_input_image_path, format="BGR")
            num_channels = len(cfg.MODEL.PIXEL_MEAN)
            pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(num_channels, 1, 1).to(self.device)
            pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(num_channels, 1, 1).to(self.device)
            preprocess_image = preprocess_image_data(input_image, pixel_mean, pixel_std, self.device)
            _, _, preprocess_image_H, preprocess_image_W = preprocess_image.shape

            # (3) Initialize encoder qmap
            if rate_control_flag:  # Enable rate control tool
                extractor_features = encode_model.feature_extractor(preprocess_image)
                g_a_feature = encode_model.feature_coding.g_a(extractor_features)
                rate_control_target_bit_tensor = torch.tensor(float(rate_control_target_bit)).unsqueeze(0).unsqueeze(0).to(device)
                mikEncoder_encode_quality = rate_control_net_model(g_a_feature, rate_control_target_bit_tensor)

            q_map_h = int(preprocess_image_H / 16)
            q_map_w = int(preprocess_image_W / 16)
            q_map_factor = rate_control_index_table[mikEncoder_encode_quality]
            q_map = torch.full((q_map_h, q_map_w), q_map_factor).to(device)
            q_map_encoder = q_map.unsqueeze(dim=0).unsqueeze(dim=0).to(torch.float32)

            # (4) Compress image
            dtm_v_encoder_start_time_model = time.time()
            if rate_control_flag:  # Enable rate control tool
                out_enc = encode_model.feature_coding.compress(g_a_feature, q_map_encoder, rate_control_flag)
            else:
                out_enc = encode_model(preprocess_image, q_map_encoder, rate_control_flag)
            dtm_v_encoder_end_time_model = time.time()

            # (5) Output bitstream
            ## (5-1) init bitstream
            bs = Bits()
            H, W, _ = input_image.shape
            shape = out_enc["shape"]
            ## (5-2) set image header
            rec_img_flag = rec_img.lower() == 'true'
            structure_data_flag = False
            fmtIH = self.bsFormatIHwithStructEnc if structure_data_flag else self.bsFormatIHnoStructEnc
            dataIH = {
                'icm_header_start_code': '0x00000180',
                'profile_id': '0x2' if rec_img_flag else '0x1',
                'z_width_minus1': shape[1] - 1,
                'z_height_minus1': shape[0] - 1,
                'marker_bit': 1,
                'feature_type_id': 0,  # 0:faster RCNN, 1: mask RCNN, 2:keypoint RCNN
                'image_structure_enabled_flag': structure_data_flag,
                'image_rec_enabled_flag': rec_img_flag,
            }
            if structure_data_flag:
                dataIH.update({
                    'image_height_minus1': H - 1,
                    'marker_bit': 1,
                    'image_width_minus1': W - 1,
                })
            dataIH.update({
                'imh_extension_flag': 0,
            })
            bsIH = bitstring.pack(fmtIH, **dataIH)
            bs = bs + bsIH.tobytes()  # byte alignment is done by tobytes()
            ## (5-3) set image structure data
            ### TODO: currently do not write structure data.
            if structure_data_flag:
                # Semantic information
                bsIS = struct.pack('>I', len(bs_header))
                bsIS = bsIS + Bits(bs_header)
                bs = bs + bsIS.tobytes()
            ## (5-4) set image feature data
            fmtIF = self.bsFormatIF1Enc
            dataIF = {
                'rate_control_q_id': mikEncoder_encode_quality,
            }
            bsIF = bitstring.pack(fmtIF, **dataIF)
            for s in out_enc["strings"][::-1]:  # first z then y.
                # TODO: should not signal the length of string.
                strTmp = struct.pack(">{:d}s".format(len(s[0])), s[0])
                bsIF = bsIF + struct.pack('>I', len(strTmp) * 8)
                bsIF = bsIF + strTmp
            fmtIF = self.bsFormatIFextEnc
            dataIF = {
                'ifd_extension_flag': 0,
            }
            bsIF = bsIF + bitstring.pack(fmtIF, **dataIF)
            bs = bs + bsIF.tobytes()  # byte alignment is done by tobytes()
            ## (5-4) set image rec data
            ### （5-4-1） get pad size.
            h, w = H, W
            size = args.image_resize_xmin
            max_size = args.image_resize_xmax
            scale = size * 1.0 / min(h, w)
            if h < w:
                newh, neww = size, scale * w
            else:
                newh, neww = scale * h, size
            if max(newh, neww) > max_size:
                scale = max_size * 1.0 / max(newh, neww)
                newh = newh * scale
                neww = neww * scale
            neww = int(neww + 0.5)
            newh = int(newh + 0.5)
            padding_bottom = (newh // 64 + 1) * 64 - newh if not newh % 64 == 0 else 0
            padding_right = (neww // 64 + 1) * 64 - neww if not neww % 64 == 0 else 0
            padding_left = 0
            padding_top = 0
            ### (5-4-2)get rec_image_format_id and bit_depth_id.
            reverse_rec_image_format_table = {val: key for key, val in rec_image_format_table.items()}
            rec_image_format_id = reverse_rec_image_format_table.get(rec_image_format, "Value not found")
            reverse_rec_yuv_bit_depth_table = {val: key for key, val in rec_yuv_bit_depth_table.items()}
            bit_depth_id = reverse_rec_yuv_bit_depth_table.get(rec_yuv_bit_depth, "Value not found")
            ### (5-4-3) put bits.
            fmtIR = self.bsFormatIREnc
            dataIR = {
                'crop_left_size': padding_left,
                'crop_right_size': padding_right,
                'crop_upper_size': padding_top,
                'crop_bottom_size': padding_bottom,
                'rec_image_format_id': rec_image_format_id,  # 0:"yuv420p",1:"yuv422p",2:"yuv444p",3:"sRGB"
                'bit_depth_id': bit_depth_id,  # 0:8,1:10
            }
            bsIR = bitstring.pack(fmtIR, **dataIR)
            bs = bs + bsIR.tobytes()  # byte alignment is done by tobytes().
            ## (5-5) set Pseudo start code.
            ### TODO: should check Pseudo start.
            ## (5-6) write bits to file.
            with Path(dtmV_output_bitstream_path).open("wb") as f:
                Bits(bs).tofile(f)

            # (6) Statistics related parameters
            # time
            dtm_v_encoder_end_time_all = time.time()
            dtm_v_encoder_cost_time_all = dtm_v_encoder_end_time_all - dtm_v_encoder_start_time_all
            dtm_v_encoder_cost_time_model = dtm_v_encoder_end_time_model - dtm_v_encoder_start_time_model
            # bpp
            pixel = W * H
            size = os.path.getsize(dtmV_output_bitstream_path)
            bpp_rate = float(size) * 8 / pixel

            # (7) Output log
            info_path = os.path.join(mikEncoder_logdir, f"{image_name}_enc_info_{mikEncoder_encode_quality}.txt")
            info_txt = open(info_path, 'a')
            info_txt.write(
                f"Encode on:{dtmV_input_image_path},bpp:{bpp_rate},enc_all_cost_time:{dtm_v_encoder_cost_time_all} [s],enc_model_cost_time:{dtm_v_encoder_cost_time_model} [s]")
            info_txt.close()
            logger.info(
                f"Inference on image {dtmV_input_image_path}, enc_all_cost_time:{dtm_v_encoder_cost_time_all} [s],enc_model_cost_time:{dtm_v_encoder_cost_time_model} [s], bpp: {bpp_rate}")

        print("Done!")
        print(
            "***************************************************************************************************************")

    def decompress(self, dtmV_input_bitstream_dir, dtmV_output_files_dir, mikCodec_model_path, mikDecoder_logdir,
                   rec_model_path, dtmV_output_recimg_dir, parallel_computing=True):
        compressai.set_entropy_coder(args.coder)
        logger = setup_logger(name="Decoder")
        # (1) Load model weight and related parameters
        # network structure
        feature_coding = build_feature_coding_Mean_MCM_Scale(quality=3, parallel_computing=parallel_computing)
        feature_adapter = build_feature_adapter(128, 256)
        decode_model = MIKImageDecoder(feature_coding, feature_adapter)
        decode_model.to(self.device)
        rec_img_model = build_rec_model()

        # model weight
        model_path = os.path.join(mikCodec_model_path, "dtm-V_entropy_vm_1_270000.pth")
        checkpoint = torch.load(model_path, map_location=args.device)
        decode_model.feature_coding.gaussian_conditional.scale_table = feature_coding.gaussian_conditional.scale_table.to(
            torch.int32)  # add
        decode_model.feature_coding.load_state_dict(checkpoint['feature_coding'])
        rec_img_state_dict = torch.load(rec_model_path, map_location=args.device)
        rec_img_model.load_state_dict(rec_img_state_dict)
        rec_img_model = rec_img_model.to(self.device)
        if args.other_feature_adapter_flag:
            other_feature_adapter_model_path = args.other_feature_adapter_path
            feature_adapter_checkpoint = torch.load(other_feature_adapter_model_path, map_location=args.device)
            decode_model.feature_adapter.load_state_dict(feature_adapter_checkpoint['feature_adapter'])
        else:
            decode_model.feature_adapter.load_state_dict(checkpoint['feature_adapter'])

        # (2) Quantitative model weight related parameter
        loaded_per_channel_shifts = checkpoint['per_channel_shifts']
        loaded_feature_coding_per_channel_shifts = loaded_per_channel_shifts['feature_coding']
        decode_model.feature_coding._update_per_channel_shifts(loaded_feature_coding_per_channel_shifts)
        decode_model.eval()
        print(
            "***************************************************************************************************************")
        logger.info("Start decode...")
        for bin_file in os.listdir(dtmV_input_bitstream_dir):
            dtm_v_decoder_start_time_all = time.time()
            image_name = bin_file.split(".")[0]
            mikDecoder_input_bitstream_path = os.path.join(dtmV_input_bitstream_dir, bin_file)
            mikDecoder_output_reconfeature_path = os.path.join(dtmV_output_files_dir, f"res2_{image_name}.pt")

            # (3) Get bitstream information
            ## (3-1) read bitstream
            bs = BitStream(filename=mikDecoder_input_bitstream_path)
            ## (5-2) read image header
            fmtIH = self.bsFormatIH1Dec  # first read until the structure data in header
            dataList = bs.readlist(fmtIH)
            [icm_header_start_code,
             profile_id,
             z_width_minus1,
             z_height_minus1,
             marker_bit0,
             feature_type_id,
             image_structure_enabled_flag,
             image_rec_enabled_flag,
             marker_bit1,
             ] = dataList
            assert icm_header_start_code == '00000180'
            assert profile_id == '1' or profile_id == '2'
            assert z_width_minus1 > 0 and z_height_minus1 > 0
            assert marker_bit0 == 1 and marker_bit1 == 1
            assert feature_type_id >= 0 and feature_type_id <= 2
            assert image_structure_enabled_flag == 0 or image_structure_enabled_flag == 1
            assert image_rec_enabled_flag == 0 or image_rec_enabled_flag == 1
            if image_structure_enabled_flag:
                fmtIH = self.bsFormatIH2Dec
                dataList = bs.readlist(fmtIH)
                [image_height_minus1,
                 marker_bit,
                 image_width_minus1,
                 ] = dataList
                assert image_height_minus1 > 0 and image_width_minus1 > 0
                assert marker_bit == 1
            fmtIH = self.bsFormatIHextDec
            bs.readlist(fmtIH)  # skip the extension flag
            bs.bytealign()  # skip to the next byte
            ## (5-3) read structure data
            if image_structure_enabled_flag:
                # TODO: currently do not read structure data.
                isStrlen = bs.read('uint:32')
                isStr = bs.read(isStrlen)
                byte_stream = isStr.tobytes()
            ## (5-4) read feature data
            fmtIF = self.bsFormatIF1Dec
            dataList = bs.readlist(fmtIF)
            rate_control_q_id_minus1 = dataList[0]
            # TODO: should not signal the length of string.
            zStrlen = bs.read('uint:32')
            zStr = bs.read(zStrlen)
            yStrlen = bs.read('uint:32')
            yStr = bs.read(yStrlen)
            fmtIF = self.bsFormatIFextDec
            bs.readlist(fmtIF)  # skip the extension flag
            bs.bytealign()  # skip to the next byte
            ## (5-5) read rec data
            fmtIR = self.bsFormatIRDec
            dataList = bs.readlist(fmtIR)
            [crop_left_size,
             crop_right_size,
             crop_upper_size,
             crop_bottom_size,
             rec_image_format_id,
             bit_depth_id,
             ] = dataList
            ## (5-6) set values
            z_width = z_width_minus1 + 1
            z_height = z_height_minus1 + 1
            if image_structure_enabled_flag:
                image_height = image_height_minus1 + 1
                image_width = image_width_minus1 + 1
            decode_quality = rate_control_q_id_minus1
            # TODO
            shape = [z_height, z_width]
            strings = []
            s = yStr.tobytes()  # first y then z
            strings.append([s])
            s = zStr.tobytes()
            strings.append([s])
            if image_structure_enabled_flag:
                W, H = image_width, image_height
                header, byte_stream = self.dec_header(byte_stream, W, H)

            # (4) Initialize decoder qmap
            q_map_h = z_height * 4
            q_map_w = z_width * 4
            q_map_factor = rate_control_index_table[decode_quality]
            q_map = torch.full((q_map_h, q_map_w), q_map_factor).to(device)
            q_map_decoder = q_map.unsqueeze(dim=0).unsqueeze(dim=0).to(torch.float32)
            dtm_v_decoder_start_time_model = time.time()

            # (5) Decompress bitstream
            with torch.no_grad():
                feature_out = decode_model(strings, shape, q_map_decoder)
            dtm_v_decoder_end_time_model = time.time()

            # (6) Save feature
            res2_ete_codec = feature_out
            torch.save(res2_ete_codec, mikDecoder_output_reconfeature_path)

            # (7) Reconstruction
            if image_rec_enabled_flag:
                if not os.path.exists(dtmV_output_recimg_dir):
                    os.makedirs(dtmV_output_recimg_dir)
                dtm_v_decoder_start_time_rec_img = time.time()
                rec_img_Tensor = rec_img_model(res2_ete_codec).squeeze(0).permute(1, 2, 0)
                dtm_v_decoder_end_time_rec_img = time.time()
                rec_img_np = rec_img_Tensor.detach().cpu().data.numpy()[:, :, ::-1]
                rec_img = Image.fromarray(rec_img_np.astype(np.uint8))
                rec_img_out = rec_img.crop(
                    (crop_left_size, crop_upper_size, rec_img.size[0] - crop_right_size,
                     rec_img.size[1] - crop_bottom_size))

                if rec_image_format_id == 3:
                    dtmV_output_recimg_path = os.path.join(dtmV_output_recimg_dir,
                                                           rec_image_format_table[rec_image_format_id],
                                                           f"{image_name}.png")
                    if not os.path.exists(os.path.dirname(dtmV_output_recimg_path)):
                        os.makedirs(os.path.dirname(dtmV_output_recimg_path))
                    # (7-1)Save sRGB
                    rec_img_out.save(dtmV_output_recimg_path, quality=100)
                if rec_image_format_id in [0, 1, 2]:
                    rec_image_format = rec_image_format_table[rec_image_format_id]
                    rec_yuv_bit = rec_yuv_bit_depth_table[bit_depth_id]
                    # (7-2)Reconstruct yuv from sRGB

                    yuv_data, img_w, img_h = png_to_yuv(rec_image_format, rec_yuv_bit, rec_img_out)

                    dtmV_output_recyuv_dir = os.path.join(dtmV_output_recimg_dir, rec_image_format + f"_{rec_yuv_bit}")
                    dtmV_output_recimg_path = os.path.join(dtmV_output_recyuv_dir,
                                                           f"{image_name}_{img_w}X{img_h}_{rec_image_format}_{rec_yuv_bit}.yuv")
                    if not os.path.exists(os.path.dirname(dtmV_output_recimg_path)):
                        os.makedirs(os.path.dirname(dtmV_output_recimg_path))
                    with open(dtmV_output_recimg_path, 'wb') as f:
                        f.write(yuv_data)

            # (8) Statistics related parameters
            # time
            dtm_v_decoder_end_time_all = time.time()
            dtm_v_decoder_cost_time_all = dtm_v_decoder_end_time_all - dtm_v_decoder_start_time_all
            dtm_v_decoder_cost_time_model = dtm_v_decoder_end_time_model - dtm_v_decoder_start_time_model
            logger.info(
                f"Reconstructing from bitstream {mikDecoder_input_bitstream_path}, dec_all_cost_time: {dtm_v_decoder_cost_time_all} [s],dec_model_cost_time:{dtm_v_decoder_cost_time_model} [s]")
            if image_rec_enabled_flag:
                dtm_v_decoder_cost_time_rec_img = dtm_v_decoder_end_time_rec_img - dtm_v_decoder_start_time_rec_img
                logger.info(
                    f"Reconstruct {dtmV_output_recimg_path} done! rec_model_cost_time:{dtm_v_decoder_cost_time_rec_img} [s]")

            info_path = os.path.join(mikDecoder_logdir, f"{image_name}_dec_info_{decode_quality}.txt")
            info_txt = open(info_path, 'a')

            info_txt.write(
                f"Reconstruct features from bitstream {mikDecoder_input_bitstream_path}, dec_all_cost_time: {dtm_v_decoder_cost_time_all} [s],dec_model_cost_time:{dtm_v_decoder_cost_time_model} [s]")
            if image_rec_enabled_flag:
                info_txt.write(
                    f"Reconstruct {dtmV_output_recimg_path} done! rec_model_cost_time:{dtm_v_decoder_cost_time_rec_img} [s]")
            info_txt.close()
        print("Done!")
        print(
            "***************************************************************************************************************")


if __name__ == '__main__':
    # here is an example of compressing and decompressing.
    with torch.no_grad():
        if args.device == "gpu":
            device = "cuda"
        else:
            device = "cpu"

        mikCodec_MCM = SemanticStructuredFeatureCoding_MCM(device)  # FeatureCoding
        mikCodec_model_path = args.mik_mcm_model_path  # model path
        parallel_computing = args.parallel_computing.lower() == 'true'

        if args.mode == 'compress':
            # DTM-V-Encoder parameters
            dtmV_input_files_dir = args.input_files_dir  # Encoder input files dir
            dtmV_output_bitstream_dir = args.byte_stream_dir  # Encoder output bitstream dir
            dtmV_encode_quality = args.quality  # Encoder quality
            dtmV_encode_logdir = args.save  # Encoder log save dir
            rec_img = args.rec_img

            rec_image_format = args.rec_image_format
            rec_yuv_bit_depth = args.rec_yuv_bit_depth

            # TOOLS
            # rate control tool
            rate_control_flag = args.rate_control_flag
            rate_control_target_bit = args.rate_control_target_bit
            rate_control_model_path = args.rate_control_model_path

            if not os.path.exists(dtmV_output_bitstream_dir):
                os.makedirs(dtmV_output_bitstream_dir)
            if not os.path.exists(dtmV_encode_logdir):
                os.makedirs(dtmV_encode_logdir)

            # encode
            mikCodec_MCM.compress(dtmV_input_files_dir,
                                  dtmV_output_bitstream_dir,
                                  dtmV_encode_quality,
                                  dtmV_encode_logdir,
                                  rec_img, rec_image_format, rec_yuv_bit_depth,
                                  rate_control_flag, rate_control_target_bit, rate_control_model_path
                                  )
        elif args.mode == 'decompress':
            # DTM-V-Decoder parameters
            dtmV_input_bitstream_dir = args.byte_stream_dir  # Decoder input bitstream path
            dtmV_output_files_dir = args.output_files_dir  # Decoder output recon feature path
            dtmV_decode_logdir = args.save  # Decoder log save dir
            dtmV_output_recimg_dir = args.rec_imgs_dir
            rec_model_path = args.rec_model_path
            if not os.path.exists(dtmV_output_files_dir):
                os.makedirs(dtmV_output_files_dir)
            if not os.path.exists(dtmV_decode_logdir):
                os.makedirs(dtmV_decode_logdir)

            # decode
            mikCodec_MCM.decompress(dtmV_input_bitstream_dir, dtmV_output_files_dir,
                                    mikCodec_model_path, dtmV_decode_logdir,
                                    rec_model_path, dtmV_output_recimg_dir, parallel_computing=parallel_computing)

        else:
            raise NotImplementedError
