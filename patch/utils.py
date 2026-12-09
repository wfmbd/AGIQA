import imageio
import numpy as np
import torch
import torchvision.transforms.functional as functional
from torchvision.models import VGG16_Weights

from PIL import Image

import os


os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  
import cv2


def get_imagenet_transfor_params():
    imagenet_params = VGG16_Weights.IMAGENET1K_V1
    imagenet_transforms = imagenet_params.transforms()
    return imagenet_transforms.mean, imagenet_transforms.std


def normalize_values(v, normalize, normalize_mean_std, vmin=None, vmax=None, vmean=None, vstd=None, inplace=True):
    if not inplace:
        v = v.copy()
    if normalize:
        v -= v.min() if vmin is None else vmin
        v /= v.max() if vmax is None else (vmax - vmin)
    if normalize_mean_std:
        v -= v.mean() if vmean is None else vmean
        v /= v.std() if vstd is None else vstd
    return v


def reverse_values(v, reverse, vmin=None, vmax=None):
    if reverse:
        v = (v.min() if vmin is None else vmin) + (v.max() if vmax is None else vmax) - v
    return v


def imread(path, is_hdr=False):
    if is_hdr:
        img = cv2.imread(path, flags=cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)  
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  
        return img
    else:
        return Image.open(path).convert('RGB')  


def transform_img(
        img: (Image, np.ndarray),
        crop_params=None,
        h_flip=False,
        v_flip=False,
        norm_mean=None,
        norm_std=None,
        grayscale=False,
):



    tensor = functional.to_tensor(img).to(dtype=torch.float32) 


    if crop_params is not None:
        i, j, h, w = crop_params
        tensor = functional.crop(tensor, i, j, h, w)


    if h_flip:
        tensor = functional.hflip(tensor)
    if v_flip:
        tensor = functional.vflip(tensor)

    if grayscale:
        tensor = functional.rgb_to_grayscale(tensor, num_output_channels=3)


    if norm_mean is not None and norm_std is not None:
        tensor = functional.normalize(tensor, norm_mean, norm_std)

    return tensor
