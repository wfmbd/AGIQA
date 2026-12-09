import numpy as np
from scipy.ndimage import zoom, generic_filter
from scipy.special import logsumexp
from skimage.util.shape import view_as_windows
from skimage.feature import local_binary_pattern

import torch
import torch.nn as nn

from PIL import Image

from matplotlib import pyplot as plt

from utils.logging import log_warn
from utils.misc.temporary_numpy_seed import TemporaryNumpySeed
from scipy.ndimage import uniform_filter

GRID_TYPE_PERTURBED = 1
DEFAULT_NUM_SAMPLES_RATIO = 1.7
GRID_TYPE_PERTURBED_AMOUNT = 0.2
DIFF_TYPE_TEXTURE = 2     


def pil2np(img, prenormalize=True):
    im = np.array(img).astype(float)
    if prenormalize:
        im -= im.min()
        im /= (im.max() + 1e-8)
    return im

class PatchSampler:
    def __init__(self,

                 diff_pow=1.0,
                 grid_type=GRID_TYPE_PERTURBED,
                 perturbed_amount=GRID_TYPE_PERTURBED_AMOUNT):

        self.diff_pow   = diff_pow
        self.grid_type  = grid_type
        self.perturbed_amount = perturbed_amount

    def __call__(self, h, w, ho, wo, diff=None, num_samples=1, debug=False):
        return self.get_sample_params(h, w, ho, wo, diff=diff,
                                      num_samples=num_samples, debug=debug)

    def get_sample_params(self, h, w, ho, wo, diff=None, num_samples=1, debug=False):

        if diff is None:
            raise ValueError("纹理复杂度图必须提供")

        # 归一化纹理权重
        sample_prob = diff.astype(float)
        if np.std(sample_prob) > 1e-6:
            sample_prob = sample_prob / np.std(sample_prob)
        else:
            sample_prob = np.ones_like(sample_prob)
        sample_prob = sample_prob / np.sum(sample_prob)

        return self.stratified_grid_sampling(
            h, w, ho, wo, sample_prob=sample_prob,
            num_samples=num_samples, debug=debug)
    

    
    def compute_diff(self, pil_imgs, diff_pow=None):

        diff_pow = diff_pow or self.diff_pow
        im = pil2np(pil_imgs[0])
        gray = im if im.ndim == 2 else (0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2])


        window_size = 3                      
        mean = uniform_filter(gray, size=window_size)
        mean_sq = uniform_filter(gray * gray, size=window_size)
        var = mean_sq - mean * mean          
        var = np.clip(var, 0, None)          

        if var.max() > 0:
            var = var / var.max()
        diff = np.power(var, diff_pow)

        if np.std(diff) > 1e-6:
            diff = diff / np.std(diff)
        else:
            diff = np.zeros_like(diff)

        return diff
    
    


    def stratified_grid_sampling(self, h, w, ho, wo, sample_prob, num_samples=1,
                                 debug=False):
        cell_size = max(1, int(np.sqrt(h * w / num_samples)))
        sh = max(1, int(np.ceil((h - ho) / cell_size)))
        sw = max(1, int(np.ceil((w - wo) / cell_size)))

        probs = np.zeros((cell_size * sh + ho, cell_size * sw + wo))
        probs[:h, :w] = sample_prob.reshape(h, w)

        probs_win = view_as_windows(probs, (cell_size + ho - 1, cell_size + wo - 1),
                                    (cell_size, cell_size))
        probs_sum = np.sum(probs_win, axis=(2, 3))
        probs_sum = probs_sum / np.sum(probs_sum)

        num_patches_cells = np.ceil(probs_sum * num_samples).astype(int)

        num_patches_cells = num_patches_cells.flatten()
        while num_samples != num_patches_cells.sum():
            delta = num_patches_cells.sum() - num_samples
            idx = np.random.choice(len(num_patches_cells), abs(delta), p=num_patches_cells / num_patches_cells.sum())
            num_patches_cells[idx] = np.maximum(num_patches_cells[idx] - np.sign(delta), 0)
        num_patches_cells = num_patches_cells.reshape(probs_sum.shape)


        samples = []
        for j in range(num_patches_cells.shape[0]):
            for i in range(num_patches_cells.shape[1]):
                n = num_patches_cells[j, i]
                if n == 0:
                    continue
                x = (i + np.random.rand(n)) * cell_size
                y = (j + np.random.rand(n)) * cell_size
                x = np.clip(x, 0, w - wo)
                y = np.clip(y, 0, h - ho)
                samples.append(np.stack([y, x], axis=0))
        samples = np.concatenate(samples, axis=1)[:, :num_samples]
        return samples


def compute_patch_num_scales(patch_num_scales, h, w, ho, wo):
    patch_dim_m = max(ho, wo)

    if 1 < patch_num_scales:
        dim_max = min(h, w)
        patch_num_scales_max = 0
        while 1 < dim_max:
            patch_num_scales_max += 1
            dim_max = (dim_max - patch_dim_m) / 2
        return max(1, min(patch_num_scales_max - 1, patch_num_scales))

    else:
        return 1


def compute_num_pixels(patch_count, patch_num_scales, scale_num_samples_ratio=DEFAULT_NUM_SAMPLES_RATIO):
    num_patches = compute_num_patches_per_scale(patch_count, patch_num_scales, scale_num_samples_ratio)
    return compute_num_pixels_for_patches(num_patches)


def compute_num_pixels_for_patches(num_patches):
    patch_num_scales = len(num_patches)
    num_pixels = 2 ** (2 * np.flip(np.arange(patch_num_scales))) * 16 * 16 
    num_pixels = num_pixels * num_patches  
    num_pixels = np.sum(num_pixels)  
    return num_pixels


def compute_num_patches_per_scale(patch_count, patch_num_scales, scale_num_samples_ratio):

    num_patches = 2 ** (scale_num_samples_ratio * np.arange(patch_num_scales))
    num_patches = np.ceil(num_patches * patch_count / np.sum(num_patches)).astype(int)
    cum_samples = np.cumsum(num_patches)
    for i in range(patch_num_scales):
        if patch_count <= cum_samples[i]:
            num_patches[i] -= cum_samples[i] - patch_count
            num_patches[i + 1:] = 0
            break
    return num_patches


def get_iqa_patches(imgs: (tuple, list),
                    tensors: (tuple, list),
                    patch_count,
                    patch_dim,
                    patch_sampler: PatchSampler,
                    patch_num_scales,
                    scale_num_samples_ratio=DEFAULT_NUM_SAMPLES_RATIO,
                    use_aligned_patches=True,
                    randomize_patch_scale_order=False,
                    random_seed=None,
                    debug=False,
                    ):
  
    num_imgs = len(imgs)

    if num_imgs != len(tensors):
        raise ValueError("get_iqa_patches(): Image and Tensor counts should match.")
    if patch_count < patch_num_scales:
        raise ValueError("get_iqa_patches(): number of patches larger than the number of scales.")


    with TemporaryNumpySeed(random_seed):
        img_ref = imgs[0]
        if isinstance(img_ref, Image.Image):
            height, width = img_ref.height, img_ref.width
        elif isinstance(img_ref, np.ndarray):
            height, width = img_ref.shape[:2]
        else:
            raise TypeError("Unsupported input")



        patch_indices = None
        if randomize_patch_scale_order:
            patch_indices = np.random.permutation(patch_count)

        diff = patch_sampler.compute_diff(imgs)
        patch_num_scales = compute_patch_num_scales(patch_num_scales, height, width, patch_dim, patch_dim)
        num_patches = compute_num_patches_per_scale(patch_count, patch_num_scales, scale_num_samples_ratio)

        use_scales = 1 < patch_num_scales



        patch_dims = np.array([patch_dim // 2, patch_dim // 2], np.float32).reshape(1, 2)

        def compute_patch_sampling(h, w, num_patches, diff):
            return patch_sampler.get_sample_params(
                h, w, patch_dim, patch_dim, diff=diff, num_samples=num_patches,
            )


        def get_tensors_patches(k, tensor, patch_indices, _pos, _scales):
            _samples = samples[0] if use_aligned_patches else samples[k]
            _offset = 0 if use_aligned_patches else [num_patches_s * i for i in range(num_imgs)][k]


            pos[k, patch_indices] = _pos[_offset: _offset + num_patches_s]
            if use_scales:
                scales[k, patch_indices] = _scales[_offset: _offset + num_patches_s]


            indices = np.arange(patch_dim)  
            indices = np.array(np.meshgrid(indices, indices, indexing="ij"))  

            _samples = _samples.reshape((2, -1, 1, 1)) + indices.reshape((2, 1, patch_dim, patch_dim))
            patches[k, patch_indices] = torch.permute(tensor[:, _samples[0], _samples[1]], dims=(1, 0, 2, 3))


        tensors = torch.stack(tensors, dim=0)
        patches = torch.zeros((num_imgs, patch_count, 3) + (patch_dim, patch_dim), dtype=torch.float32)
        pos = torch.zeros((num_imgs, patch_count, 2), dtype=torch.float32)
        scales = torch.zeros((num_imgs, patch_count), dtype=torch.int) if use_scales else None
        mean_pooler = nn.AvgPool2d(kernel_size=2)  
        num_samples_total = 0
        for scale in range(patch_num_scales):
            num_patches_s = num_patches[-scale - 1]

            h, w = tensors[0].shape[1:3]

            hw2patch_ratio = np.array([h - patch_dim // 2, w - patch_dim // 2], np.float32).reshape(1, 2)

            num_resamples = 1 if use_aligned_patches else len(imgs)
            samples = [compute_patch_sampling(h, w, num_patches_s, diff) for _ in range(num_resamples)]


            _pos = torch.from_numpy(np.concatenate(samples, axis=1))
            _pos = torch.permute(_pos, (1, 0))  
            _pos = (_pos + patch_dims) / hw2patch_ratio  
            _pos = torch.clamp(_pos, 0., 1. - 1e-6)  

            if debug:
                _pos = torch.from_numpy(np.concatenate(samples, axis=1))  
                _pos = torch.permute(_pos, (1, 0))  
                _pos = _pos * (2 ** scale)  

            _scales = None
            if use_scales:

                _scales = torch.zeros(_pos.shape[0], dtype=torch.int)
                _scales[:] = scale  # 1. simply the scale order number


                if debug:
                    _scales[:] = patch_dim * 2 ** scale  


            if patch_indices is None:
                patch_indices_s = slice(num_samples_total, num_samples_total + num_patches_s)
            else:
                patch_indices_s = patch_indices[num_samples_total: num_samples_total + num_patches_s]

            for k, tensor in enumerate(tensors):
                get_tensors_patches(k, tensor, patch_indices_s, _pos, _scales)


            tensors = mean_pooler(tensors)
            if diff is not None:
                diff = mean_pooler(torch.as_tensor(diff).view(1, 1, *diff.shape)).squeeze().numpy()
            num_samples_total += num_patches_s


            if patch_count <= num_samples_total:
                break


    return patches, pos, scales
