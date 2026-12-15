import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

DATA_RANGE = 255.0
WIN_SIZE = 9
K1 = 0.01
K2 = 0.03
USE_SAMPLE_COVARIANCE = True


def load_image(path):
    with Image.open(path) as img:
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.float64)


def to_gray(img):
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.2125 + img[..., 1] * 0.7154 + img[..., 2] * 0.0721


def psnr(ref, dist, data_range=DATA_RANGE):
    mse = float(np.mean((ref - dist) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / mse))


def _ssim_from_moments(ux, uy, vx, vy, vxy, data_range):
    c1 = (K1 * data_range) ** 2
    c2 = (K2 * data_range) ** 2
    a1 = 2.0 * ux * uy + c1
    a2 = 2.0 * vxy + c2
    b1 = ux ** 2 + uy ** 2 + c1
    b2 = vx + vy + c2
    return (a1 * a2) / (b1 * b2)


def _ssim_local_channel(x, y, data_range, win_size, use_sample_covariance):
    if win_size % 2 == 0:
        raise ValueError("win_size 必须为奇数")
    if win_size > min(x.shape):
        raise ValueError("win_size 不能超过图像边长")

    n = win_size ** 2
    cov_norm = n / (n - 1) if use_sample_covariance else 1.0

    ux = uniform_filter(x, size=win_size)
    uy = uniform_filter(y, size=win_size)
    uxx = uniform_filter(x * x, size=win_size)
    uyy = uniform_filter(y * y, size=win_size)
    uxy = uniform_filter(x * y, size=win_size)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    ssim_map = _ssim_from_moments(ux, uy, vx, vy, vxy, data_range)

    pad = (win_size - 1) // 2
    h, w = ssim_map.shape
    return float(ssim_map[pad:h - pad, pad:w - pad].mean())


def _ssim_global_channel(x, y, data_range, use_sample_covariance):
    n = x.size
    cov_norm = n / (n - 1) if use_sample_covariance else 1.0

    ux = x.mean()
    uy = y.mean()
    vx = cov_norm * ((x * x).mean() - ux * ux)
    vy = cov_norm * ((y * y).mean() - uy * uy)
    vxy = cov_norm * ((x * y).mean() - ux * uy)

    return float(_ssim_from_moments(ux, uy, vx, vy, vxy, data_range))


def _per_channel(ref, dist, fn, *args):
    if ref.shape != dist.shape:
        raise ValueError("参考图像与失真图像尺寸不一致：%s vs %s" % (ref.shape, dist.shape))
    if ref.ndim == 2:
        return fn(ref, dist, *args)
    return float(np.mean([
        fn(ref[..., c], dist[..., c], *args) for c in range(ref.shape[2])
    ]))


def ssim(ref, dist, data_range=DATA_RANGE, win_size=WIN_SIZE,
         use_sample_covariance=USE_SAMPLE_COVARIANCE):
    return _per_channel(ref, dist, _ssim_local_channel,
                        data_range, win_size, use_sample_covariance)


def global_ssim(ref, dist, data_range=DATA_RANGE,
                use_sample_covariance=USE_SAMPLE_COVARIANCE):
    return _per_channel(ref, dist, _ssim_global_channel,
                        data_range, use_sample_covariance)


def reference_name(dist_name):
    stem, ext = os.path.splitext(dist_name)
    return stem.split(".")[0] + ext


def list_distorted(dist_dir):
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    return sorted(f for f in os.listdir(dist_dir) if f.lower().endswith(exts))


def compute_scores(ref_dir, dist_dir, gray=False):
    rows = []
    for name in list_distorted(dist_dir):
        ref_path = os.path.join(ref_dir, reference_name(name))
        if not os.path.isfile(ref_path):
            raise FileNotFoundError("找不到参考图像：%s" % ref_path)
        ref = load_image(ref_path)
        dist = load_image(os.path.join(dist_dir, name))
        if ref.shape != dist.shape:
            raise ValueError("%s 与参考图尺寸不一致：%s vs %s" % (name, dist.shape, ref.shape))

        ref_s, dist_s = (to_gray(ref), to_gray(dist)) if gray else (ref, dist)
        rows.append((
            name,
            psnr(ref, dist),
            ssim(ref_s, dist_s),
            global_ssim(ref_s, dist_s),
        ))
    return rows


def write_csv(rows, out_path):
    with open(out_path, "w", newline="\n", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        for name, p, s, _ in rows:
            writer.writerow([name, "%.8f" % p, "%.8f" % s])


def check_with_skimage(rows, ref_dir, dist_dir):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    max_dp = max_ds = 0.0
    for name, p, s, _ in rows:
        ref = load_image(os.path.join(ref_dir, reference_name(name)))
        dist = load_image(os.path.join(dist_dir, name))
        p_ref = peak_signal_noise_ratio(ref, dist, data_range=DATA_RANGE)
        s_ref = structural_similarity(ref, dist, win_size=WIN_SIZE,
                                      data_range=DATA_RANGE, channel_axis=-1)
        max_dp = max(max_dp, abs(p - p_ref))
        max_ds = max(max_ds, abs(s - s_ref))
        print("  %-28s PSNR 偏差 %.2e   SSIM 偏差 %.2e" % (name, abs(p - p_ref), abs(s - s_ref)))
    print("与 skimage 的最大偏差：PSNR %.2e，SSIM %.2e" % (max_dp, max_ds))


def default_image_dirs():
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (here, os.path.dirname(here)):
        ref = os.path.join(root, "images", "ref_img")
        dist = os.path.join(root, "images", "dist_img")
        if os.path.isdir(ref) and os.path.isdir(dist):
            return ref, dist
    return os.path.join("images", "ref_img"), os.path.join("images", "dist_img")


def main():
    ref_default, dist_default = default_image_dirs()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-dir", default=ref_default)
    parser.add_argument("--dist-dir", default=dist_default)
    parser.add_argument("--out", default="score_test.csv")
    parser.add_argument("--gray", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    rows = compute_scores(args.ref_dir, args.dist_dir, gray=args.gray)
    if not rows:
        sys.exit("在 %s 中没有找到失真图像" % args.dist_dir)

    print("%-28s %10s %14s %12s" % ("图片名称", "PSNR", "SSIM(局部9x9)", "SSIM(全局)"))
    for name, p, s, g in rows:
        print("%-28s %10.4f %14.6f %12.6f" % (name, p, s, g))

    write_csv(rows, args.out)
    print("已写出 %s（共 %d 行）" % (args.out, len(rows)))

    if args.check:
        check_with_skimage(rows, args.ref_dir, args.dist_dir)


if __name__ == "__main__":
    main()
