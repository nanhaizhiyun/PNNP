# utf-8
"""把 sRGB 图片转成与 LSRW_raw 同约定（2848x4256, 14bit, RGGB mosaic）的 npy，
以便接入 Proxy_Dataset（数据集要求所有 GT 与 runfile 的 H/W 一致）。

用法: python3 scripts/build_srgb_gt.py <src_dir> <out_dir> [--max N] [--stride S]
"""
import os, sys, glob, argparse
import numpy as np
import cv2
from multiprocessing import Pool

H, W = 2848, 4256          # 与 runfile 一致（raw 全景尺寸）
SCALE = 64                 # sRGB 0-255 -> 0-16320，与 LSRW_raw 的 14bit 约定一致


def convert_one(args):
    src, out_dir = args
    try:
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)   # BGR
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        m = np.empty((H, W), np.uint16)
        m[0::2, 0::2] = r[0::2, 0::2]                                 # R
        m[0::2, 1::2] = g[0::2, 1::2]                                 # Gr
        m[1::2, 1::2] = b[1::2, 1::2]                                 # B
        m[1::2, 0::2] = g[1::2, 0::2]                                 # Gb
        m = (m.astype(np.uint16) * SCALE)
        name = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(out_dir, name + '.npy')
        np.save(dst, m)
        return dst
    except Exception as e:
        return f'ERR {src}: {e}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--max', type=int, default=0, help='最多转换多少张（0=全部）')
    ap.add_argument('--stride', type=int, default=1, help='按间隔抽样（视频帧去冗余）')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = []
    for ext in ('*.png', '*.jpg', '*.jpeg', '*.bmp'):
        files += glob.glob(os.path.join(args.src, '**', ext), recursive=True)
    files = sorted(files)[::args.stride]
    if args.max:
        files = files[:args.max]
    print(f'待转换 {len(files)} 张 -> {args.out}', flush=True)

    with Pool(args.workers) as p:
        done = 0
        for r in p.imap_unordered(convert_one, [(f, args.out) for f in files], chunksize=2):
            done += 1
            if r and str(r).startswith('ERR'):
                print(r, flush=True)
            if done % 50 == 0:
                print(f'  {done}/{len(files)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
