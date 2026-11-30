# utf-8
"""从不完整的 ZIP 中按 local file header 逐个抢救文件（central directory 缺失时可用）。

用法: python3 scripts/recover_broken_zip.py <zip> <out_dir>
"""
import os, sys, struct, zlib


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    data = open(src, 'rb').read()
    sig = b'PK\x03\x04'
    pos, saved, failed = 0, 0, 0
    while True:
        i = data.find(sig, pos)
        if i < 0:
            break
        try:
            (_, ver, flag, method, _, _, _, csize, usize, nlen, elen) = struct.unpack(
                '<IHHHHHIIIHH', data[i:i + 30])
        except struct.error:
            break
        name = data[i + 30:i + 30 + nlen].decode('utf-8', 'ignore')
        start = i + 30 + nlen + elen
        pos = i + 4
        if not name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        try:
            if flag & 0x08:                          # 数据描述符，长度未知，跳过
                failed += 1
                continue
            blob = data[start:start + csize]
            if len(blob) < csize:
                failed += 1
                break
            if method == 0:
                content = blob
            elif method == 8:
                content = zlib.decompressobj(-15).decompress(blob)
            else:
                failed += 1
                continue
            if len(content) < 100 or not content[:8] == b'\x89PNG\r\n\x1a\n':
                failed += 1
                continue
            p = os.path.join(out, os.path.basename(name))
            with open(p, 'wb') as f:
                f.write(content)
            saved += 1
            pos = start + csize
        except Exception:
            failed += 1
    print(f'抢救成功 {saved} 个，失败 {failed} 个 -> {out}')


if __name__ == '__main__':
    main()
