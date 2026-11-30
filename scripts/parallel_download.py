# utf-8
"""分段并行下载（服务器需支持 Range）。用法: python3 parallel_download.py URL OUT [连接数]"""
import sys, os, subprocess, concurrent.futures as cf

def head_size(url):
    out = subprocess.run(['curl', '-sI', '--max-time', '30', url], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.lower().startswith('content-length'):
            return int(line.split(':')[1].strip())
    raise RuntimeError('无法获取文件大小')

def fetch(url, start, end, part):
    subprocess.run(['curl', '-sL', '--retry', '5', '--retry-delay', '3',
                    '--max-time', '7200', '-r', f'{start}-{end}', '-o', part, url], check=True)
    return os.path.getsize(part)

def main():
    url, out = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    total = head_size(url)
    print(f'总大小 {total/1e9:.2f} GB，{n} 段并行', flush=True)
    chunk = total // n
    parts = []
    jobs = []
    for i in range(n):
        s = i * chunk
        e = total - 1 if i == n - 1 else (i + 1) * chunk - 1
        p = f'{out}.part{i:02d}'
        parts.append(p); jobs.append((s, e, p))
    with cf.ThreadPoolExecutor(n) as ex:
        futs = [ex.submit(fetch, url, s, e, p) for s, e, p in jobs]
        for k, f in enumerate(cf.as_completed(futs), 1):
            print(f'  完成 {k}/{n}: {f.result()/1e6:.0f} MB', flush=True)
    with open(out, 'wb') as w:
        for p in parts:
            with open(p, 'rb') as r:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    w.write(b)
            os.remove(p)
    got = os.path.getsize(out)
    print(f'合并完成 {got/1e9:.2f} GB', '大小一致 ✅' if got == total else '大小不一致 ❌', flush=True)

if __name__ == '__main__':
    main()
