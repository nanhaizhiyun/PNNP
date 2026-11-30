# utf-8
"""合并 GT 索引：SID + ELD + LSRW + DIV2K + Flickr2K + MOT17 -> infos/SID_train.info

各来源约定：
  SID/ELD      原生 raw（传感器约定）
  LSRW_raw     已反处理成 14bit RGGB mosaic 的 npy
  DIV2K/Flickr2K/MOT17  由 scripts/build_srgb_gt.py 转成同约定的 npy
"""
import os, pickle, glob
import numpy as np

REPO = '/filesdir/chenbf/PNNP'
os.chdir(REPO)

CCM = np.array([[1.9712269, -0.6789218, -0.29230508],
                [-0.29104823, 1.748401, -0.45735288],
                [0.02051281, -0.5380369, 1.5175241]], dtype=np.float32)
WB = np.array([2.38, 1.0, 1.71, 1.0], dtype=np.float32)


def entry(name, path, wb=WB, ccm=CCM, iso=100, exp=1.0):
    return {'name': name, 'long': path, 'short': [path], 'ratio': np.array([1]),
            'wb': np.array(wb, dtype=np.float32), 'ccm': ccm,
            'ISO': iso, 'ExposureTime': exp}


def main():
    comb = pickle.load(open('infos/SID_train_comb1231.info', 'rb'))
    sid = [e for e in comb if not str(e.get('name', '')).startswith(('LSRW', 'ELD'))]
    eld = [e for e in comb if str(e.get('name', '')).startswith('ELD')]
    lsrw = [e for e in comb if str(e.get('name', '')).startswith('LSRW')]
    print(f'SID {len(sid)} + ELD {len(eld)} + LSRW {len(lsrw)}')

    new = []
    for tag in ['DIV2K', 'Flickr2K', 'MOT17']:
        files = sorted(glob.glob(f'/root/chenbf/sRGB_raw/{tag}/*.npy'))
        for f in files:
            base = os.path.splitext(os.path.basename(f))[0]
            new.append(entry(f'{tag}_{base}', f))
        print(f'{tag}: {len(files)}')

    merged = sid + eld + lsrw + new
    pickle.dump(merged, open('infos/SID_train.info', 'wb'))
    print(f'合并后 {len(merged)} 条 -> infos/SID_train.info')
    # 备份
    pickle.dump(merged, open('infos/SID_train_allgt2180.info', 'wb'))


if __name__ == '__main__':
    main()
