import sys; sys.stdout.reconfigure(encoding="utf-8")
"""Stage E 聚合（protocol-v2 §4.8）。输入：同目录下 <run>/episodes.csv（由 pull_E.sh 从 2cpu results/E 拉回）。
用法：python agg_E.py [目录] [--alpha 0.025,0.05]   输出到 stdout（重定向到 agg_E.txt）。
  目录默认：存在 results/E 则用它（远端项目根运行），否则用脚本所在目录（本机镜像）。
  --alpha：Holm 的单侧族错误率，可给多个（逗号分隔），第一个为报告采用的主口径，其余只作披露。默认 0.025,0.05。
分层自助：训练种子有放回(配对 Skip 随之) → (任务,初态)簇有放回（簇在抽中的种子间共享）；两套件分别算后等权；10000 次，rng 0。
Holm（族内2项，单侧 FWER=α）：按非劣假设（H0: 差≤−3）的自助 p 值升序，首项取 100·α/2 分位、次项取 100·α 分位为下界
（α=0.025 即 1.25%/2.5%，与 v1 的双侧 95% 区间同级；α=0.05 即 2.5%/5%，为脚本初版口径）。同时给 95% 双侧区间。
修订记录：初版按“增益”p 排序且只算 α=0.05；本数据两种排序顺序相同（Δ4 先），下界数值不变。
敏感性（文末单列，不替换主口径）：主分析在两套件内各自重抽训练种子；敏感性分析每次只抽一组训练种子、两套件共用
（同一权重在两套件上的相关性被保留），初态仍按套件分别重抽；独立 rng 0、10000 次，Holm 口径同上。
判定：Holm 下界>0 有收益；>-3 非劣；否则未检出。ladder 探索性不校正，只给 95% 区间。"""
import csv, sys, os, argparse, numpy as np
from scipy import stats
_ap = argparse.ArgumentParser()
_ap.add_argument('dir', nargs='?', default=None)
_ap.add_argument('--alpha', default='0.025,0.05')
_args = _ap.parse_args()
D = _args.dir or ('results/E' if os.path.isdir('results/E') else os.path.dirname(os.path.abspath(__file__)))
ALPHAS = [float(a) for a in _args.alpha.split(',')]
NI = -3.0
SU = ['libero_spatial', 'libero_10']
B = 10000

def load(name):
    p = f'{D}/{name}/episodes.csv'
    if not os.path.exists(p): return None
    return {(int(r['task_id']), int(r['init_state'])): (int(r['success']), int(r['steps'])) for r in csv.DictReader(open(p))}

def arm_arrays(kind, arm, d, suite, seeds, inits):
    """返回 [seed,task,init] 成功矩阵与步数矩阵；缺失返回 None"""
    S = np.zeros((len(seeds), 10, len(inits))); T = np.zeros_like(S)
    for i, s in enumerate(seeds):
        r = load(f'{kind}_{arm}_d{d}_{suite}_s{s}')
        if r is None: return None
        for t in range(10):
            for j, k in enumerate(inits):
                if (t, k) not in r: return None
                S[i, t, j], T[i, t, j] = r[(t, k)]
    return S, T

def boot(diffs, rng):
    """diffs: {suite: [seed,task,init]}; 返回 B 个等权套件均值差(百分点)"""
    out = np.zeros(B)
    for it in range(B):
        vals = []
        for su in SU:
            x = diffs[su]; ns, nt, ni = x.shape
            si = rng.integers(0, ns, ns); ii = rng.integers(0, ni, (nt, ni))
            vals.append(x[si][:, np.arange(nt)[:, None], ii].mean())
        out[it] = 100 * np.mean(vals)
    return out

def boot_shared(diffs, rng):
    """敏感性：两套件共用同一组重抽的训练种子"""
    out = np.zeros(B); ns = diffs[SU[0]].shape[0]
    for it in range(B):
        si = rng.integers(0, ns, ns); vals = []
        for su in SU:
            x = diffs[su][si]; _, nt, ni = x.shape
            ii = rng.integers(0, ni, (nt, ni))
            vals.append(x[:, np.arange(nt)[:, None], ii].mean())
        out[it] = 100 * np.mean(vals)
    return out


def point(diffs): return 100 * np.mean([diffs[su].mean() for su in SU])

def report(label, diffs, arms_ab, rng, extra=True):
    bs = boot(diffs, rng); pt = point(diffs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_gain = (np.sum(bs <= 0) + 1) / (B + 1)
    print(f'## {label}\n  等权点估计 {pt:+.2f} pt；95%区间 [{lo:+.2f}, {hi:+.2f}]；单侧 p(gain)≈{p_gain:.4f}')
    for su in SU:
        x = diffs[su]; a, b = arms_ab[su]
        print(f'  {su}: 臂 {100*a[0].mean():.1f}% vs Skip {100*b[0].mean():.1f}%，差 {100*x.mean():+.2f}；n={x.size}；'
              f'Ours胜/Skip胜（成败互换）{int((x>0).sum())}/{int((x<0).sum())}；'
              f'成功局均步数 {a[1][a[0]==1].mean():.1f} vs {b[1][b[0]==1].mean():.1f}')
    if extra:
        sd = np.array([100 * np.mean([diffs[su][i].mean() for su in SU]) for i in range(diffs[SU[0]].shape[0])])
        n = len(sd); m, se = sd.mean(), sd.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        print(f'  种子层面差值 {np.round(sd,2).tolist()}；均值 {m:+.2f}，t 区间 [{m-tc*se:+.2f}, {m+tc*se:+.2f}]（n={n}）')
    return bs, pt, lo, hi, p_gain

def main():
    rng = np.random.default_rng(0)
    seeds5, inits30 = [1000, 2000, 3000, 4000, 5000], list(range(30))
    print('# 主比较（Ours=L2a − Skip，原指令，初态0-29×种子1000-5000，两套件等权）')
    res = {}; main_diffs = {}
    for d in (4, 8):
        diffs, ab = {}, {}
        for su in SU:
            o = arm_arrays('main', 'Ours', d, su, seeds5, inits30); s = arm_arrays('main', 'Skip', d, su, seeds5, inits30)
            if o is None or s is None: print(f'Δ{d} {su} 数据不全，跳过'); break
            diffs[su] = o[0] - s[0]; ab[su] = (o, s)
        else:
            res[d] = report(f'Ours−Skip @Δ{d}', diffs, ab, rng); main_diffs[d] = diffs
    if len(res) == 2:
        p_ni = {d: (np.sum(res[d][0] <= NI) + 1) / (B + 1) for d in res}
        order = sorted(res, key=lambda d: p_ni[d])
        for k, a in enumerate(ALPHAS):
            tag = '主口径' if k == 0 else '披露口径'
            q = [100 * a / 2, 100 * a]
            print(f'## Holm 判定（{tag}：单侧 FWER α={a}；族内2项按非劣 p 值升序，首项取 {q[0]:g}% 分位、次项取 {q[1]:g}% 分位为下界；非劣界 {NI:g}）')
            for rank, d in enumerate(order):
                bs = res[d][0]; lb = np.percentile(bs, q[rank])
                v = '有增益(下界>0)' if lb > 0 else ('非劣(下界>-3)' if lb > NI else '非劣未确立(下界≤-3)')
                print(f'  Δ{d}: 点估计 {res[d][1]:+.2f}，非劣 p≈{p_ni[d]:.4f}，Holm下界 {lb:+.2f} → {v}')
    print('\n# 阶梯（探索性，不校正；初态0-9×种子1000-3000，Δ4，对 Skip；Skip/Ours 取主比较子集）')
    seeds3, inits10 = seeds5[:3], list(range(10))
    for arm in ('L0', 'L1', 'Ours'):
        diffs, ab = {}, {}
        for su in SU:
            if arm == 'Ours':
                o = arm_arrays('main', 'Ours', 4, su, seeds3, inits10)
            else:
                o = arm_arrays('ladder', arm, 4, su, seeds3, inits10)
            s = arm_arrays('main', 'Skip', 4, su, seeds3, inits10)
            if o is None or s is None: print(f'{arm} {su} 数据不全，跳过'); break
            diffs[su] = o[0] - s[0]; ab[su] = (o, s)
        else:
            report(f'{arm}−Skip @Δ4（子集）', diffs, ab, rng)

    if len(main_diffs) == 2:
        print('\n# 敏感性：两套件共用同一组重抽训练种子（独立 rng 0，10000 次；不替换主口径）')
        rs = np.random.default_rng(0)
        sb = {d: boot_shared(main_diffs[d], rs) for d in (4, 8)}
        for d in (4, 8):
            lo, hi = np.percentile(sb[d], [2.5, 97.5])
            print(f'  Δ{d}: 95%区间 [{lo:+.2f}, {hi:+.2f}]')
        p_ni = {d: (np.sum(sb[d] <= NI) + 1) / (B + 1) for d in sb}
        order = sorted(sb, key=lambda d: p_ni[d])
        for a in ALPHAS:
            q = [100 * a / 2, 100 * a]
            for rank, d in enumerate(order):
                lb = np.percentile(sb[d], q[rank])
                v = '有增益(下界>0)' if lb > 0 else ('非劣(下界>-3)' if lb > NI else '非劣未确立(下界≤-3)')
                print(f'  α={a}：Δ{d} 非劣 p≈{p_ni[d]:.4f}，Holm下界({q[rank]:g}%分位) {lb:+.2f} → {v}')


main()
