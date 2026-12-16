import sys; sys.stdout.reconfigure(encoding="utf-8")
"""Stage E 动作平滑度补充（protocol-v2 §4.8 列的换块/段内指标；只读已有结果，不占 GPU；仅描述，不做假设检验）。
用法：python eval/supp_E.py [目录，默认 results/E] > results/E/supp_E.txt   需要 <run>/actions/*.npz（只在 2cpu）。
定义沿用 eval/supp_stats.py：d2=逐步二阶差分范数；换块处(edge)=从 10+Δ 起每 10 步、跨换块的相邻两个 d2；
段内(inner)=其余 d2；jump=换块处一阶差分；逐局取均值。Ours(L2a)−Skip，原指令，初态 0-29×训练种子 1000-5000。
“双成功”=同一(种子,任务,初态)两臂都成功；该子集按结果筛选，差值不能作因果解释。
区间：与 agg_E 同一分层自助（训练种子有放回 → (任务,初态)簇有放回，簇在抽中的种子间共享；两套件分别算后等权；
10000 次，rng 0），子集均值按掩码加权。单位 ×1000。"""
import csv, glob, os, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/E'
SU, SEEDS, K, B = ['libero_spatial', 'libero_10'], [1000, 2000, 3000, 4000, 5000], 10, 10000
MET = ['d2a', 'edge', 'inner', 'jump']

def run(arm, d, su, s):
    p = f'{D}/main_{arm}_d{d}_{su}_s{s}'
    ep = {(int(r['task_id']), int(r['init_state'])): r for r in csv.DictReader(open(f'{p}/episodes.csv'))}
    out = {}
    for f in glob.glob(f'{p}/actions/*.npz'):
        t = int(os.path.basename(f).split('_')[0][1:]); z = np.load(f)
        for i, init in enumerate(z['init']):
            k = (t, int(init)); r = ep[k]; n = int(z['steps'][i]); assert n == int(r['steps']), (p, k)
            a = z['action'][i, :n].astype(float)
            d1 = np.linalg.norm(np.diff(a, axis=0), axis=1); d2 = np.linalg.norm(np.diff(a, n=2, axis=0), axis=1)
            assert abs(d2.mean() - float(r['d2a'])) < 1e-4, (p, k)
            sw = np.arange(K + d, n - 1, K); e = np.zeros(len(d2), bool); e[sw - 2] = e[sw - 1] = True
            out[k] = (int(r['success']), n, d2.mean(), d2[e].mean(), d2[~e].mean(), d1[sw - 1].mean())
    assert len(out) == 300, (p, len(out))
    return out

def arrays(d, su):
    o = [run('Ours', d, su, s) for s in SEEDS]; k = [run('Skip', d, su, s) for s in SEEDS]
    X = np.array([[[[o[i][(t, j)][2 + m] - k[i][(t, j)][2 + m] for j in range(30)] for t in range(10)] for i in range(5)] for m in range(4)])
    both = np.array([[[o[i][(t, j)][0] * k[i][(t, j)][0] for j in range(30)] for t in range(10)] for i in range(5)], float)
    dstep = np.array([[[o[i][(t, j)][1] - k[i][(t, j)][1] for j in range(30)] for t in range(10)] for i in range(5)], float)
    return X, both, dstep

def boot(X, W, rng):
    """X: {su:[M,seed,task,init]}, W: {su:[seed,task,init]} 权重；返回 [B,M] 等权套件加权均值"""
    out = np.zeros((B, X[SU[0]].shape[0]))
    for it in range(B):
        v = []
        for su in SU:
            x, w = X[su], W[su]; ns, nt, ni = w.shape
            si = rng.integers(0, ns, ns); ii = rng.integers(0, ni, (nt, ni)); ta = np.arange(nt)[:, None]
            ws = w[si][:, ta, ii]; v.append((x[:, si][:, :, ta, ii] * ws).sum((1, 2, 3)) / ws.sum())
        out[it] = np.mean(v, 0)
    return out

rng = np.random.default_rng(0)
print('# Ours(L2a)−Skip 动作指标差 ×1000（负=更平滑）；95% 区间为分层自助，仅描述')
for d in (4, 8):
    X, W1, W2, DS, N = {}, {}, {}, {}, {}
    for su in SU:
        X[su], b, DS[su] = arrays(d, su); W1[su] = np.ones_like(b); W2[su] = b; N[su] = int(b.sum())
    for lab, W in (('全部局', W1), ('双成功局', W2)):
        pt = np.mean([(X[su] * W[su]).sum((1, 2, 3)) / W[su].sum() for su in SU], 0)
        bs = boot(X, W, rng); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        extra = f"（对数 Spatial/Long {N['libero_spatial']}/{N['libero_10']}；均步数差 " \
                f"{np.mean([(DS[su] * W[su]).sum() / W[su].sum() for su in SU]):+.2f}）" if W is W2 else ''
        print(f'## Δ{d} {lab}{extra}')
        for m, name in enumerate(MET):
            print(f'  {name}: {1000 * pt[m]:+.2f} [{1000 * lo[m]:+.2f}, {1000 * hi[m]:+.2f}]')
