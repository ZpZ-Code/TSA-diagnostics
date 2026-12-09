"""适配异常信息衰减诊断（诊断/2612091505_适配异常信息衰减/）：在同一次 B5_8 在线运行中，用每批评分前的真实状态做只读的反事实前向。

  R0：原始输入 x 直接过冻结骨干：           e = (f(x) − x)²
  R1：只做跟随器坐标修正，保序流取恒等：     e = (f(x − o) − (x − o))²            o = 评分时的 offset
  R2：完整 B5_8 路径（跟随器 + 保序流 + 斜率误差校正）：e = ((f(y) − y) / M'(x − o))²，y = M(x − o)  —— 即 B5_8 的 r
三者都在原始单位、相同的时间范围（MLP/TimesNet 整窗 10 点；PatchTST/iTransformer 最后 10 点）上逐通道取平均。
R0、R1 只做无梯度前向，不改参数、优化器或任何在线状态。水平证据 E 取 G2（因果前缀评分授权）的 (1 − ã)·dl²，
在线轨迹沿用 B5_8 原样（G2 只改评分，见 诊断/2612091358_评分授权解耦/）。"""
import os, sys
import torch

sys.path.insert(0, '/data/datasets/zpz/warehouse/TSA/诊断/2612091358_评分授权解耦')
import decouple as DC   # noqa: E402

CHUNK = 256


class Atten(DC.Scored):
    def _plain_err(self, xin):
        out = []
        for i in range(0, xin.shape[0], CHUNK):
            y = xin[i:i + CHUNK]
            e = (self.f(y) - y) ** 2
            out.append(e.mean(1) if not self.tail else e[:, -self.tail:].mean(1))
        return torch.cat(out)

    @torch.no_grad()
    def _evidence(self, x, w):
        st = (self.offset.clone(), self.flow.theta.detach().clone(), self.flow.beta.detach().clone(), self.F.m.clone())
        r0 = self._plain_err(x)                                    # R0
        r1 = self._plain_err(x - self.offset)                      # R1
        assert torch.equal(st[0], self.offset) and torch.equal(st[1], self.flow.theta) and torch.equal(st[2], self.flow.beta) and torch.equal(st[3], self.F.m)
        out = super()._evidence(x, w)                              # R2 = 记录中的 r；评分授权按 self.mode
        self.rec[self.phase][-1].update(r0=r0.cpu(), r1=r1.cpu())
        return out


def run_task(ds, ent, bb, seed=0, mode=2):
    import numpy as np
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    R = DC.R
    D = R.PD.load_entity(ds, ent, R.INPUT_WIN[bb])
    f = R.build_backbone(bb, ds, ent, seed, R.PD.NVAR[ds], R.PD.WIN, dev)
    m = Atten(f, R.PD.NVAR[ds], dev, seed, key=f'{ds}_{ent}', test_contiguous=R.PD.test_continues_train(ds, ent), mode=mode)
    val = m.calibrate(D['val'], D['train'], log=lambda *_: None)
    s = []
    for i in range(0, len(D['test']), R.B):
        x = D['test'][i:i + R.B].to(dev)
        s.append(m.score(x).cpu()); m.adapt(x)
    return torch.cat(s).numpy(), val, D['test_labels'], m


if __name__ == '__main__':
    ds, ent, bb = sys.argv[1:4]
    OUT = '/data/datasets/zpz/warehouse/TSA/results/atten_2612091505/raw'
    s, val, labels, m = run_task(ds, ent, bb)
    os.makedirs(OUT, exist_ok=True)
    keep = ('r0', 'r1', 'r', 'dl2', 'a', 'amps', 'n_excl', 'vlo', 'vhi', 'prev')
    rec = {ph: [{k: b[k] for k in keep} for b in m.rec[ph]] for ph in ('val', 'test')}
    rec['traj'] = [dict(m=t['m'], offset=t['offset']) for t in m.rec['traj']]
    torch.save(dict(test=s, val=val, labels=labels, rec=rec), f'{OUT}/{ds}_{ent}_{bb}.pt.tmp')
    os.replace(f'{OUT}/{ds}_{ent}_{bb}.pt.tmp', f'{OUT}/{ds}_{ent}_{bb}.pt')
    print(ds, ent, bb, 'batches', m.t, flush=True)
