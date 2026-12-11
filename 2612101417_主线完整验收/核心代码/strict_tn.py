"""严格因果评测轨道（Step 16）：TimesNet 的逐窗口独立推理，供所有方法共用；不改任何参数，也不改原文件。

CANDI 实现的 TimesNet（models/timesnet/modeling_timesnet.py）在 FFT_for_Period 中用 abs(xf).mean(0) 按整批平均幅度谱选 top-k
周期，使窗口 i 的输出依赖同批其他窗口（包括时间上在它之后的窗口）。这里把 TimesBlock.forward 换成逐样本选周期：
每个样本用自己的幅度谱选 top-k，再按周期分组做同样的 2D 卷积。数学上等于把每个窗口单独送入（批大小 1）。

用法（包装任意脚本）：
  python strict_tn.py <模型包所在目录> <脚本.py> [脚本参数 ...]
  模型包所在目录：基线用 benchmark/code/CANDI，A1 系列用 baselines/_shared/third_party/CANDI_backbone（两份 TimesNet 源码 md5 相同）。
"""
import os, runpy, sys

import torch
import torch.nn.functional as F


def strict_forward(self, x):
    B, T, N = x.size()
    L = self.seq_len + self.pred_len
    xf = torch.fft.rfft(x, dim=1)
    amp = abs(xf).mean(-1)                                            # (B, F)：逐样本幅度谱（原实现在此对批平均）
    fl = amp.detach().clone(); fl[:, 0] = 0
    top = torch.topk(fl, self.k, dim=1).indices                      # (B, k)
    period_weight = amp.gather(1, top)                               # 与原实现 abs(xf).mean(-1)[:, top_list] 相同，只是 top 逐样本
    periods = (T // top).cpu()
    res = []
    for i in range(self.k):
        out_i = x.new_zeros(B, L, N)
        for p in torch.unique(periods[:, i]).tolist():
            idx = torch.nonzero(periods[:, i] == p, as_tuple=True)[0].to(x.device)
            xs = x.index_select(0, idx); b = xs.shape[0]
            if L % p != 0:
                length = (L // p + 1) * p
                out = torch.cat([xs, torch.zeros([b, length - L, N], device=x.device, dtype=x.dtype)], dim=1)
            else:
                length = L; out = xs
            out = out.reshape(b, length // p, p, N).permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(b, -1, N)[:, :L, :]
            out_i = out_i.index_copy(0, idx, out)
        res.append(out_i)
    res = torch.stack(res, dim=-1)
    period_weight = F.softmax(period_weight, dim=1).unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
    return torch.sum(res * period_weight, -1) + x


def apply(model_root):
    if model_root not in sys.path:
        sys.path.insert(0, model_root)
    import models.timesnet.modeling_timesnet as MT
    assert MT.__file__.startswith(model_root), (MT.__file__, model_root)
    MT.TimesBlock.forward = strict_forward
    MT.STRICT_PER_SAMPLE = True
    return MT


if __name__ == '__main__':
    root, script = sys.argv[1], sys.argv[2]
    apply(root)
    sys.argv = [script] + sys.argv[3:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name='__main__')
