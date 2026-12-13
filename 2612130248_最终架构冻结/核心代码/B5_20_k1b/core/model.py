"""B5_20_k1b：最终架构 = B5_14_arch（B5_8_leanfix + G2 的等价重构）把评分授权 G2 换成 K1b（Step 19，12-13 用户正式采纳）。
只改评分授权 ã 的振幅统计量与区间；observe / authorise / update 与 B5_14 逐行相同，所以适应轨迹（跟随器、振幅区间、offset、保序流）不变。

五个组成部分：SourceAnchor（anchor.py）、OnlineState（state.py）、MultiViewWitness（witness.py）、
CoordinateAdapter（adapter.py）、AnomalyScorer（scorer.py）。

每批（B 个步长 1 的窗口）：
  observe    振幅见证读原始数据（历史缓冲 + 本批末点），得到逐窗口对数振幅、整批均值与整批判决 a       只读
  score      R（适配坐标下的骨干残差）+ (1 − ã)·dl²，ã = K1b 逐窗口局部振幅授权                      只读
  authorise  a → 跟随器；水平见证（批水平在正常带内）→ 振幅区间扩展；相依见证（原始空间）→ 保序流学习  只读
  update     ① 振幅区间扩展 ② 跟随器 ③ offset 同步、历史缓冲、计数 ④ 保序流 Adam 一步（用更新后的 offset）
             ⑤ prev_auth ← a
这与 B5_8 adapt() 的执行顺序一一对应（_admit → F.update → _set_offset/_push → 相依见证授权 → 流学习），
三种授权在 B5_8 中也都只依赖更新前的状态与本批原始数据，所以提前到 authorise 一次算完不改变任何数值。
"""
import numpy as np
import torch

from .config import B, SEG, FLOW_K, FLOW_LR, Z_Q, Z_DEFAULT
from .ops import quantile_rows, batch_level, window_level
from .anchor import fit_static
from .state import Follower, OnlineState
from .witness import MultiViewWitness, dependence_residual
from .adapter import OrderPreservingFlow, CoordinateAdapter
from .scorer import AnomalyScorer


class ArchTTA:
    def __init__(self, backbone, n_var, device, test_contiguous=False):
        """test_contiguous：测试段是否紧接训练 / 验证段（data.test_continues_train），只决定测试流的历史能否接上验证段尾部"""
        self.f, self.n_var, self.device, self.test_contiguous = backbone, n_var, device, test_contiguous
        self.tail = int(getattr(backbone, 'tail', 0) or 0)
        self.record, self.val_rec = False, []           # record=True 时保存验证流逐批评分分量（只供实现验收，不影响计算）

    # ---------------- 标定（只用训练段与验证段，一次）----------------
    @torch.no_grad()
    def calibrate(self, val, train):
        """→ 验证窗口分数（阈值来源）"""
        dev = self.device
        A = self.anchor = fit_static(train, val, dev, dependence_residual)
        self.W = MultiViewWitness(A, self.tail)
        self.adapter = CoordinateAdapter(self.f, A)
        self.scorer = AnomalyScorer(self.adapter, self.W.level)
        flow = OrderPreservingFlow(A.flow_lo, A.flow_hi, FLOW_K).to(dev)
        st = self.state = OnlineState(follower=Follower(A.m0, A.sd0), flow=flow, opt=torch.optim.Adam(flow.parameters(), lr=FLOW_LR),
                                      offset=torch.zeros(self.n_var, device=dev), hist=None)
        # 验证段按测试流的方式取振幅观测（验证段是训练段最后 20%，历史接训练段尾部）
        st.begin_stream(A.tr_tail, self.n_var, dev)
        vb = [val[i:i + B].to(dev) for i in range(0, len(val), B)]
        Ov = []
        for x in vb:
            o = self.W.observe(x, st); Ov.append(o)
            self._push(x, o)
        hist_after_val = st.hist
        # 正常带系数 z：验证段后半 |窗口水平 − m| / sd 的分位（临时跟随器在前半段预热）
        F = Follower(A.m0, A.sd0); h = max(1, len(vb) // 2); R = []
        for i, x in enumerate(vb):
            if i >= h:
                R.append((window_level(x, self.tail) - F.m).abs() / F.sd)
            F.update(batch_level(x), Ov[i].a)
        A.z = quantile_rows(torch.cat(R), Z_Q) if R else torch.full((self.n_var,), Z_DEFAULT, device=dev)
        # 验证分数：在线跟随器从 m0 重新开始，随验证段前进后接着进入测试流；不学习保序流、不扩展区间
        st.follower = Follower(A.m0, A.sd0); self.adapter.sync_offset(st)
        st.prev_auth = A.auth_train_tail
        vs = []
        for i, x in enumerate(vb):
            a_s = self.W.scoring_authorisation(Ov[i], st, x.shape[0])
            p = self.scorer.score(x, st, a_s); vs.append(p.S)
            if self.record:
                self.val_rec.append(dict(R=p.R.cpu(), dl2=p.dl2.cpu(), a=p.a_s.cpu(), vlo=Ov[i].vlo.cpu(), vhi=Ov[i].vhi.cpu()))
            st.prev_auth = Ov[i].a
            st.follower.update(batch_level(x), Ov[i].a); self.adapter.sync_offset(st)
        # 测试流：只有测试段紧接验证段时，历史才接验证段尾部；否则从空开始
        st.begin_stream(hist_after_val if self.test_contiguous else None, self.n_var, dev)
        vs = torch.cat(vs); self.val_ch = vs.cpu().numpy()
        return vs.mean(1).cpu().numpy()

    def _push(self, x, obs):
        st = self.state
        st.hist = torch.cat([obs.hist, x[:, -1]])[-(SEG - 1):]
        st.lead = False

    # ---------------- 在线：observe → score → authorise → update ----------------
    @torch.no_grad()
    def observe(self, x):
        return self.W.observe(x, self.state)

    @torch.no_grad()
    def score(self, x, obs):
        a_s = self.W.scoring_authorisation(obs, self.state, x.shape[0])
        return self.scorer.score(x, self.state, a_s)

    @torch.no_grad()
    def authorise(self, x, obs):
        return self.W.authorise(x, obs, self.state)

    @torch.no_grad()
    def update(self, x, obs, auth):
        st = self.state
        self.W.amplitude.expand(st, obs.vm, auth.admit)              # 水平见证 → 振幅区间
        st.follower.update(batch_level(x), auth.follow)              # 振幅见证 → 跟随器
        self.adapter.sync_offset(st); self._push(x, obs); st.t += 1
        st.log['learn_frac'].append(float(auth.learn.mean()))
        self.adapter.learn(x, auth.learn, st)                        # 相依见证 → 保序流
        st.prev_auth = obs.a
        st.log['a_mean'].append(float(obs.a.mean())); st.log['offset_ch'].append(int((st.offset != 0).sum()))

    def step(self, x):
        """协议：先打分、再适应。→ (B,) 窗口分数与本批的观测 / 评分分量 / 授权"""
        obs = self.observe(x)
        parts = self.score(x, obs)
        auth = self.authorise(x, obs)
        self.update(x, obs, auth)
        return parts.S.mean(1), obs, parts, auth

    def summary(self):
        lg = self.state.log
        return dict(learn_frac=float(np.mean(lg['learn_frac'])), calib=dict(z_median=float(self.anchor.z.median())),
                    a_mean=float(np.mean(lg['a_mean'])), offset_channels_mean=float(np.mean(lg['offset_ch'])))
