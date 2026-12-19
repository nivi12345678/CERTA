"""
softmax_hw.py -- bit-exact Q8.8 hardware softmax as a drop-in torch op.

Vectorised over (..., L) so it can replace nn.functional.softmax inside
attention without a Python loop. The integer semantics are identical to
accuracy_compile.unit(); run selftest() to prove it on your machine.

MODULES: 'mul255' (reg), 'shift3' (opt), 'soft'
MODES:    0 SWAT | 1 Stable | 2 DDF | 3 SG-DDF
"""
import torch

GATE_Q, RECIP_NUM, NEG_SCORE = 3072, 65536, -1e4
_FRAC32 = [round(2 ** ((i * 8 + 4) / 256.0) * 256) for i in range(32)]


def _fd(x, k):
    """Arithmetic right shift by k, i.e. floor division. Matches Verilog >>>."""
    return torch.div(x, 1 << k, rounding_mode='floor')


class HWSoftmax:
    def __init__(self, module='soft', mode=3, renorm=False, device='cpu'):
        assert module in ('mul255', 'shift3', 'soft')
        assert mode in (0, 1, 2, 3)
        self.module, self.mode, self.renorm = module, mode, renorm
        i = torch.arange(256, dtype=torch.float64)
        lut_swat = torch.exp(-4 + 8 * i / 255).mul(256).round().clamp(0, 32767)
        lut_stab = torch.exp(-8 + 8 * i / 255).mul(256).round().clamp(0, 32767)
        self.lut = (lut_swat if mode == 0 else lut_stab).to(torch.int64).to(device)
        self.frac = torch.tensor(_FRAC32, dtype=torch.int64, device=device)
        # running instrumentation, mirrors the paper's Dead / Cut-n columns
        self.reset_stats()

    def reset_stats(self):
        self.n_rows = self.n_dead = 0
        self.n_elem = self.n_cut = 0
        self.sum_dev = 0.0

    def stats(self):
        r, e = max(self.n_rows, 1), max(self.n_elem, 1)
        return dict(rows=self.n_rows,
                    dead_pct=100.0 * self.n_dead / r,
                    cut_n_pct=100.0 * self.n_cut / e,
                    sum_dev_pct=100.0 * self.sum_dev / r)

    def _exp(self, sh):
        if self.module == 'soft':
            y = _fd(sh * 369, 8)
            I = _fd(y, 8)
            f = y - (I << 8)
            t = self.frac[_fd(f, 3)]
            up = torch.where(I > 7, torch.full_like(I, 65535),
                             torch.minimum(t << I.clamp(0, 7),
                                           torch.full_like(I, 65535)))
            dn = torch.where(-I < 16, _fd(t, 0) >> (-I).clamp(0, 62),
                             torch.zeros_like(I))
            return torch.where(I >= 0, up, dn)
        lo = -1024 if self.mode == 0 else -2048
        d = sh - lo
        idx = _fd(d, 3) if self.module == 'shift3' else _fd(d * 255, 11)
        return self.lut[idx.clamp(0, 255)]

    def __call__(self, scores, dim=-1, dtype=None, **kw):
        """Drop-in for nn.functional.softmax. `dim` must be the last axis."""
        assert dim in (-1, scores.dim() - 1), "hardware unit normalises the last axis"
        out_dtype = dtype or scores.dtype
        s = scores.float()
        valid = s > NEG_SCORE                       # causal / padding mask
        q = torch.round(s * 256).to(torch.int64)

        big = torch.tensor(1 << 40, dtype=torch.int64, device=q.device)
        mx = torch.where(valid, q, -big).amax(-1, keepdim=True)
        mn = torch.where(valid, q, big).amin(-1, keepdim=True)
        thr = mx - _fd(mx - mn, 1)

        if self.mode == 2:
            keep = q >= thr
        elif self.mode == 3:
            keep = torch.where((mx - mn) < GATE_Q, torch.ones_like(q, dtype=torch.bool),
                               q >= thr)
        else:
            keep = torch.ones_like(q, dtype=torch.bool)
        keep = keep & valid

        sh = q if self.mode == 0 else q - mx
        ev = torch.where(keep, self._exp(sh), torch.zeros_like(q))

        S = ev.sum(-1, keepdim=True)
        dead = S > RECIP_NUM
        recip = torch.where(dead, torch.zeros_like(S),
                            torch.div(RECIP_NUM, S.clamp(min=1), rounding_mode='floor'))
        raw = _fd(ev * recip, 8) & 0xFFFF
        p = raw.to(torch.float32) / 256.0

        # instrumentation
        with torch.no_grad():
            nr = int(valid.any(-1).sum())
            self.n_rows += nr
            self.n_dead += int((dead[..., 0] & valid.any(-1)).sum())
            self.n_elem += int(valid.sum())
            self.n_cut += int((valid & ~keep).sum())
            self.sum_dev += float((1.0 - p.sum(-1))[valid.any(-1)].abs().sum())

        if self.renorm:                              # ablation: isolate gain droop
            p = p / p.sum(-1, keepdim=True).clamp(min=1e-9)
        return p.to(out_dtype)


def selftest(reference_unit, n=200, seed=7):
    """Prove bit-exactness against accuracy_compile.unit(). Run this first."""
    import numpy as np
    rng = np.random.default_rng(seed)
    bad = tot = 0
    for _ in range(n):
        L = int(rng.integers(8, 60)); nv = int(rng.integers(4, L + 1))
        s = rng.standard_normal(L) * rng.choice([0.5, 1, 2, 3, 6, 12])
        sm = s.copy(); sm[nv:] = -1e9
        for module in ('mul255', 'shift3', 'soft'):
            for mode in (0, 1, 2, 3):
                ref, _, _ = reference_unit(
                    np.round(s[:nv] * 256).astype(np.int64), mode, module)
                hw = HWSoftmax(module, mode)
                got = hw(torch.tensor(sm)[None].float())[0, :nv]
                tot += 1
                if not np.allclose(got.numpy(), ref / 256.0, atol=0, rtol=0):
                    bad += 1
    print(f"[softmax_hw] bit-exact on {tot-bad}/{tot} module/mode combinations")
    assert bad == 0, "vectorised unit DIVERGED from the scalar reference"


if __name__ == "__main__":
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("ac", "accuracy_compile.py")
    ac = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac)
    selftest(ac.unit)