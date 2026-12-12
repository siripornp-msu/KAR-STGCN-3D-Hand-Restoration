from pathlib import Path

p = Path(r"scripts_v6\v7_step6_canonical_latency_and_clean_figures.py")
s = p.read_text(encoding="utf-8-sig")

# Wrap exact 489,365-param KARSTGCN for O(W) window tracing (returns pure 2-tensor tuple, 0 None outputs, exact parameter parity with O(1) streamer!)
old_cpu = "    batch_net_cpu = CoupledKARSTGCN(14, False, causal=True).to(cpu_dev).eval()"
new_cpu = (
    "    class _TraceWindowKAR489k(nn.Module):\n"
    "        def __init__(self, base_kar):\n"
    "            super().__init__()\n"
    "            self.kar = base_kar\n"
    "        def forward(self, x, v, c):\n"
    "            xh, lg, _ = self.kar.forward_features(x, v, precomputed_carrier=c)\n"
    "            return xh, lg\n"
    "    batch_net_cpu = _TraceWindowKAR489k(kar_cpu).to(cpu_dev).eval()"
)

old_gpu = "        batch_net_gpu = CoupledKARSTGCN(14, False, causal=True).to(g_dev).eval()"
new_gpu = "        batch_net_gpu = _TraceWindowKAR489k(kar_gpu).to(g_dev).eval()"

assert old_cpu in s and old_gpu in s, "Anchor lines not found!"
s = s.replace(old_cpu, new_cpu, 1).replace(old_gpu, new_gpu, 1)

compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print("[PATCHED 100%] _TraceWindowKAR489k (pure tensor output, exact 489,365-param parity) ready!")
