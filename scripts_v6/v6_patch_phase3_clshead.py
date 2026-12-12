# -*- coding: utf-8 -*-
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kar_stgcn_v4_refactored import CoupledKARSTGCN, CoupledKinematicClassifierHead

print("=== [INSPECTING EXACT CoupledKARSTGCN.forward & CoupledKinematicClassifierHead.__init__] ===")
print(inspect.getsource(CoupledKinematicClassifierHead.__init__))
print(inspect.getsource(CoupledKARSTGCN.forward))

# Determine exact expected input channels of CoupledKinematicClassifierHead.lat_proj
head_test = CoupledKinematicClassifierHead(latent_dim=88, num_classes_14=14, has_28=True, causal=True)
lat_in_c = head_test.lat_proj[0].in_channels if isinstance(head_test.lat_proj, (list, tuple)) or hasattr(head_test.lat_proj, "__getitem__") else head_test.lat_proj.in_channels
print(f"[DETECTED] CoupledKinematicClassifierHead.lat_proj expects 3D tensor (B, {lat_in_c}, T)")

p = ROOT / "scripts_v6" / "v6_phase3_internal_kar_ablations.py"
txt = p.read_text(encoding="utf-8")

old_block = """        if _CLS_FWD_NARGS == 2:
            lg14, lg28 = self.cls_head(x_hat, h)
        else:
            lg14, lg28 = self.cls_head(x_hat, h, v_mask)"""

new_block = """        # Pool spatial joint axis J -> 3D (B, C, T) matching CoupledKinematicClassifierHead.lat_proj Conv1d!
        h_3d = h.mean(dim=-1) if h.ndim == 4 else h
        if _CLS_FWD_NARGS == 2:
            lg14, lg28 = self.cls_head(x_hat, h_3d)
        else:
            lg14, lg28 = self.cls_head(x_hat, h_3d, v_mask)"""

if old_block in txt:
    txt = txt.replace(old_block, new_block, 1)
    p.write_text(txt, encoding="utf-8")
    print("[PATCHED OK] Updated ConfigurableAblationKAR.forward to pass 3D h.mean(dim=-1) -> (B, C, T)!")
elif "h_3d = h.mean(dim=-1)" in txt:
    print("[ALREADY PATCHED] ConfigurableAblationKAR.forward already uses h_3d!")
else:
    raise RuntimeError("Could not find target cls_head call block in v6_phase3_internal_kar_ablations.py")
