import json
from pathlib import Path

manifest = json.loads(Path("docs/evidence/plots_manifest.json").read_text())

local_tokens = manifest.get("shap_local_tokens", [])
local_scores = manifest.get("shap_local_importance", [])
global_tokens = manifest.get("shap_global_tokens", [])
global_scores = manifest.get("shap_global_importance", [])

global_map = dict(zip(global_tokens, global_scores))

for i, (tok, local) in enumerate(zip(local_tokens, local_scores), start=1):
    g = global_map.get(tok, None)
    g_str = f"{g:.4f}" if g is not None else "--"
    print(
        f"{i} & \\texttt{{{tok}}} & {local:.4f} & {g_str} \\\\ \\hline"
    )

