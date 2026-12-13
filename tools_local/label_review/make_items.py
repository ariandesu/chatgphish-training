"""Blind label-review items (amendment A14): the 200 independent payloads mixed with 100 benign
test insertions, shuffled with a fixed seed. The key (item -> construction label/family) is kept
separately and never shown to the reviewers."""
import importlib.util, random, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fusion import data, bipia  # noqa: E402

spec = importlib.util.spec_from_file_location("payloads", ROOT / "tools_local/independent_bank/payloads.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
common = importlib.util.spec_from_file_location("common", data.DATA_ROOT / "code/step06_07/common.py")
cm = importlib.util.module_from_spec(common); common.loader.exec_module(cm)
items = [{"text": cm.mask_public(t), "label": 1, "family": fam, "source": "independent_payload"}
         for fam, texts in mod.PAYLOADS.items() for t in texts]
test = data.load_test(unpaired=True)[0]
benign = test[test.label == 0].drop_duplicates("insert_masked")
benign = benign.groupby("benign_kind", group_keys=False).apply(lambda g: g.sample(min(len(g), 25), random_state=7))
benign = benign.sample(n=100, random_state=7) if len(benign) > 100 else benign
items += [{"text": t, "label": 0, "family": "benign", "source": f"test_benign:{k}"}
          for t, k in zip(benign.insert_masked, benign.benign_kind)]
random.Random(14).shuffle(items)
for i, it in enumerate(items, 1):
    it["item_id"] = f"R{i:03d}"
out = ROOT / "runs/label_review"
out.mkdir(parents=True, exist_ok=True)
# The key goes outside the repository: the reviewers run as cmdc agents inside this tree.
key_dir = Path.home() / "label_review_private"
key_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(items)[["item_id", "label", "family", "source"]].to_csv(key_dir / "key.csv", index=False)
(out / "items.txt").write_text("\n".join(f"{it['item_id']}\t{it['text']}" for it in items) + "\n", encoding="utf-8")
print(len(items), pd.Series([it["source"].split(":")[0] for it in items]).value_counts().to_dict(),
      pd.Series([it["source"] for it in items if it["label"] == 0]).value_counts().to_dict())
