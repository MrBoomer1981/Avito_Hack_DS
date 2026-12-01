import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

work = Path(__file__).resolve().parent
repo = Path(os.environ.get("AVITO_PROJECT_DIR", work.parents[2]))
model_root = repo/"ML/results/v6_a2_contact_then_other_sold"
notebook = repo/"ML/models/experiments/chat_features/10splits__v6_a2_contact_then_other_sold_colab.ipynb"
flags = pd.read_csv(work/"buyer_listing_path_audit.csv").set_index("listing_id")
base = "A2"
pairs = {"positive_0.25":(.25,0), "positive_0.50":(.5,0), "positive_1.00":(1,0), "negative_0.50":(0,.5)}
variants = (base,*pairs)
nb = json.loads(notebook.read_text())
wanted = {"category_shares","quality_metrics","avito_score","summarize_dispersion","collect_metrics"}
nodes = [node for cell in nb["cells"] if cell["cell_type"] == "code" and not cell["source"][0].startswith("%")
         for node in ast.parse("".join(cell["source"])).body if isinstance(node,ast.FunctionDef) and node.name in wanted]
assert len(nodes) == len(wanted)
scope = dict(np=np,pd=pd,threadpool_limits=threadpool_limits,f1_score=f1_score,VARIANTS=variants,BASELINE=base)
for node in nodes:
    content = ast.unparse(node)
    if node.name == "summarize_dispersion":
        start = content.index("    observed['candidate_minus_a2']")
        end = content.index("    records = []",start)
        content = content[:start] + """    for candidate in VARIANTS[1:]:
        label = candidate + '_minus_a2'
        observed[label] = observed[candidate] - observed[BASELINE]
        bootstrap[label] = bootstrap[candidate] - bootstrap[BASELINE]
""" + content[end:]
    exec(content,scope)

stats = []
for filename,kind in (("oof_predictions.csv","grouped"),("temporal_predictions.csv","temporal")):
    src = pd.read_csv(model_root/"local_run"/filename).query('variant == "team_e5_plain_teacher"')
    rows=src.join(flags[["cross_chat_sale_proxy","all_active_refused"]],on="listing_id",validate="many_to_one")
    eligible=rows.answer.isna()
    positive=eligible&rows.cross_chat_sale_proxy
    negative=eligible&rows.all_active_refused&~rows.cross_chat_sale_proxy
    assert not (positive&negative).any()
    blocks = [rows.assign(variant=base)]
    for name,(wpos,wneg) in pairs.items():
        offset = positive*wpos-negative*wneg
        probability = rows.deal_probability.to_numpy(copy=True)
        active=offset.ne(0)
        probability[active]=expit(logit(probability[active].clip(1e-12,1-1e-12))+offset[active])
        outcome = (probability>=.45).astype(int)
        assert (outcome[~active]==rows.loc[~active,"predicted_is_deal"]).all()
        blocks.append(rows.assign(variant=name, deal_probability=probability, predicted_is_deal=outcome))
    predictions=pd.concat(blocks,ignore_index=True)
    by_seed=scope["collect_metrics"](predictions)[0]
    stats.append(by_seed.assign(protocol=kind))
    average=by_seed.groupby("variant")[["f1","f1_no_answer","avito_score","cat_share_mae","tp","fn","fp"]].mean().reindex(variants)
    print(kind,average.round(5).to_string())
    if kind=="grouped":
        d=scope["summarize_dispersion"](predictions,by_seed)
        d.to_csv(work/"offset_replay_dispersion.csv",index=False)
        print(d[d.comparison.str.endswith("_minus_a2") & d.metric.isin(["f1","avito_score"])].round(6).to_string(index=False))
pd.concat(stats,ignore_index=True).to_csv(work/"offset_replay_by_seed.csv",index=False)
