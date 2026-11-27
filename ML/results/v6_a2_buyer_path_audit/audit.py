from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
repo = Path(os.environ.get("AVITO_PROJECT_DIR", root.parents[2]))
data = repo/"deals/V6"
listing = pd.read_parquet(data/"listings.parquet", columns=[
    "listing_id","is_deal","dates_swapped","surveys_json","phone_views_total",
])
listing.listing_id=listing.listing_id.astype(int)
listing=listing.set_index("listing_id").sort_index()
listing["no_answer"]=listing.surveys_json.fillna("[]").map(json.loads).map(len).eq(0)
messages=pd.read_parquet(data/"messages.parquet",columns=[
    "listing_id","chat_number","message_number","author","text","listing_period",
])
messages.listing_id=messages.listing_id.astype(int)
messages=messages.loc[
    messages.listing_period.isna() & messages.listing_id.isin(listing.index[listing.dates_swapped.ne(1)])
    & messages.author.isin(["buyer","seller"])
].sort_values(["listing_id","chat_number","message_number"])
text=messages.text.fillna("").str.lower().str.replace("ё","е")
question=text.str.contains("?",regex=False)
clean=(
    text.str.replace(r"[^\w\s]"," ",regex=True).str.replace(r"\s+"," ",regex=True).str.strip()
)
buyer=messages.author.eq("buyer")
seller=messages.author.eq("seller")
intent=buyer & ~question & clean.str.fullmatch(
    r"(?:беру|забираю|хорошо договорились|отложите для меня(?: пожалуйста)?|заберу (?:сегодня|завтра|вечером|днем))"
)
agreement=seller & ~question & clean.str.fullmatch(
    r"(?:договорились|хорошо жду|подходит жду|хорошо отложу|отложу для вас)"
)
arrival=buyer & ~question & clean.str.fullmatch(
    r"(?:я )?(?:подъехал[аи]?|приехал[аи]?|(?:уже )?на месте)(?: у подъезда)?"
)
meeting=seller & ~question & clean.str.fullmatch(r"(?:выхожу|спускаюсь|сейчас выйду)")
thanks=buyer & ~question & clean.str.fullmatch(r"(?:спасибо все отлично|все супер спасибо)")
refused=buyer & ~question & clean.str.contains(
    r"\b(?:передумал[аи]?|не возьму|не буду брать|не приеду|не смогу приехать|купил[аи]? в другом месте)\b",
    regex=True,
) & ~clean.str.contains(r"\b(?:перенес[а-я]*|перенест[а-я]*|в другой день|в другое время|давайте завтра)\b",regex=True)
event=np.select([refused, intent, agreement, arrival, meeting, thanks],
                ["refused","intent","agreement","arrival","meeting","thanks"],default="")
turns=messages[["listing_id","chat_number","message_number"]].assign(event=event)
chat_rows=[]
has_buyer=messages.loc[buyer & clean.ne(""),["listing_id","chat_number"]].drop_duplicates()
path_tokens={"intent":1,"agreement":2,"arrival":3,"meeting":4,"thanks":5}
for ids, group in turns.loc[turns.event.ne("")].groupby(["listing_id","chat_number"],sort=False):
    state=0
    terminal_refusal=False
    had_active_contact=False
    had_refusal=False
    path=[]
    for msg,event in group[["message_number","event"]].itertuples(index=False,name=None):
        if event in ("intent","arrival"):
            if terminal_refusal:
                state=0
            terminal_refusal=False
            state=max(state,path_tokens[event])
            had_active_contact=True
            path.append((int(msg),event))
        elif event=="agreement" and state==1 and not terminal_refusal:
            state=2
            path.append((int(msg),event))
        elif event=="meeting" and state>=3 and not terminal_refusal:
            state=max(state,4)
            path.append((int(msg),event))
        elif event=="thanks" and state>=4 and not terminal_refusal:
            state=5
            path.append((int(msg),event))
        elif event=="refused":
            terminal_refusal=True
            had_refusal=True
            path.append((int(msg),event))
    chat_rows.append((*ids, had_active_contact, terminal_refusal, state, had_refusal, json.dumps(path,ensure_ascii=False)))
paths=pd.DataFrame(chat_rows,columns=[
    "listing_id","chat_number","had_active_contact","terminal_refusal","max_active_stage","had_refusal","events",
])
paths=has_buyer.merge(paths,on=["listing_id","chat_number"],how="left",validate="one_to_one")
for col in ("had_active_contact","terminal_refusal","had_refusal"):
    paths[col]=paths[col].fillna(False).astype(bool)
paths["max_active_stage"]=paths.max_active_stage.fillna(0).astype("int8")
paths["events"]=paths.events.fillna("[]")
paths["meeting_completed_proxy"]=paths.max_active_stage.eq(5)&~paths.terminal_refusal
paths["active_chat_rejected"]=paths.had_active_contact&paths.terminal_refusal
paths["active_chat_open"]=paths.had_active_contact&~paths.terminal_refusal&~paths.meeting_completed_proxy
paths.to_csv(root/"buyer_chat_paths.csv",index=False)

agg=paths.groupby("listing_id").agg(
    buyer_chats=("chat_number","size"),
    active_chats=("had_active_contact","sum"),
    meeting_chats=("meeting_completed_proxy","sum"),
    rejected_active_chats=("active_chat_rejected","sum"),
    open_active_chats=("active_chat_open","sum"),
)
out=listing[["no_answer","is_deal","phone_views_total"]].join(agg).fillna({col:0 for col in agg.columns})
for col in agg.columns:
    out[col]=out[col].astype(int)
sold=pd.read_csv(repo/"ML/results/v6_a2_contact_then_other_sold/activation_audit.csv",usecols=["listing_id"])
out["cross_chat_sale_proxy"]=out.index.isin(sold.listing_id)
out["meeting_signal"]=out.meeting_chats.gt(0)
out["all_active_refused"]=(out.active_chats.gt(0)&out.active_chats.eq(out.rejected_active_chats))
out["strict_refusal"]=out.all_active_refused & ~out.cross_chat_sale_proxy & out.phone_views_total.eq(0)
assert not (out.meeting_signal&out.strict_refusal).any()
assert (out.active_chats==out.meeting_chats+out.rejected_active_chats+out.open_active_chats).all()
out.to_csv(root/"buyer_listing_path_audit.csv")
print("working messages",len(messages),"buyer chats",len(paths),"buyer listings",out.buyer_chats.gt(0).sum())
arch=repo/"ML/results/v6_a2_contact_then_other_sold/local_run/oof_predictions.csv"
oof=pd.read_csv(arch).query('variant == "team_e5_plain_teacher"').join(
    out[["meeting_signal","all_active_refused","strict_refusal","cross_chat_sale_proxy"]],on="listing_id",validate="many_to_one")
rows=[]
for signal in ("meeting_signal","all_active_refused","strict_refusal","cross_chat_sale_proxy"):
    x=out.loc[out[signal]]
    no_survey=x.loc[x.no_answer]
    verified=no_survey.loc[no_survey.is_deal.notna()]
    selected=oof.loc[oof[signal]&oof.answer.isna()]
    counts=selected.assign(fn=selected.is_deal.eq(1)&selected.predicted_is_deal.eq(0),
                           fp=selected.is_deal.eq(0)&selected.predicted_is_deal.eq(1)).groupby("seed")[["fn","fp"]].sum()
    rows.append(dict(signal=signal,catalog=len(x),no_answer=len(no_survey),no_answer_gold=len(verified),
                     gold_deals=int(verified.is_deal.eq(1).sum()),gold_non_deals=int(verified.is_deal.eq(0).sum()),
                     fn_mean=counts.fn.mean(),fp_mean=counts.fp.mean()))
sum_df=pd.DataFrame(rows)
sum_df.to_csv(root/"signal_summary.csv",index=False)
print(sum_df.to_string(index=False))
