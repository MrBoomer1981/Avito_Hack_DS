"""Reproducible exploratory chat research. No model is fitted.

The external-continuation review mark uses known is_deal and must never be used
as an input for predicting that same label. A listing label is not a chat label.
"""
import argparse
import collections
import csv
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
import re
import unicodedata

os.environ.setdefault('MPLCONFIGDIR', '/tmp/hackathon-mpl-cache')
import numpy as np
from scipy.stats import fisher_exact, norm, pearsonr, spearmanr


PHRASES = {
 'intent': ['Беру', 'Забираю', 'Хорошо договорились', 'Отложите для меня пожалуйста'],
 'address_request': ['Скиньте адрес пожалуйста', 'Куда подъехать'],
 'seller_agreement': ['Договорились', 'Хорошо жду', 'Подходит жду', 'Хорошо отложу', 'Отложу для вас'],
 'arrival': ['Подъехал', 'Подъехал у подъезда', 'Я на месте'],
 'seller_meeting': ['Выхожу', 'Спускаюсь', 'Сейчас выйду'],
 'hard_cancel': ['Не смогу приехать извините', 'Извините передумал',
                 'Извините планы поменялись не приеду', 'Всё-таки не возьму извините'],
 'thinking': ['Подумаю спасибо'], 'expensive': ['Дорого спасибо'],
 'bought_elsewhere': ['Уже купил в другом месте'],
 'neutral_thanks': ['Понял спасибо'], 'plain_thanks': ['Спасибо'], 'regret': ['Жаль спасибо'],
 'positive_thanks': ['Спасибо всё отлично', 'Всё супер спасибо'],
 'reschedule': ['Планы поменялись давайте в другой день',
                'Не получается приехать можно перенести',
                'Извините не смогу в это время давайте перенесём'],
 'late': ['Извините опаздываю буду через 10 минут'],
 'payment_intent': ['Переводом можно', 'Оплачу переводом при встрече'],
 'seller_sold': ['Продано', 'Уже продано', 'Извините уже продал'],
 'seller_unavailable': ['Уже нет извините'],
}
BUYER = set(PHRASES) - {'seller_agreement', 'seller_meeting', 'seller_sold', 'seller_unavailable'}
NEGATIVE = {'hard_cancel', 'thinking', 'expensive', 'bought_elsewhere'}
EVENT_TITLES = {
 'intent':'Намерение купить', 'address_request':'Просьба прислать адрес',
 'seller_address':'Продавец сообщает место встречи', 'seller_agreement':'Продавец подтверждает договорённость',
 'time_proposal':'Конкретное время встречи', 'departure':'Покупатель выехал',
 'arrival':'Покупатель сообщил о приезде', 'seller_meeting':'Продавец выходит / спускается',
 'hard_cancel':'Явная отмена покупки или приезда', 'thinking':'«Подумаю, спасибо»',
 'expensive':'«Дорого, спасибо»', 'bought_elsewhere':'«Уже купил в другом месте»',
 'neutral_thanks':'«Понял, спасибо»', 'plain_thanks':'«Спасибо» без пояснения',
 'regret':'«Жаль, спасибо»', 'positive_thanks':'Позитивная благодарность',
 'reschedule':'Перенос встречи', 'late':'Предупреждение об опоздании',
 'payment_intent':'Обсуждение способа оплаты', 'seller_sold':'Продавец сообщает «Продано»',
 'seller_unavailable':'Продавец сообщает «Уже нет»',
}
SEQUENCES = {
 'intent_then_agreement':('intent','seller_agreement'),
 'address_then_arrival':('seller_address','arrival'),
 'intent_then_arrival':('intent','arrival'),
 'arrival_then_meeting':('arrival','seller_meeting'),
 'arrival_then_positive_thanks':('arrival','positive_thanks'),
 'intent_then_cancel':('intent','hard_cancel'),
 'reschedule_then_departure':('reschedule','departure'),
 'reschedule_then_arrival':('reschedule','arrival'),
 'cancel_then_arrival':('hard_cancel','arrival'),
 'arrival_then_cancel':('arrival','hard_cancel'),
}
SEQ_TITLES = {
 'intent_then_agreement':'Намерение купить → подтверждение продавца',
 'address_then_arrival':'Адрес продавца → приезд покупателя',
 'intent_then_arrival':'Намерение купить → приезд',
 'arrival_then_meeting':'Приезд → продавец выходит',
 'arrival_then_positive_thanks':'Приезд → позитивная благодарность',
 'intent_then_cancel':'Намерение купить → отмена',
 'reschedule_then_departure':'Перенос → покупатель выехал',
 'reschedule_then_arrival':'Перенос → покупатель приехал',
 'cancel_then_arrival':'Отмена → последующий приезд в том же чате',
 'arrival_then_cancel':'Приезд → отказ от покупки в том же чате',
}
PATHS = {
 'intent_address_arrival':('intent','seller_address','arrival'),
 'address_departure_arrival':('seller_address','departure','arrival'),
 'intent_departure_arrival':('intent','departure','arrival'),
 'arrival_meeting_thanks':('arrival','seller_meeting','positive_thanks'),
 'intent_agreement_cancel':('intent','seller_agreement','hard_cancel'),
}
PATH_TITLES = {
 'intent_address_arrival':'Намерение купить → адрес → приезд',
 'address_departure_arrival':'Адрес → выезд → приезд',
 'intent_departure_arrival':'Намерение купить → выезд → приезд',
 'arrival_meeting_thanks':'Приезд → продавец выходит → благодарность',
 'intent_agreement_cancel':'Намерение купить → подтверждение продавца → отмена',
}
EXTRA_TITLES = {
 'all_negative_endings':'Все диалоги заканчиваются отказом / уходом',
 'any_negative_ending':'Хотя бы один диалог заканчивается отказом / уходом',
 'negative_and_other_arrival':'Отказ в одном чате и приезд в другом',
 'refusal_then_other_arrival':'Отказ → более поздний приезд в другом чате',
 'departure_without_arrival':'Есть выезд, нет сообщения о приезде в том же чате',
 'arrival_without_positive_thanks':'Есть приезд, нет позитивной благодарности в том же чате',
 'intent_cancel_without_arrival':'Намерение → отмена без последующего приезда в том же чате',
 'reschedule_without_departure_or_arrival':'Перенос без последующего выезда или приезда',
}
ALL_FLAGS = list(EVENT_TITLES) + list(SEQUENCES) + list(PATHS) + list(EXTRA_TITLES)
TIMING = {
 'intent_to_arrival':('intent','arrival'), 'address_to_arrival':('seller_address','arrival'),
 'arrival_to_seller_meeting':('arrival','seller_meeting'),
 'arrival_to_close':('arrival',None), 'intent_to_close':('intent',None),
 'cancel_to_close':('hard_cancel',None), 'positive_thanks_to_close':('positive_thanks',None),
}
TIMING_TITLES = {
 'intent_to_arrival':'Намерение купить → приезд', 'address_to_arrival':'Адрес → приезд',
 'arrival_to_seller_meeting':'Приезд → продавец выходит',
 'arrival_to_close':'Приезд → закрытие объявления', 'intent_to_close':'Намерение купить → закрытие',
 'cancel_to_close':'Отмена → закрытие', 'positive_thanks_to_close':'Благодарность → закрытие',
}
END_TITLES = {
 'negative':'Отказ / уход покупателя', 'neutral_exit':'Нейтральное завершение покупателем',
 'positive_thanks':'Позитивная благодарность', 'plain_thanks':'Благодарность без пояснения',
 'seller_unavailable':'Продавец сообщил, что предложение недоступно',
 'arrival_unconfirmed_purchase':'Встреча без письменного подтверждения покупки',
 'pending_question':'Последний вопрос остался без ответа',
 'pending_arrangement':'Договорённость без явного завершения',
 'information_without_ack':'Информация без дальнейшего подтверждения',
 'empty_tail':'Последнее сообщение без текста',
}
CHANNEL_NAMES = ['telegram','телеграм','телега','whatsapp','whatsap','watsapp','watsap',
                 'ватсап','вацап','вотсап','viber','вайбер','skype','скайп','discord','дискорд',
                 'instagram','инстаграм','вконтакте','wechat','вичат','email','имейл','мессенджер','месенджер']
SHORT_CHANNEL = re.compile(r'(?<!\w)(тг|tg|вк|vk|max|макс|sms|смс|личка|личку|личке|почта|почту|почте)(?!\w)',re.I)
LINK = re.compile(r'https?://|www\.|t\s*\.\s*me/|wa\s*\.\s*me/|[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}|(?<!\w)@[a-zа-я0-9_]{3,}|(?<!\w)[a-z0-9-]+\.(?:ru|com|net|org|me)\b',re.I)
PHONE = re.compile(r'(?<!\d)(?:\+?7|8)(?:[\s()\-]*\d){10}(?!\d)')


def normalized(text):
    return unicodedata.normalize('NFKC', text).lower().replace('ё','е')


def compact(text):
    return re.sub('[^а-яa-z]','',normalized(text))


def one_edit(a,b):
    if a==b:return True
    if abs(len(a)-len(b))>1:return False
    if len(a)==len(b):
        ds=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
        return len(ds)==1 or (len(ds)==2 and ds[1]==ds[0]+1 and a[ds[0]]==b[ds[1]] and a[ds[1]]==b[ds[0]])
    if len(a)<len(b):a,b=b,a
    i=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),len(b))
    return a[:i]+a[i+1:]==b


CANONICAL={k:[compact(s) for s in ss] for k,ss in PHRASES.items()}


def message_events(m):
    txt=m['text']; s=normalized(txt); c=compact(txt); author=m['author']; found=set()
    if author not in {'buyer','seller'}:return found
    for key,phrases in CANONICAL.items():
        if (author=='buyer') != (key in BUYER):continue
        if c in phrases or any(len(p)>=8 and one_edit(c,p) for p in phrases):found.add(key)
    if author=='buyer' and re.match(r'^(?:выезжаю|еду)',c):found.add('departure')
    if author=='seller' and re.search(r'\b(?:ул|улица|метро|подъезд)\b',s):found.add('seller_address')
    if re.search(r'\b\d{1,2}:\d{2}\b',s) and re.search(r'давайте|удоб|подъех|приех|забра|сегодня|завтра|послезавтра',s):found.add('time_proposal')
    return found


def external_evidence(m):
    s=normalized(m['text']); c=compact(s)
    channel=any(name in c for name in CHANNEL_NAMES) or bool(SHORT_CHANNEL.search(s))
    contact=bool(LINK.search(s) or PHONE.search(s))
    # A call request is not evidence that a call occurred or a messenger was used.
    call_request=bool(re.search('позвон|созвон|набери|наберите',s))
    call_done=bool(re.search('позвонил|созвонились|перезвонил|звонил',s))
    vague=bool(re.search(r'перейд|перейти|перейдем|напиш|написал|свяж|контакт',s))
    return dict(channel_mention=int(channel),contact_or_link=int(contact),
                phone_call_request=int(call_request),phone_call_claim=int(call_done),
                vague_communication=int(vague))


def ordered_pair(events,a,b):
    starts=[e for e in events if a in e['events']]
    ends=[e for e in events if b in e['events']]
    # Select the latest completed pair; stages must be in the same chat, in order.
    for end in reversed(ends):
        prior=[start for start in starts if start['index']<end['index']]
        if prior:return prior[-1],end
    return None


def ordered_path(events,path):
    limit=len(events)
    for step in reversed(path):
        candidates=[e['index'] for e in events if e['index']<limit and step in e['events']]
        if not candidates:return False
        limit=max(candidates)
    return True


def end_kind(events):
    last=events[-1]; ev=last['events']; buyer=[e for e in events if e['author']=='buyer']
    if not last['text'].strip():return 'empty_tail'
    tail=buyer[-1] if buyer else None
    if tail and 'positive_thanks' in tail['events']:return 'positive_thanks'
    if any(('seller_sold' in e['events'] or 'seller_unavailable' in e['events']) for e in events):return 'seller_unavailable'
    if tail and tail['events'] & NEGATIVE:return 'negative'
    if tail and 'neutral_thanks' in tail['events']:return 'neutral_exit'
    if tail and 'plain_thanks' in tail['events']:return 'plain_thanks'
    if any('arrival' in e['events'] for e in events):return 'arrival_unconfirmed_purchase'
    s=normalized(last['text'])
    if '?' in s or re.search(r'\b(?:ждать вас|вы где|вы приедете|актуально|когда|сколько|какое|есть дефекты|документы есть)\b',s):return 'pending_question'
    if any(e['events'] & {'intent','time_proposal','seller_agreement','departure'} for e in events):return 'pending_arrangement'
    return 'information_without_ack'


def wilson(k,n):
    if not n:return [None,None]
    z=norm.ppf(.975);p=k/n;d=1+z*z/n;mid=(p+z*z/(2*n))/d;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,mid-half),min(1,mid+half)]


def association(rows,feature):
    x=np.array([bool(r[feature]) for r in rows]);y=np.array([int(r['is_deal']) for r in rows])
    n1=int(x.sum());n0=int((~x).sum());k1=int(y[x].sum());k0=int(y[~x].sum());valid=bool(n1 and n0)
    return dict(feature=feature,title=EVENT_TITLES.get(feature,SEQ_TITLES.get(feature,PATH_TITLES.get(feature,EXTRA_TITLES.get(feature,feature)))),
                n_with=n1,deals_with=k1,rate_with=k1/n1 if n1 else None,ci95_with=wilson(k1,n1),
                n_without=n0,deals_without=k0,rate_without=k0/n0 if n0 else None,ci95_without=wilson(k0,n0),
                phi=float(pearsonr(x.astype(int),y).statistic) if valid and len(set(y))>1 else None,
                fisher_p=float(fisher_exact([[k1,n1-k1],[k0,n0-k0]]).pvalue) if valid else None)


def holm(items,pkey='fisher_p'):
    ordered=sorted([s for s in items if s[pkey] is not None],key=lambda s:s[pkey]);running=0
    for i,s in enumerate(ordered):
        running=max(running,min(1,(len(ordered)-i)*s[pkey]));s['holm_p']=running


def describe(rows):
    n=len(rows);k=sum(int(r['is_deal']) for r in rows)
    return dict(n=n,deals=k,rate=k/n if n else None,ci95=wilson(k,n))


def save_csv(path,rows,fields=None):
    fields=fields or (list(rows[0]) if rows else ['no_rows'])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    listings=[];chat_features=[];timing_rows=[];flagged_chats=[];listing_review=[];metadata={}
    counts=collections.Counter();all_event_frequency=collections.Counter();review_message_frequency=collections.Counter();event_examples=collections.defaultdict(list)
    with args.input.open(encoding='utf-8-sig',newline='') as f:
      for r in csv.DictReader(f):
        counts['listings']+=1;known=r['is_deal'] in ('0','1');label=int(r['is_deal']) if known else ''
        if known:metadata[r['listing_id']]={'close_type':r['close_type'],'seller_type':r['seller_type']}
        pub=datetime.fromisoformat(r['published_at']);close=datetime.fromisoformat(r['closed_at']);assert pub<=close
        grouped=collections.defaultdict(list);full_grouped=collections.defaultdict(list);seen=set()
        for m in json.loads(r['messages_json']):
            counts['source_messages']+=1;key=tuple(m.get(c,'') for c in ['chat_id','sent_at','author','text'])
            if key in seen:counts['duplicates_removed']+=1;continue
            seen.add(key);t=datetime.fromisoformat(m['sent_at']);base=dict(m);base['time']=t
            base['events']=message_events(m);full_grouped[m['chat_id']].append(base)
            if t<pub:counts['before_publication']+=1;continue
            if t>close:counts['after_close']+=1;continue
            grouped[m['chat_id']].append(base)
        counts['source_chats']+=len(full_grouped)
        cf=[];frow=dict(listing_id=r['listing_id'],is_deal=label,has_preclose_buyer_chat=0,
                       buyer_chat_count=0,two_sided_chat_count=0,negative_ending_chat_count=0,
                       arrival_chat_count=0,positive_thanks_chat_count=0,max_stage=0)
        frow.update({key:0 for key in ALL_FLAGS});latest_intervals={}
        for cid,ms in grouped.items():
            ms.sort(key=lambda e:e['time'])
            for idx,e in enumerate(ms):e['index']=idx
            buyer=[e for e in ms if e['author']=='buyer'];seller=[e for e in ms if e['author']=='seller']
            if not buyer:counts['chats_without_preclose_buyer']+=1;continue
            evset=set().union(*(e['events'] for e in ms));tail=buyer[-1];negative=bool(tail['events']&NEGATIVE)
            stage=5 if 'positive_thanks' in evset else 4 if 'arrival' in evset else 3 if 'departure' in evset else 2 if evset&{'intent','seller_agreement','seller_address','time_proposal'} else 1
            c=dict(listing_id=r['listing_id'],chat_id=cid,is_deal=label,buyer_messages=len(buyer),seller_messages=len(seller),
                   stage=stage,end_kind=end_kind(ms),negative_buyer_ending=int(negative),
                   last_author=ms[-1]['author'],last_text=ms[-1]['text'],last_buyer_text=tail['text'],
                   last_message_at=ms[-1]['sent_at'],first_message_at=ms[0]['sent_at'])
            c.update({key:int(key in evset) for key in EVENT_TITLES})
            for name,(a,b) in SEQUENCES.items():c[name]=int(ordered_pair(ms,a,b) is not None)
            for name,path in PATHS.items():c[name]=int(ordered_path(ms,path))
            c['departure_without_arrival']=int('departure' in evset and 'arrival' not in evset)
            c['arrival_without_positive_thanks']=int('arrival' in evset and 'positive_thanks' not in evset)
            c['intent_cancel_without_arrival']=int(c['intent_then_cancel'] and not c['cancel_then_arrival'])
            c['reschedule_without_departure_or_arrival']=int(c['reschedule'] and not(c['reschedule_then_departure'] or c['reschedule_then_arrival']))
            frow['buyer_chat_count']+=1;frow['two_sided_chat_count']+=bool(seller);frow['negative_ending_chat_count']+=negative
            frow['arrival_chat_count']+=c['arrival'];frow['positive_thanks_chat_count']+=c['positive_thanks'];frow['max_stage']=max(frow['max_stage'],stage)
            for key in EVENT_TITLES:all_event_frequency[key]+=c[key]
            for key in list(EVENT_TITLES)+list(SEQUENCES)+list(PATHS)+['departure_without_arrival','arrival_without_positive_thanks','intent_cancel_without_arrival','reschedule_without_departure_or_arrival']:frow[key]=max(frow[key],c[key])
            for name,(a,b) in TIMING.items():
                if b:
                    pair=ordered_pair(ms,a,b)
                    if pair:start,end=pair;t1=start['time'];t2=end['time']
                    else:continue
                else:
                    starts=[e for e in ms if a in e['events']]
                    if not starts:continue
                    t1=starts[-1]['time'];t2=close
                rec=dict(listing_id=r['listing_id'],chat_id=cid,is_deal=label,timing=name,start_at=t1.isoformat(sep=' '),end_at=t2.isoformat(sep=' '),hours=(t2-t1).total_seconds()/3600)
                if name not in latest_intervals or (t2,t1)>(latest_intervals[name][0],latest_intervals[name][1]):latest_intervals[name]=(t2,t1,rec)
            cf.append((c,ms))
        counts['preclose_buyer_chats']+=len(cf)
        counts['chats_without_eligible_preclose_history']+=len(full_grouped)-len(cf)
        if known:counts['known_chats_without_eligible_preclose_history']+=len(full_grouped)-len(cf)
        frow['has_preclose_buyer_chat']=int(frow['buyer_chat_count']>0)
        frow['any_negative_ending']=int(frow['negative_ending_chat_count']>0)
        frow['all_negative_endings']=int(frow['buyer_chat_count']>0 and frow['negative_ending_chat_count']==frow['buyer_chat_count'])
        negatives=[(c,ms) for c,ms in cf if c['negative_buyer_ending']];arrivals=[(c,ms) for c,ms in cf if c['arrival']]
        frow['negative_and_other_arrival']=int(any(a['chat_id']!=b['chat_id'] for a,_ in negatives for b,_ in arrivals))
        frow['refusal_then_other_arrival']=int(any(a['chat_id']!=b['chat_id'] and datetime.fromisoformat(a['last_message_at'])<e['time'] for a,_ in negatives for b,ems in arrivals for e in ems if 'arrival' in e['events']))
        frow['negative_ending_share']=frow['negative_ending_chat_count']/frow['buyer_chat_count'] if frow['buyer_chat_count'] else ''
        # This review flag deliberately uses the true outcome, so it is diagnostic only.
        marked=[]
        full_flags={}
        for cid,fms in full_grouped.items():
            fms.sort(key=lambda e:e['time'])
            for idx,e in enumerate(fms):e['index']=idx
            full_flags[cid]=dict(arrival=any('arrival' in e['events'] for e in fms),positive_thanks=any('positive_thanks' in e['events'] for e in fms),end_kind=end_kind(fms))
        for c,ms in cf:
            ff=full_flags[c['chat_id']]
            c['end_kind_full_log']=ff['end_kind']
            c['arrival_full_log']=int(ff['arrival'])
            c['positive_thanks_full_log']=int(ff['positive_thanks'])
            c['has_message_after_close']=int(any(e['time']>close for e in full_grouped[c['chat_id']]))
            external_mark='' if label=='' else int(label==1 and ff['end_kind'] not in {'positive_thanks','plain_thanks','seller_unavailable'})
            c['possible_external_continuation_diagnostic_only']=external_mark
            chat_features.append(c)
            if not external_mark:continue
            other_completion=any(cid!=c['chat_id'] and info['positive_thanks'] for cid,info in full_flags.items())
            other_arrival=any(cid!=c['chat_id'] and info['arrival'] for cid,info in full_flags.items())
            own_arrival=bool(ff['arrival'])
            reason='another_chat_positive_thanks' if other_completion else 'another_chat_arrival' if other_arrival else 'own_chat_arrival' if own_arrival else 'no_arrival_or_completion_in_visible_chats'
            evs=collections.Counter();evidence_texts=[]
            for m in sorted(full_grouped[c['chat_id']],key=lambda e:e['time']):
                ee=external_evidence(m);evs.update(ee)
                if any(ee.values()):evidence_texts.append(dict(author=m['author'],sent_at=m['sent_at'],text=m['text'],**ee))
            flag=dict(c);flag.update(explanation=reason,other_chat_positive_thanks=int(other_completion),other_chat_arrival=int(other_arrival),own_chat_arrival=int(own_arrival))
            flag['end_kind_ru']=END_TITLES[ff['end_kind']]
            flag['explanation_ru']={'another_chat_positive_thanks':'В другом чате есть позитивная благодарность',
                                    'another_chat_arrival':'В другом чате есть сообщение о приезде',
                                    'own_chat_arrival':'В этом чате есть приезд; покупка письменно не подтверждена',
                                    'no_arrival_or_completion_in_visible_chats':'Ни в одном чате нет приезда или позитивной благодарности'}[reason]
            flag['review_note_ru']='Гипотеза о ненаблюдаемом продолжении; метка сделки относится к объявлению, не к этому покупателю.'
            flag.update({k:evs[k] for k in ['channel_mention','contact_or_link','phone_call_request','phone_call_claim','vague_communication']})
            flag['external_evidence_json']=json.dumps(evidence_texts,ensure_ascii=False)
            flag['full_chat_json']=json.dumps([{k:v for k,v in m.items() if k not in {'time','events','index'}} for m in sorted(full_grouped[c['chat_id']],key=lambda e:e['time'])],ensure_ascii=False)
            flagged_chats.append(flag);marked.append(flag)
            for m in full_grouped[c['chat_id']]:review_message_frequency[m['text']]+=1
        frow['possible_external_continuation_diagnostic_only']='' if label=='' else int(bool(marked))
        frow['flagged_chat_count']=len(marked)
        listings.append(frow)
        timing_rows.extend(rec for _,_,rec in latest_intervals.values())
        if label==1 and (marked or not frow['buyer_chat_count']):
            phone_events=[]
            for e in json.loads(r['events_json']):
                if e.get('event_type')=='phone_view':
                    t=datetime.fromisoformat(e['event_time'])
                    if pub<=t<=close:phone_events.append(t)
            last_chat=max((datetime.fromisoformat(c['last_message_at']) for c,_ in cf),default=None)
            detail=dict(listing_id=r['listing_id'],is_deal=label,
                        possible_external_continuation_diagnostic_only=int(bool(marked)),no_chat_despite_verified_deal=int(not cf),
                        flagged_chat_count=len(marked),buyer_chat_count=frow['buyer_chat_count'],
                        arrival_chat_count=frow['arrival_chat_count'],positive_thanks_chat_count=frow['positive_thanks_chat_count'],
                        arrival_chat_count_full_log=sum(info['arrival'] for info in full_flags.values()),
                        positive_thanks_chat_count_full_log=sum(info['positive_thanks'] for info in full_flags.values()),
                        strongest_visible_explanation='positive_thanks_in_chat' if any(info['positive_thanks'] for info in full_flags.values()) else 'arrival_in_chat' if any(info['arrival'] for info in full_flags.values()) else 'no_written_arrival_or_completion',
                        phone_views_total=r['phone_views_total'],phone_events_preclose=len(phone_events),
                        phone_view_after_last_chat=int(bool(last_chat and any(t>last_chat for t in phone_events))),
                        last_phone_view= max(phone_events).isoformat(sep=' ') if phone_events else '',
                        last_message_at=last_chat.isoformat(sep=' ') if last_chat else '',closed_at=r['closed_at'],
                        survey_answers=' | '.join(e['answer'] for e in json.loads(r['surveys_json'])),
                        seller_type=r['seller_type'],close_type=r['close_type'],category=r['category'],
                        channel_mentions=sum(c['channel_mention'] for c in marked),contact_or_link=sum(c['contact_or_link'] for c in marked),
                        phone_call_requests=sum(c['phone_call_request'] for c in marked),phone_call_claims=sum(c['phone_call_claim'] for c in marked),
                        vague_communication=sum(c['vague_communication'] for c in marked))
            detail['priority_review_no_visible_arrival_or_completion']=int(bool(marked) and detail['strongest_visible_explanation']=='no_written_arrival_or_completion')
            detail['review_note_ru']='Диагностическая гипотеза на основании известной сделки; факт перехода не установлен.'
            listing_review.append(detail)
    eligible=[r for r in listings if r['is_deal']!='' and r['has_preclose_buyer_chat']]
    known=[r for r in listings if r['is_deal']!='']
    stats=[association(eligible,name) for name in ALL_FLAGS];holm(stats)
    conditional=[]
    for base,test in [('intent','intent_then_arrival'),('intent','intent_then_agreement'),
                      ('intent','intent_then_cancel'),('arrival','arrival_then_positive_thanks'),
                      ('arrival','arrival_then_meeting'),('seller_address','address_then_arrival'),
                      ('reschedule','reschedule_then_arrival'),('arrival','arrival_then_cancel')]:
        subset=[r for r in eligible if r[base]]
        result=association(subset,test);result['base_feature']=base;result['base_n']=len(subset);conditional.append(result)
    holm(conditional)
    redundancy=[]
    related=['intent','seller_address','time_proposal','departure','arrival','seller_meeting','positive_thanks','hard_cancel']
    for i,a in enumerate(related):
        for b in related[i+1:]:
            xx=np.array([r[a] for r in eligible]);yy=np.array([r[b] for r in eligible]);valid=len(set(xx))>1 and len(set(yy))>1
            redundancy.append(dict(feature_a=a,feature_b=b,phi=float(pearsonr(xx,yy).statistic) if valid else None,both=int((xx.astype(bool)&yy.astype(bool)).sum()),n=len(eligible)))
    stages=[]
    for stage,title in [(1,'Только интерес / общие вопросы'),(2,'Адрес / намерение / согласование'),(3,'Покупатель выехал'),(4,'Покупатель приехал'),(5,'Позитивная благодарность')]:
        rr=[r for r in eligible if r['max_stage']==stage];stages.append(dict(stage=stage,title=title,**describe(rr)))
    multi=[]
    for title,pred in [('Нет отказов в концах чатов',lambda r:not r['any_negative_ending']),('Отказом закончилась часть чатов',lambda r:r['any_negative_ending'] and not r['all_negative_endings']),('Отказом закончились все чаты',lambda r:r['all_negative_endings']),('Отказ и приезд в другом чате',lambda r:r['negative_and_other_arrival'])]:
        rr=[r for r in eligible if pred(r)];multi.append(dict(group=title,**describe(rr)))
    strata=[]
    for title,pred in [('1 чат',lambda n:n==1),('2–4 чата',lambda n:2<=n<=4),('5+ чатов',lambda n:n>=5)]:
        for flag in [0,1]:
            rr=[r for r in eligible if pred(r['buyer_chat_count']) and r['any_negative_ending']==flag];strata.append(dict(chat_count_group=title,has_negative_ending=flag,**describe(rr)))
    timings=[]
    for name in TIMING:
        rr=[r for r in timing_rows if r['timing']==name and r['is_deal']!=''];x=np.array([r['hours'] for r in rr]);y=np.array([r['is_deal'] for r in rr]);valid=len(rr)>2 and len(set(x))>1 and len(set(y))>1
        res=spearmanr(x,y) if valid else None
        d=dict(timing=name,title=TIMING_TITLES[name],n=len(rr),spearman_r=float(res.statistic) if res else None,p=float(res.pvalue) if res else None)
        for label in [0,1]:
            vals=x[y==label];d[str(label)]=dict(n=len(vals),median_hours=float(np.median(vals)) if len(vals) else None,q25_hours=float(np.quantile(vals,.25)) if len(vals) else None,q75_hours=float(np.quantile(vals,.75)) if len(vals) else None)
        timings.append(d)
    holm(timings,'p')
    timing_close_type=[]
    for name in ['arrival_to_close','intent_to_close']:
        for close_type in sorted({m['close_type'] for m in metadata.values()}):
            for label in [0,1]:
                vals=[rec['hours'] for rec in timing_rows if rec['timing']==name and rec['is_deal']==label and metadata[rec['listing_id']]['close_type']==close_type]
                if vals:timing_close_type.append(dict(timing=name,close_type=close_type,is_deal=label,n=len(vals),median_hours=float(np.median(vals))))
    timing_bins=[]
    for name in ['arrival_to_close','intent_to_close']:
        rr=[r for r in timing_rows if r['timing']==name and r['is_deal']!='']
        for lo,hi,title in [(0,1,'Менее часа'),(1,24,'1–24 часа'),(24,float('inf'),'От суток')]:
            ss=[r for r in rr if lo<=r['hours']<hi];timing_bins.append(dict(timing=name,interval=title,**describe(ss)))
    reviews_by_reason=collections.Counter(c['explanation'] for c in flagged_chats)
    external_totals={key:sum(c[key] for c in flagged_chats) for key in ['channel_mention','contact_or_link','phone_call_request','phone_call_claim','vague_communication']}
    missing_visible=[r for r in listing_review if r['strongest_visible_explanation']=='no_written_arrival_or_completion' and r['flagged_chat_count']>0]
    no_chat=[r for r in listing_review if r['no_chat_despite_verified_deal']]
    external_summary=dict(marked_chats=len(flagged_chats),marked_listings=sum(bool(r['flagged_chat_count']) for r in listing_review),
        known_deals_without_chat=sum(r['no_chat_despite_verified_deal'] for r in listing_review),by_chat_explanation=dict(reviews_by_reason),
        flagged_listings_without_arrival_or_positive_thanks=len(missing_visible),
        missing_visible_with_phone_events=sum(r['phone_events_preclose']>0 for r in missing_visible),
        missing_visible_with_phone_request=sum(r['phone_call_requests']>0 for r in missing_visible),
        missing_visible_with_phone_after_last_chat=sum(r['phone_view_after_last_chat'] for r in missing_visible),
        missing_visible_seller_types=dict(collections.Counter(r['seller_type'] for r in missing_visible)),
        missing_visible_close_types=dict(collections.Counter(r['close_type'] for r in missing_visible)),
        missing_visible_surveys=dict(collections.Counter(r['survey_answers'] or 'NO_SURVEY' for r in missing_visible)),
        no_chat_with_phone_events=sum(r['phone_events_preclose']>0 for r in no_chat),
        marked_chat_endings=dict(collections.Counter(c['end_kind_full_log'] for c in flagged_chats)),
        marked_chats_with_phone_request=sum(c['phone_call_request']>0 for c in flagged_chats),
        marked_listings_with_phone_request=sum(r['phone_call_requests']>0 for r in listing_review),
        evidence_message_counts=external_totals,
        label_use_warning='The diagnostic mark is assigned using is_deal=1 and cannot be used to predict is_deal or claim a chat-level transaction.')
    # Coverage of all records is descriptive; comparisons use only known listing outcomes.
    coverage=[dict(feature=key,title=EVENT_TITLES[key],chats_with_event=all_event_frequency[key],listings_with_event=sum(r[key] for r in listings)) for key in EVENT_TITLES]
    summary=dict(source=str(args.input),counts=dict(counts),known_listings=len(known),eligible=describe(eligible),
                 feature_associations=stats,exclusive_maximum_stages=stages,multiple_buyers=multi,chat_count_strata=strata,
                 conditional_comparisons=conditional,feature_redundancy=redundancy,
                 timing=timings,timing_bins=timing_bins,timing_by_close_type=timing_close_type,external_review=external_summary,
                 coverage=coverage,templates=PHRASES,
                 limitations=[
                   'These are exploratory associations from 300 known listing outcomes, not held-out performance.',
                   'Messages are evaluated between corrected published_at and closed_at for the main analysis.',
                   'External-continuation review uses the complete supplied chat, including messages after closing.',
                   'An outcome belongs to a listing and cannot identify which buyer completed a transaction.',
                   'A missing final purchase confirmation is not proof of abandonment or external communication.',
                   'A phone view is not proof of a phone call; a call request is not a completed call.',
                   'Rules cover explicit observed formulations and one-character typos, not all semantic variants.',
                   'Ordered paths are within one chat and need not be adjacent messages; interruptions are retained.',
                   'Several hypothesized paths have small samples; Holm corrections include all estimable feature tests.',
                   'Interval estimates give one observation per listing, selecting its latest completed relevant pair.',
                   'Correlation of a time interval is conditional on both required events being observed.',
                 ])
    (args.output/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    save_csv(args.output/'listing_features.csv',listings)
    save_csv(args.output/'chat_features.csv',chat_features)
    save_csv(args.output/'feature_associations.csv',stats)
    save_csv(args.output/'conditional_comparisons.csv',conditional)
    save_csv(args.output/'feature_redundancy.csv',redundancy)
    save_csv(args.output/'timing_observations.csv',timing_rows)
    save_csv(args.output/'flagged_chats.csv',flagged_chats)
    save_csv(args.output/'flagged_listings.csv',listing_review)
    (args.output/'definitions.json').write_text(json.dumps(dict(events=EVENT_TITLES,sequences=SEQ_TITLES,paths=PATH_TITLES,endings=END_TITLES,templates=PHRASES,diagnostic_only='possible_external_continuation_diagnostic_only uses known outcome; never use it as a predictor'),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['templates','feature_associations','coverage','limitations']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
