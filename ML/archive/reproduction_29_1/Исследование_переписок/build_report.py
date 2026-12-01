"""Make a standalone HTML research report from analyze.py outputs."""
import base64
import csv
from datetime import datetime
import html
import json
import os
from pathlib import Path
import runpy
import zipfile
import numpy as np

os.environ.setdefault('MPLCONFIGDIR','/tmp/hackathon-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE=Path(__file__).resolve().parent
S=json.loads((BASE/'results.json').read_text(encoding='utf-8'))
MOD=runpy.run_path(str(BASE/'analyze.py'))
E=html.escape


def pct(x):return '—' if x is None else f'{100*x:.1f}%'.replace('.',',')
def num(x):return '—' if x is None else f'{x:.3f}'.replace('.',',')
def pval(x):return '—' if x is None else ('< 0,0001' if x<.0001 else f'{x:.4f}'.replace('.',','))
def hours(x):return '—' if x is None else f'{x:.1f}'.replace('.',',')
def rate_cell(k,n,rate):return f'<strong>{pct(rate)}</strong> <small>({k} из {n})</small>'


def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+E(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def image(path,alt):
    data=base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{E(alt)}" src="data:image/png;base64,{data}">'


plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,axs=plt.subplots(1,2,figsize=(14,6.2),layout='constrained',gridspec_kw={'width_ratios':[1,1.35]})
stages=[s for s in S['exclusive_maximum_stages'] if s['n']]
labels=['Только интерес','Адрес / намерение / согласование','Сообщение о приезде','Позитивная благодарность']
ax=axs[0];pos=np.arange(len(stages));vals=np.array([s['rate'] for s in stages]);lo=np.array([s['ci95'][0] for s in stages]);hi=np.array([s['ci95'][1] for s in stages])
ax.barh(pos,vals,height=.57,color=['#B5C9D6','#83AAC4','#347FA6','#287C68'],zorder=3)
ax.errorbar(vals,pos,xerr=[vals-lo,hi-vals],fmt='none',ecolor='#213A49',capsize=4,zorder=4)
ax.set_yticks(pos,[f'{label}\n{s["deals"]} сделок из {s["n"]}' for label,s in zip(labels,stages)]);ax.invert_yaxis();ax.set_xlim(0,1.05);ax.set_title('Самый дальний наблюдаемый этап',fontweight='bold',loc='left',pad=20);ax.set_xlabel('Доля сделок')
selected=[('intent','intent_then_arrival','После намерения: приезд'),('intent','intent_then_cancel','После намерения: отмена'),('intent','intent_then_agreement','После намерения: ответ продавца'),('arrival','arrival_then_meeting','После приезда: продавец выходит')]
cc=[next(c for c in S['conditional_comparisons'] if c['base_feature']==b and c['feature']==f) for b,f,_ in selected]
ax=axs[1];pos=np.arange(len(cc))
for offset,key,label,color in [(-.17,'with','С проверяемым продолжением','#2C7C9E'),(.17,'without','Без такого продолжения','#B2BDC8')]:
    vals=np.array([c[f'rate_{key}'] for c in cc]);lo=np.array([c[f'ci95_{key}'][0] for c in cc]);hi=np.array([c[f'ci95_{key}'][1] for c in cc])
    ax.barh(pos+offset,vals,height=.3,color=color,label=label,zorder=3)
    ax.errorbar(vals,pos+offset,xerr=[vals-lo,hi-vals],fmt='none',ecolor='#314957',capsize=3,zorder=4)
ax.set_yticks(pos,[s[2] for s in selected]);ax.invert_yaxis();ax.set_xlim(0,1.05);ax.set_title('Что происходит после договорённости',fontweight='bold',loc='left',pad=40);ax.set_xlabel('Доля сделок в соответствующей подвыборке');ax.text(0,1.015,'Синим: с проверяемым продолжением. Серым: без него.',transform=ax.transAxes,fontsize=9,color='#415B6B')
for ax in axs:
    ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Сценарии переписки и результат сделки',fontweight='bold',fontsize=16)
fig.supxlabel('276 объявлений с чатами и известным исходом. Интервалы — 95% доверительные. Слева группы не пересекаются.',fontsize=9)
fig.savefig(BASE/'journeys.png',dpi=170);plt.close(fig)

ext=S['external_review'];counts=ext['by_chat_explanation'];reason_keys=['another_chat_positive_thanks','another_chat_arrival','own_chat_arrival','no_arrival_or_completion_in_visible_chats']
fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained');pos=np.arange(4);values=[counts.get(k,0) for k in reason_keys]
ax.barh(pos,values,color=['#3C8A76','#6A9CB0','#A6BEC8','#D5A261'],height=.55)
ax.set_yticks(pos,['В другом чате есть позитивная благодарность','В другом чате есть сообщение о приезде','В этом чате есть сообщение о приезде','Ни приезда, ни позитивной благодарности в чатах']);ax.invert_yaxis()
for i,n in enumerate(values):ax.text(n+3,i,str(n),va='center',fontweight='bold')
ax.set_xlim(0,max(values)*1.15);ax.set_xlabel('Количество чатов с диагностической пометкой');ax.set_title(f'{ext["marked_chats"]} отмеченных чатов: что ещё видно в переписках',loc='left',fontweight='bold',pad=20);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
fig.supxlabel('Группы взаимоисключающие и назначены в указанном порядке. Ни одна группа не доказывает переход во внешний канал.',fontsize=9)
fig.savefig(BASE/'external_review.png',dpi=170);plt.close(fig)

sections=[]
sections.append('''<section id="method"><h2>Что и как исследовали</h2>
<p>Сначала искали события и последовательности в переписках всей выгрузки, затем сравнивали исходы только у объявлений с проверенной меткой. Модель не обучалась. Размеченный исход относится к объявлению, а не к конкретному покупателю.</p>
<p>Основной анализ использует сообщения от публикации до закрытия объявления. События отсортированы внутри каждого <code>chat_id</code>; цепочки никогда не склеиваются из разных покупателей. Для повторной проверки гипотезы о внешнем общении прочитан полный предоставленный лог, включая сообщения после закрытия.</p>
<p>Распознавание опирается на явные формулировки, регистр и пунктуация не учитываются, допускается одна опечатка в полной фразе. «Беру» означает намерение; «Переводом можно?» — обсуждение оплаты, а не состоявшуюся оплату. Последняя реплика покупателя может предшествовать ответу продавца.</p>
<p>В исходнике 88 672 чата. У 20 нет подходящей истории до закрытия; в исследовании размеченных объявлений таких исключений нет. После закрытия записано 450 сообщений по всей выгрузке: они сохранены для повторной проверки полных диалогов.</p>
<p>Для долей показаны 95% интервалы Уилсона. Для бинарных признаков рассчитаны корреляция φ и точный критерий Фишера. Поправка Холма сделана отдельно для всех проверяемых признаков, условных сравнений и временных интервалов. Это исследование гипотез, а не независимая оценка будущего качества.</p></section>''')

stage_rows=[[E(s['title']),str(s['n']),str(s['deals']),pct(s['rate'])] for s in S['exclusive_maximum_stages']]
sections.append('<section id="journey"><h2>1. Путь от интереса к покупке</h2><p>У каждого объявления выбрали самый дальний наблюдаемый этап среди всех его чатов. Группы ниже не пересекаются; позитивная благодарность может встретиться без письменного сообщения о приезде.</p>'+table(['Самый дальний этап','Объявлений','Сделок','Доля сделок'],stage_rows)+image(BASE/'journeys.png','Этапы переписки и условные сравнения')+'</section>')

key_names=['intent','seller_address','time_proposal','departure','arrival','seller_meeting','positive_thanks','payment_intent']
feature_map={s['feature']:s for s in S['feature_associations']}
rows=[]
for name in key_names:
    s=feature_map[name];rows.append([E(s['title']),rate_cell(s['deals_with'],s['n_with'],s['rate_with']),rate_cell(s['deals_without'],s['n_without'],s['rate_without']),num(s['phi']),pval(s.get('holm_p'))])
sections.append('<section><h3>Отдельные события</h3>'+table(['Признак','С признаком','Без признака','Корреляция φ','p после поправки'],rows)+'<p>У выезда и приезда корреляция между самими признаками около 0,990: на уровне объявлений они почти повторяют друг друга. Поэтому высокие доли по ним не являются двумя независимыми подтверждениями покупки.</p></section>')

rows=[]
for s in S['conditional_comparisons']:
    rows.append([E(MOD['EVENT_TITLES'].get(s['base_feature'],s['base_feature']))+'<small>База: '+str(s['base_n'])+' объявлений</small>',E(s['title']),rate_cell(s['deals_with'],s['n_with'],s['rate_with']),rate_cell(s['deals_without'],s['n_without'],s['rate_without']),pval(s.get('holm_p'))])
sections.append('<section><h3>Какие продолжения добавляют информацию</h3>'+table(['Исходная группа','Проверяемое продолжение в том же чате','Есть продолжение','Нет продолжения','p после поправки'],rows)+'<div class="finding">После намерения купить приезд связан с долей сделок 88,3% против 48,7%. Последующая отмена — с 25,0% против 76,9%. Простое подтверждение продавца после намерения покупателя не дало убедительной дополнительной связи.</div><p>Цепочки означают порядок событий в одном чате, но сообщения не обязательно соседние. Другие покупатели этого объявления также могут завершить покупку.</p></section>')

rows=[]
for name in MOD['PATHS']:
    s=feature_map[name];rows.append([E(s['title']),rate_cell(s['deals_with'],s['n_with'],s['rate_with']),pct(s['rate_without']),pval(s.get('holm_p'))])
sections.append('<section><h3>Полные последовательности</h3>'+table(['Последовательность в одном чате','Сделки при наличии','Доля без последовательности','p после поправки'],rows)+'</section>')

sections.append('''<section id="cancel"><h2>2. Отмены, переносы и несостоявшиеся встречи</h2>
<p><strong>Намерение купить → отмена:</strong> 7 сделок из 28 объявлений. Среди объявлений с намерением купить, но без такой последовательности — 83 из 108. После явно выраженного намерения отмена гораздо информативнее, чем отдельное слово отказа среди всех объявлений.</p>
<p><strong>Перенос встречи:</strong> 7 объявлений, все с подтверждённой сделкой. В трёх чатах после переноса явно записан приезд, в остальных четырёх дальнейший выезд или приезд письменно не зафиксирован. Небольшая выборка не позволяет обещать 100% сделок при переносе.</p>
<p><strong>Приезд → отказ:</strong> найдены два объявления без сделки, где покупатель приехал, а затем написал «Всё-таки не возьму, извините». Поэтому приезд следует проверять вместе с более поздними репликами.</p>
<p><strong>Опоздание:</strong> это отдельный сигнал организации встречи; его нельзя автоматически относить к отменам. Найденные примеры и малые подвыборки сохранены в каталоге.</p></section>''')

rows=[[E(r['group']),str(r['n']),str(r['deals']),pct(r['rate'])] for r in S['multiple_buyers']]
strata=[[E(r['chat_count_group']),'Есть' if r['has_negative_ending'] else 'Нет',str(r['n']),str(r['deals']),pct(r['rate'])] for r in S['chat_count_strata']]
sections.append('<section id="buyers"><h2>3. Несколько покупателей одного объявления</h2>'+table(['Сценарий','Объявлений','Сделок','Доля сделок'],rows)+'<p>Если отказ происходит раньше приезда другого покупателя, получаем 21 сделку из 25 объявлений (84,0%). Это согласуется со сценарием замены покупателя, но по метке объявления нельзя установить личность покупателя, совершившего сделку.</p><h3>Проверка с учётом количества чатов</h3>'+table(['Количество чатов','Есть отказ в конце хотя бы одного чата','Объявлений','Сделок','Доля'],strata)+'<p>Чем больше чатов, тем больше возможностей встретить хотя бы один отказ. Поэтому сравнение самого факта отказа без количества диалогов может вводить в заблуждение. Доли в узких группах имеют большую неопределённость.</p></section>')

rows=[]
for t in S['timing']:
    rows.append([E(t['title']),str(t['n']),f'{hours(t["1"]["median_hours"])} <small>n={t["1"]["n"]}</small>',f'{hours(t["0"]["median_hours"])} <small>n={t["0"]["n"]}</small>',num(t['spearman_r']),pval(t.get('holm_p'))])
time_strata=[[E(MOD['TIMING_TITLES'][r['timing']]),E(r['close_type']),'Да' if r['is_deal'] else 'Нет',str(r['n']),hours(r['median_hours'])] for r in S['timing_by_close_type']]
sections.append('<section id="time"><h2>4. Время между этапами</h2><p>Одна строка наблюдения на объявление для каждого интервала: при нескольких подходящих чатах выбрана самая поздняя завершённая пара событий. Медианы ниже указаны в часах. Они условны: оба события должны быть видны в переписке.</p>'+table(['Интервал','Объявлений','Медиана: сделка','Медиана: нет сделки','Корреляция Спирмена','p после поправки'],rows)+'<p>После приезда покупателя объявления со сделкой закрывались с медианой 30,4 часа, без сделки — 450,0 часа. Но после поправки на все изученные интервалы связь остаётся предварительной. Срок закрытия сильно зависит от того, снял ли продавец объявление сам или оно истекло.</p>'+table(['Интервал','Способ закрытия','Сделка','Объявлений','Медиана, часов'],time_strata)+'<div class="finding">Среди истёкших объявлений медиана «приезд → закрытие» составляет 586,1 часа при сделке и 499,0 часа без неё. Поэтому универсальное правило «быстро закрыли — значит продали» применять нельзя.</div><p>После приезда и закрытия в течение 24 часов сделка была у 25 из 25 объявлений. При интервале от суток — у 30 из 37. Это исследовательская группировка, не готовый надёжный порог; её нельзя оценивать как независимую проверку на тех же примерах.</p></section>')

ext_rows=[['Широкая пометка: чаты',str(ext['marked_chats'])],['Объявления с широкой пометкой',str(ext['marked_listings'])],['Приоритет: есть чаты, но нигде нет приезда / позитивной благодарности',str(ext['flagged_listings_without_arrival_or_positive_thanks'])],['Из приоритетной группы: есть открытие телефона в событиях',str(ext['missing_visible_with_phone_events'])],['Из приоритетной группы: открытие телефона после последнего сообщения до закрытия',str(ext['missing_visible_with_phone_after_last_chat'])],['Из приоритетной группы: есть просьба позвонить',str(ext['missing_visible_with_phone_request'])],['Подтверждённые сделки вообще без переписки',str(ext['known_deals_without_chat'])]]
sections.append('''<section id="external"><h2>5. Пометки о возможном ненаблюдаемом продолжении</h2>
<p>По запросу отмечены чаты подтверждённых сделок, если полный диалог заканчивается отказом / нейтральным уходом или не содержит явного завершения. Последний вопрос, предложение или переданная информация без дальнейшего подтверждения названы «нет явного завершения», а не доказанным обрывом.</p>
<div class="warning"><strong>Пометка — диагностическая гипотеза.</strong> Она использует известный исход сделки и не может быть признаком для предсказания того же исхода. Метка сделки относится к объявлению: покупка могла состояться с другим покупателем, при личной встрече без финального сообщения или после телефонного контакта. Сам факт ухода в Telegram не установлен.</div>'''+table(['Показатель','Количество'],ext_rows)+image(BASE/'external_review.png','Разбор диагностических пометок')+'<p>Из 49 приоритетных объявлений 40 сняты продавцом, 9 истекли; 43 размещены частными продавцами, 6 — бизнесом. В 26 нет ответа на опрос, в 16 указан ответ «Продал на Авито», в 4 — «Продал в другом месте», в 3 — «Другая причина». Это описания группы, а не доказательства причины пропавшего продолжения.</p></section>')

evidence=ext['evidence_message_counts']
external_rows=[['Название внешнего мессенджера / почты',str(evidence['channel_mention'])],['Ссылка, @ник, email или переданный телефон',str(evidence['contact_or_link'])],['Просьба позвонить',str(evidence['phone_call_request'])],['Сообщение об уже состоявшемся звонке',str(evidence['phone_call_claim'])],['Другие формулировки о переходе / контакте',str(evidence['vague_communication'])]]
flagged=list(csv.DictReader((BASE/'flagged_chats.csv').open(encoding='utf-8-sig',newline='')))
calls=[]
for r in flagged:
    if int(r['phone_call_request']):
        snippets=[e['text'] for e in json.loads(r['external_evidence_json']) if e['phone_call_request']]
        calls.append([E(r['listing_id']),E(r['chat_id']),E(r['explanation_ru']),E(' | '.join(snippets))])
sections.append('<section><h3>Повторная проверка предложения или факта перехода</h3><p>Во всех сообщениях отмеченных чатов повторно проверены названия и сокращения каналов, ссылки, контакты, предложения связаться и сообщения об уже совершённом действии. Проверка включает сообщения после закрытия объявления.</p>'+table(['Вид свидетельства','Найдено сообщений'],external_rows)+table(['Объявление','Чат','Что ещё видно','Фраза'],calls)+'<p>Все шесть просьб позвонить имеют вид «позвоните, как подъедете». В четырёх из этих чатов записан приезд, в двух — нет. Телефонный разговор мог быть через инструменты Авито; эти фразы не доказывают ни состоявшийся звонок, ни внешний мессенджер.</p><p>В 30 из 49 приоритетных объявлений есть событие открытия телефона, в 12 оно произошло после последнего сообщения до закрытия. Событие относится к объявлению, и его нельзя приписать конкретному собеседнику из чата. У четырёх сделок без переписки также есть открытия телефона. Это совместимо с телефонным сценарием, но не устанавливает его.</p><div class="finding">Ни предложения перейти в конкретный внешний мессенджер, ни подтверждения такого перехода в отмеченных чатах не обнаружено. Гипотеза о ненаблюдаемом продолжении остаётся возможной; превратить её в установленный факт по этой выгрузке нельзя.</div></section>')

case_defs=[('133335','646660','Договорённость закончилась отменой','Покупатель просит отложить товар, получает место и время, затем отменяет приезд. Проверенная метка объявления — нет сделки.'),
 ('118976','572495','Покупатель приехал и отказался','После приезда и ответа «Спускаюсь» покупатель пишет «Всё-таки не возьму». Приезд не равен продаже.'),
 ('121691','591632','Перенос не стал окончательной отменой','Покупатель просит перенести встречу, согласует новое время, затем сообщает о приезде. Метка объявления — сделка.'),
 ('112574','541638','Возможный телефонный сценарий','Есть просьба позвонить, обсуждение встречи и способа оплаты; сообщения о приезде нет. Сделка подтверждена, но факта звонка в чате нет.'),
 ('109534','529031','Диалог остановился на согласовании встречи','Есть «Беру», адрес и просьба позвонить, затем предложение времени. Переход в мессенджер не назван.'),
 ('128623',None,'Отказ в видимом чате при подтверждённой сделке','Покупатель сообщил, что купил в другом месте. Это не позволяет установить, кто в итоге купил по объявлению; есть открытие телефона.'),
 ('148166','713832','Отказ одного из нескольких покупателей','У объявления несколько чатов. Отказ этого собеседника не отменяет приезд, записанный в другом диалоге.'),
 ('125766','597372','Позитивное завершение после приезда','Сообщение о приезде и ответ продавца сопровождаются позитивной благодарностью. Это сильный наблюдаемый сценарий, но метка по-прежнему относится к объявлению.')]
ids={r[0] for r in case_defs};source_cases={}
with Path(S['source']).open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        if r['listing_id'] in ids:source_cases[r['listing_id']]=r
gallery=[]
for lid,cid,title,description in case_defs:
    r=source_cases[lid];msgs=json.loads(r['messages_json'])
    if cid is None:cid=msgs[0]['chat_id'] if msgs else ''
    ms=sorted([m for m in msgs if m['chat_id']==cid],key=lambda m:m['sent_at'])
    parts=[]
    for m in ms:
        events=MOD['message_events'](m);chips=''.join('<span class="chip">'+E(MOD['EVENT_TITLES'][ev])+'</span>' for ev in sorted(events))
        after=datetime.fromisoformat(m['sent_at'])>datetime.fromisoformat(r['closed_at'])
        parts.append('<div class="message '+('buyer' if m['author']=='buyer' else 'seller')+'"><small>'+('Покупатель' if m['author']=='buyer' else 'Продавец')+' · '+E(m['sent_at'])+(' · после закрытия' if after else '')+'</small><p>'+E(m['text'])+'</p>'+chips+'</div>')
    gallery.append('<details class="case"><summary>'+E(title)+f' · объявление {E(lid)}, чат {E(cid)} · сделка: '+('да' if r['is_deal']=='1' else 'нет')+'</summary><p>'+E(description)+'</p>'+''.join(parts)+'</details>')
sections.append('<section id="examples"><h2>6. Проверенные примеры и контрпримеры</h2><p>Раскройте пример, чтобы прочитать сообщения с авторами, временем и найденными событиями. Орфография сохранена.</p>'+''.join(gallery)+'</section>')

all_stats_rows=[]
for s in S['feature_associations']:
    all_stats_rows.append([E(s['feature']),E(s['title']),rate_cell(s['deals_with'],s['n_with'],s['rate_with']),pct(s['rate_without']),num(s['phi']),pval(s['fisher_p']),pval(s.get('holm_p'))])
sections.append('<section id="catalog"><h2>7. Каталог и файлы</h2><details><summary>Все исследованные признаки и последовательности</summary>'+table(['Код','Описание','С признаком','Без признака','φ','Исходное p','p с поправкой'],all_stats_rows)+'</details><ul><li><a href="listing_features.csv">Признаки всех объявлений</a>: наблюдаемые события и последовательности; известный исход заполнен только у 300.</li><li><a href="chat_features.csv">Признаки чатов до закрытия</a>: события, окончания и диагностическая пометка.</li><li><a href="flagged_listings.csv">Объявления с пометкой</a>: приоритет, события телефона, ответы опроса и ограничения интерпретации.</li><li><a href="flagged_chats.csv">Чаты с пометкой</a>: объяснение на русском, полный лог и результаты поиска внешнего канала.</li><li><a href="feature_associations.csv">Все сравнения признаков</a>, <a href="conditional_comparisons.csv">условные сравнения</a>, <a href="timing_observations.csv">временные интервалы</a>.</li><li><a href="definitions.json">Определения и формулировки</a>; <a href="analyze.py">воспроизводимый расчёт</a> и <a href="build_report.py">сборка отчёта</a>.</li></ul><p>Для неизвестных исходов диагностическая пометка не назначается: пустая ячейка означает «не оценено», а не отсутствие внешнего общения.</p></section>')

sections.append('<section><h2>Практический результат исследования</h2><p><strong>Сохранять как кандидаты:</strong> порядок намерения, адреса, выезда, приезда, реакции продавца, отмены после договорённости и позитивной благодарности. При отказе важны другие покупатели того же объявления.</p><p><strong>Не превращать в автоматический вывод:</strong> перенос встречи, отдельное «спасибо», молчание после согласования, открытие телефона и широкую диагностическую пометку. Выезд и приезд почти дублируют друг друга. Время до закрытия нужно изучать отдельно по способу закрытия.</p><p><strong>Что остаётся неизвестным:</strong> личность фактического покупателя, содержание телефонных разговоров и внешних переписок. Проверенная метка объявления не раскрывает эти детали.</p></section>')

css='''body{margin:0;background:#f3f5f7;color:#20323f;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1180px;margin:auto;padding:38px 24px 80px}header{padding:28px 32px;background:#173f56;color:#fff;border-radius:18px}h1{font-size:32px;line-height:1.2;margin:0 0 14px}h2{font-size:25px;margin:0 0 16px;color:#173f56}h3{font-size:20px;color:#24536b}header p{color:#dce9ef}section{background:white;border-radius:15px;padding:28px 30px;margin:22px 0}nav{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}a{color:#17688e}nav a{background:white;padding:8px 12px;border-radius:8px;text-decoration:none}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th{text-align:left;background:#eaf0f4;color:#244b61}th,td{padding:11px 12px;border-bottom:1px solid #dde5ea;vertical-align:top}small{display:block;color:#647685;font-size:12px}td small{white-space:nowrap}img{width:100%;height:auto;margin:20px 0}code{background:#eef3f6;padding:2px 5px;border-radius:4px}.finding{border-left:4px solid #288171;background:#edf7f4;padding:17px 20px;margin:20px 0}.warning{border-left:4px solid #c79a44;background:#fff7e8;padding:17px 20px;margin:20px 0}details{margin:15px 0}summary{cursor:pointer;font-weight:600;color:#24536b;padding:10px 0}.case{border:1px solid #dce5ea;border-radius:10px;padding:12px 18px}.message{padding:12px 16px;background:#f3f6f9;border-radius:10px;margin:10px 0}.message.buyer{margin-right:9%;background:#eef4f9}.message.seller{margin-left:9%;background:#eef6f2}.message p{margin:5px 0}.chip{font-size:11px;display:inline-block;margin:3px 5px 0 0;padding:2px 7px;background:#dce8ed;border-radius:8px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.metric{background:white;border-radius:12px;padding:18px}.metric strong{display:block;font-size:28px;color:#235a72}.metric span{font-size:13px;color:#667b89}@media(max-width:800px){main{padding:16px 10px}section{padding:22px 15px}.metrics{grid-template-columns:repeat(2,1fr)}h1{font-size:26px}header{padding:24px 20px}}@media print{body{background:#fff}main{padding:0}section{border:1px solid #ddd;break-inside:avoid}nav{display:none}.case{break-inside:avoid}summary{color:#000}}'''
metrics=f'''<div class="metrics"><div class="metric"><strong>{S['counts']['listings']:,}</strong><span>объявлений исследовано</span></div><div class="metric"><strong>{S['counts']['source_messages']:,}</strong><span>сообщений просмотрено правилами</span></div><div class="metric"><strong>{S['eligible']['n']}</strong><span>объявлений с чатами и известным исходом</span></div><div class="metric"><strong>{ext['flagged_listings_without_arrival_or_positive_thanks']}</strong><span>приоритетных сделок без приезда / позитивной благодарности в чатах</span></div></div>'''
doc='<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Переписки и признаки сделки — исследование</title><style>'+css+'</style></head><body><main><header><h1>Переписки и признаки сделки</h1><p>Исследование сценариев, отмен, нескольких покупателей, времени между этапами и гипотез о ненаблюдаемом продолжении. 24 ноября 2026.</p><p>Источник: '+E(S['source'])+'</p></header>'+metrics+'<nav>'+''.join('<a href="#'+key+'">'+title+'</a>' for key,title in [('method','Метод'),('journey','Сценарии'),('cancel','Отмены'),('buyers','Другие покупатели'),('time','Время'),('external','Внешний канал'),('examples','Примеры'),('catalog','Файлы')])+'</nav>'+''.join(sections)+'</main></body></html>'
(BASE/'report.html').write_text(doc,encoding='utf-8')
with zipfile.ZipFile(BASE/'research_bundle.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(BASE.iterdir()):
        if path.is_file() and path.suffix in {'.py','.json','.csv','.html','.png'}:archive.write(path,arcname=path.name)
print(json.dumps(dict(report=str(BASE/'report.html'),bundle=str(BASE/'research_bundle.zip'),figures=['journeys.png','external_review.png']),ensure_ascii=False))
