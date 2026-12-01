"""Признаки объявления из очищенных сообщений до закрытия. Разметка не используется."""

import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
from math import cos, isfinite, sin, tau
from statistics import mean, median
from typing import NamedTuple

import polars as pl


BUYER = {
    "intent": ("беру", "забираю", "хорошо договорились", "отложите для меня",
               "отложите для меня пожалуйста"),
    "arrival": ("подъехал", "подъехал у подъезда", "я на месте"),
    "thanks": ("спасибо все отлично", "все супер спасибо"),
    "cancel": ("не смогу приехать извините", "извините передумал",
               "извините планы поменялись не приеду", "все таки не возьму извините"),
    "negative": ("подумаю спасибо", "дорого спасибо", "уже купил в другом месте"),
    "reschedule": ("планы поменялись давайте в другой день", "не получается приехать можно перенести",
                   "извините не смогу в это время давайте перенесем"),
}
SELLER = {
    "sold": ("продано", "уже продано", "извините уже продал"),
    "available": ("да продаю", "да еще продаю", "да актуально", "актуально",
                  "да можно посмотреть"),
    "meeting": ("выхожу", "спускаюсь", "сейчас выйду"),
}
TOPICS = {
    "has_any_torg_mention": r"\b(?:торг|уступ|скидк|цен[аыуе])",
    "has_avito_delivery_mention": r"\bавито\s+доставк",
    "has_pickup_mention": r"\bсамовывоз",
    "has_document_mention": r"\b(?:чек|коробк|документ|гаранти)",
    "meeting_coordination_detected": r"\b(?:во сколько|адрес|подъеду|удобно|метро)\b",
}
TOPICS = {name: re.compile(pattern) for name, pattern in TOPICS.items()}
POLITENESS = re.compile(r"\b(?:спасибо|пожалуйста|добрый день|здравствуйте)\b")
DEFECT = re.compile(r"\b(?:дефект|царапин|работает|сломан|состоян)")
ADDRESS = re.compile(r"\b(?:ул\.?\s|улица\b|метро\b|подъезд\b)")
OTHER_SELLER = ("reply", "sold", "address", "available")


def phrase_index(groups, allow_swaps=False):
    index = {}
    for kind, phrases in groups.items():
        for phrase in phrases:
            key = phrase.replace(" ", "")
            index[key] = kind
            if allow_swaps and len(key) >= 7:
                for i in range(len(key) - 1):
                    swapped = key[:i] + key[i:i + 2][::-1] + key[i + 2:]
                    if index.setdefault(swapped, kind) != kind:
                        raise ValueError(f"Неоднозначный шаблон: {swapped}")
    return index


BUYER_INDEX = phrase_index(BUYER, allow_swaps=True)
SELLER_INDEX = phrase_index(SELLER)
CHAT_SUFFIX = re.compile(r"(?:\){1,2}|[🙂👍🙏])\Z")
DAY = r"(?:сегодня|завтра|послезавтра)"
CLOCK = r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?"
WHEN = rf"{DAY}(?: в {CLOCK})?"
BUY_ACTION = r"(?:беру|забираю|заберу|куплю|возьму)"
DATED_PURCHASE = re.compile(rf"(?:я )?(?:{BUY_ACTION} {WHEN}|{WHEN} (?:я )?{BUY_ACTION})")
PAYMENT_PROMISES = phrase_index({"intent": tuple(
    f"оплачу {method} {occasion}"
    for method in ("переводом", "наличными", "картой")
    for occasion in ("при встрече", "при получении")
)}, allow_swaps=True)
PICKUP_QUESTION = re.compile(r"(?:вы )?(?:забирать будете|будете забирать|заберете|берете)")
PICKUP_TIME = phrase_index({"pickup": ("во сколько удобно забрать", "во сколько можно забрать",
                                       "когда можно забрать")}, allow_swaps=True)
OFFERED_TIME = re.compile(rf"(?:можно|давайте) {DAY} в {CLOCK}")
AGREEMENT = re.compile(rf"да(?:,? {WHEN})?")
DEPARTURE = re.compile(r"(?:выезжаю|еду)(?:,? буду через \d{1,3} минут[уы]?)?")


class Reply(NamedTuple):
    time: datetime
    author: str
    text: str
    signal: str


def parse_reply(row):
    text = " ".join((row["text"] or "").lower().replace("ё", "е").split())
    author = row["author"]
    # Окончание убираем только из копии для словаря. Вопрос проверяем по полной реплике.
    phrase = CHAT_SUFFIX.sub("", text)
    key = re.sub(r"[\s.,!?…:;—–-]+", "", phrase)
    signal = ""
    if author == "buyer":
        signal = BUYER_INDEX.get(key, "")
        if "?" in text and signal != "reschedule":
            signal = ""
        elif not signal and (key in PAYMENT_PROMISES or DATED_PURCHASE.fullmatch(phrase.strip(" .,!…"))):
            signal = "intent"
    elif author == "seller" and "?" not in text:
        signal = SELLER_INDEX.get(key, "")
        if not signal and ADDRESS.search(text):
            signal = "address"
    return Reply(datetime.fromisoformat(row["sent_at"].strip()), author, text, signal)


def resolve_purchase_context(chat):
    """Связать ответ покупателя с непосредственно предшествующими репликами его чата."""
    phrases = [CHAT_SUFFIX.sub("", r.text).strip(" .,!?…") for r in chat]
    result = list(chat)
    for i, buyer in enumerate(chat):
        if i == 0 or buyer.author != "buyer" or buyer.signal or "?" in buyer.text:
            continue
        seller = chat[i - 1]
        if seller.author != "seller":
            continue
        answer, prompt = phrases[i], phrases[i - 1]
        confirmed_purchase = ("?" in seller.text and PICKUP_QUESTION.fullmatch(prompt)
                              and AGREEMENT.fullmatch(answer))
        if confirmed_purchase:
            result[i] = buyer._replace(signal="intent")
        elif (i >= 2 and chat[i - 2].author == "buyer" and OFFERED_TIME.fullmatch(prompt)
              and DEPARTURE.fullmatch(answer)
              and phrases[i - 2].replace(" ", "") in PICKUP_TIME):
            result[i] = buyer._replace(signal="intent")
    return result


def response_features(chats):
    gaps = []
    answered_in_hour = 0
    longest = {"buyer": 0, "seller": 0}
    for chat in chats:
        next_seller = None
        for reply in reversed(chat):
            if reply.author == "seller":
                next_seller = reply.time
            elif reply.author == "buyer" and next_seller is not None:
                answered_in_hour += (next_seller - reply.time).total_seconds() <= 3600
        for author, run in groupby(chat, key=lambda r: r.author):
            if author in longest:
                longest[author] = max(longest[author], sum(1 for _ in run))
        for first, second in zip(chat, chat[1:]):
            if {first.author, second.author} == {"buyer", "seller"}:
                gaps.append((second.time - first.time).total_seconds())
    buyers = sum(r.author == "buyer" for chat in chats for r in chat)
    return {
        "max_consecutive_buyer_msgs": longest["buyer"],
        "max_consecutive_seller_msgs": longest["seller"],
        "seller_response_rate_1h": answered_in_hour / buyers if buyers else None,
        "min_response_time_sec": min(gaps, default=None),
        "median_response_time_sec": median(gaps) if gaps else None,
        "avg_response_time_sec": mean(gaps) if gaps else None,
    }


def sequence_features(chats, closed):
    intent_times = []
    arrival_times = []
    first_arrival_by_chat = {}
    sales = []
    available = []
    replies = []
    cancellations = []
    arrived_then_thanked = False
    intended_then_cancelled = False
    arrived_then_cancelled = False
    reschedule = False
    negative_endings = buyer_chats = 0
    for number, chat in enumerate(chats):
        intent_seen = arrival_seen = False
        last_buyer = None
        for reply in chat:
            signal = reply.signal
            if reply.author == "buyer":
                last_buyer = signal
                if signal == "intent":
                    intent_times.append(reply.time)
                    intent_seen = True
                elif signal == "arrival":
                    arrival_times.append(reply.time)
                    first_arrival_by_chat.setdefault(number, reply.time)
                    arrival_seen = True
                elif signal == "cancel":
                    cancellations.append(reply.time)
                    intended_then_cancelled |= intent_seen
                    arrived_then_cancelled |= arrival_seen
                elif signal == "reschedule":
                    reschedule = True
                elif signal == "thanks":
                    arrived_then_thanked |= arrival_seen
            elif reply.author == "seller" and reply.text:
                replies.append((number, reply))
                if signal == "sold":
                    sales.append(reply.time)
                elif signal == "available":
                    available.append(reply.time)
        if last_buyer is not None:
            buyer_chats += 1
            negative_endings += last_buyer in {"negative", "cancel"}

    other = dict.fromkeys(OTHER_SELLER, 0)
    # Для любого другого чата хватает двух самых ранних приездов из разных чатов.
    earliest = sorted(first_arrival_by_chat.items(), key=lambda item: item[1])[:2]
    for number, reply in replies:
        if any(n != number and t < reply.time for n, t in earliest):
            other["reply"] = 1
            if reply.signal in other:
                other[reply.signal] = 1
    return {
        "buyer_purchase_intent": int(bool(intent_times)),
        "buyer_arrival": int(bool(arrival_times)),
        "intent_then_cancel": int(intended_then_cancelled),
        "arrival_then_cancel": int(arrived_then_cancelled),
        "reschedule": int(reschedule),
        "arrival_then_positive_thanks": int(arrived_then_thanked),
        "cancellation_detected": int(bool(cancellations)),
        "negative_ending_share": negative_endings / buyer_chats if buyer_chats else None,
        "hours_from_last_intent_to_close": (closed - max(intent_times)).total_seconds() / 3600 if intent_times else None,
        "hours_from_last_arrival_to_close": (closed - max(arrival_times)).total_seconds() / 3600 if arrival_times else None,
        "sold_then_available": int(bool(sales and available and min(sales) < max(available))),
        **{f"arrival_then_other_{name}": value for name, value in other.items()},
    }


def valid_price(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) and number > 1 else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator and numerator is not None else None


def listing_features(row, chats, period, users):
    published, closed = period if period else (None, None)
    chats = [resolve_purchase_context(chat) for chat in chats]
    replies = [r for chat in chats for r in chat]
    n = len(replies)
    roles = Counter(r.author for r in replies)
    last = max((r.time for r in replies), default=None)
    hours = (closed - last).total_seconds() / 3600 if last else None
    angle = tau * (closed.hour * 60 + closed.minute) / 1440 if closed else None
    days = (closed - published).total_seconds() / 86400 if closed else 0
    price = valid_price(row["price"]) if not row["price_flag"] else None
    current = valid_price(row["current_price"])
    tails = {r.signal for chat in chats for r in chat[-3:]}
    window_features = {
        "closing_hour_sin": sin(angle) if angle is not None else None,
        "closing_hour_cos": cos(angle) if angle is not None else None,
        "total_messages": n, "buyer_messages": roles["buyer"], "seller_messages": roles["seller"],
        "buyer_msg_ratio": roles["buyer"] / n if n else None,
        "num_chats": len(chats), "is_single_chat": int(len(chats) == 1),
        "max_chat_messages": max(map(len, chats), default=0),
        "hours_from_last_msg_to_close": hours,
        "closed_within_24h_of_last_msg": int(hours <= 24) if hours is not None else None,
        "time_to_first_response_h": (min(r.time for r in replies) - published).total_seconds() / 3600 if n else None,
        "night_message_ratio": sum(r.time.hour >= 23 or r.time.hour < 6 for r in replies) / n if n else None,
        "messages_per_day": n / days if days > 0 else None,
        "unique_phone_view_users": len(users.get("phone_view", ())),
        "unique_favorite_users": len(users.get("favorite", ())),
        "last_msg_has_deal_kw": int(bool(tails & {"arrival", "intent", "thanks", "meeting"})),
        "last_msg_has_no_deal_kw": int(bool(tails & {"negative", "cancel"})),
        "has_question_from_buyer": int(any(r.author == "buyer" and "?" in r.text and len(r.text) > 15 for r in replies)),
        "politeness_score": sum(bool(POLITENESS.search(r.text)) for r in replies) / n if n else None,
        "defect_discussion_ratio": sum(bool(DEFECT.search(r.text)) for r in replies) / n if n else None,
        **{name: int(any(pattern.search(r.text) for r in replies)) for name, pattern in TOPICS.items()},
        **response_features(chats),
        **sequence_features(chats, closed),
    }
    if period is None:
        window_features = dict.fromkeys(window_features)
    return {
        "listing_id": row["listing_id"],
        **window_features,
        "messages_per_chat": ratio(row["messages_total"], row["chats_total"]),
        "chat_to_view_ratio": ratio(row["chats_total"], row["views_total"]),
        "favorites_per_view": ratio(row["favorites_total"], row["views_total"]),
        "phone_views_per_view": ratio(row["phone_views_total"], row["views_total"]),
        "price_deviation_from_current": abs(current - price) / price if price and current else None,
        "price_was_reduced": int(current < price) if price and current else None,
    }


def build_dialogue_features(listings, messages, events_path):
    periods = {}
    for row in listings:
        if not row["dates_swapped"]:
            periods[row["listing_id"]] = tuple(datetime.fromisoformat(row[key].strip())
                                              for key in ("published_at", "closed_at"))
    chats = defaultdict(lambda: defaultdict(list))
    for row in messages:
        if row.get("listing_period") is None and row["listing_id"] in periods:
            chats[row["listing_id"]][row["chat_number"]].append(parse_reply(row))

    users = defaultdict(lambda: defaultdict(set))
    with events_path.open(encoding="utf-8-sig", newline="") as source:
        for event in csv.DictReader(source):
            kind, user = event["event_type"], event["user_id"]
            period = periods.get(event["listing_id"])
            if kind not in {"phone_view", "favorite"} or not user or not period:
                continue
            try:
                when = datetime.fromisoformat(event["event_time"].strip())
                in_window = period[0] <= when <= period[1]
            except (ValueError, TypeError):
                continue
            if in_window:
                users[event["listing_id"]][kind].add(user)
    rows = []
    for listing in listings:
        key = listing["listing_id"]
        rows.append(listing_features(listing, list(chats[key].values()), periods.get(key), users[key]))
    return pl.DataFrame(rows, infer_schema_length=None)
