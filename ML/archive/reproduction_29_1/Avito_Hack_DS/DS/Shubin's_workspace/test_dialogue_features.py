import unittest
from datetime import datetime, timedelta

from dialogue_features import listing_features, parse_reply


START = datetime(2026, 11, 1, 12)
PERIOD = (START, START + timedelta(hours=1))
LISTING = {
    "listing_id": "42", "price": "100", "current_price": "80", "price_flag": "",
    "views_total": 10, "chats_total": 2, "messages_total": 6, "favorites_total": 1,
    "phone_views_total": 0,
}


def reply(minutes, author, text):
    when = START + timedelta(minutes=minutes)
    return parse_reply({"sent_at": when.isoformat(), "author": author, "text": text})


class DialogueFeaturesTest(unittest.TestCase):
    def test_purchase_action_with_time_or_payment(self):
        for text in ("Забираю завтра", "Завтра я заберу", "Куплю сегодня в 18:30 👍",
                     "Оплачу переводом при встрече", "Оплачу пеерводом при встрече"):
            with self.subTest(text=text):
                self.assertEqual(reply(0, "buyer", text).signal, "intent")
        for text in ("Я не заберу завтра", "Заберу завтра, если уступите", "Куплю сегодня?",
                     "Оплачу переводом при встрече?", "Можно оплатить переводом при встрече?",
                     "Не оплачу переводом при встрече", "Завтра заберу документы"):
            with self.subTest(text=text):
                self.assertEqual(reply(0, "buyer", text).signal, "")
        self.assertEqual(reply(0, "seller", "Забираю завтра").signal, "")

    def test_confirmation_applies_to_the_question_in_its_chat(self):
        question = reply(1, "seller", "Забирать будете?")
        yes = reply(2, "buyer", "Да, завтра 🙂")
        cancel = reply(3, "buyer", "Извините, передумал")
        row = listing_features(LISTING, [[question, yes, cancel]], PERIOD, {})
        self.assertEqual(row["buyer_purchase_intent"], 1)
        self.assertEqual(row["intent_then_cancel"], 1)
        self.assertAlmostEqual(row["hours_from_last_intent_to_close"], 58 / 60)
        for chats in ([[question], [yes]], [[question, reply(2, "seller", ""), yes]],
                      [[reply(1, "seller", "Фото прислать?"), yes]],
                      [[question, reply(2, "buyer", "Да, если уступите")]],
                      [[question, reply(2, "buyer", "Да, завтра?")]]):
            with self.subTest(chats=chats):
                self.assertEqual(listing_features(LISTING, chats, PERIOD, {})["buyer_purchase_intent"], 0)

    def test_departure_requires_a_pickup_discussion(self):
        pickup = reply(0, "buyer", "Во сколько удобно забрать?")
        slot = reply(1, "seller", "Давайте завтра в 19:00")
        departure = reply(2, "buyer", "Еду, буду через 10 минут")
        row = listing_features(LISTING, [[pickup, slot, departure]], PERIOD, {})
        self.assertEqual(row["buyer_purchase_intent"], 1)
        self.assertEqual(row["buyer_arrival"], 0)
        for chats in ([[pickup, slot]], [[slot, departure]], [[pickup], [slot, departure]],
                      [[reply(0, "buyer", "Можно посмотреть?"), slot, departure]],
                      [[pickup, slot, reply(2, "buyer", "Куда подъехать?")]]):
            with self.subTest(chats=chats):
                self.assertEqual(listing_features(LISTING, chats, PERIOD, {})["buyer_purchase_intent"], 0)

    def test_chat_suffix_only_affects_phrase_matching(self):
        cases = (
            ("buyer", "Беру!)", "intent"),
            ("buyer", "Извините, передумал))", "cancel"),
            ("buyer", "Я на месте 🙂", "arrival"),
            ("seller", "Да, актуально 👍", "available"),
            ("buyer", "Спасибо, всё отлично 🙏", "thanks"),
            ("buyer", "Не получается приехать, можно перенести?)", "reschedule"),
            ("buyer", "Беру?)", ""),
            ("seller", "Продано? 🙂", ""),
            ("buyer", "Не беру 👍", ""),
            ("buyer", "Беру (если уступите)", ""),
            ("buyer", "Бе🙂ру", ""),
            ("buyer", "👍", ""),
            ("seller", "Беру!)", ""),
        )
        for author, text, expected in cases:
            with self.subTest(author=author, text=text):
                parsed = reply(0, author, text)
                self.assertEqual(parsed.signal, expected)
                self.assertEqual(parsed.text, text.lower().replace("ё", "е"))

        chat = [reply(0, "buyer", "Беру!)"), reply(1, "buyer", "Извините, передумал))")]
        self.assertEqual(listing_features(LISTING, [chat], PERIOD, {})["intent_then_cancel"], 1)

    def test_arrival_spelling_and_context(self):
        for text in ("Подъехал, у подъезда!", "Подъхеал", "Я на мсете"):
            self.assertEqual(reply(0, "buyer", text).signal, "arrival")
        for text in ("Я не на месте", "Подъехал?", "Если подъехал, напиши"):
            self.assertNotEqual(reply(0, "buyer", text).signal, "arrival")
        self.assertNotEqual(reply(0, "seller", "Я на месте").signal, "arrival")

    def test_events_stay_in_their_chat(self):
        chats = [
            [reply(0, "buyer", "Отложите для меня, пожалуйста"),
             reply(1, "buyer", "Извините, передумал")],
            [reply(4, "buyer", "Подъехал, у подъезда"),
             reply(5, "seller", "Продано")],
            [reply(4, "seller", "Продано"), reply(6, "seller", "Да, актуально"),
             reply(7, "buyer", "Спасибо, всё отлично!")],
        ]
        row = listing_features(LISTING, chats, PERIOD, {})
        self.assertEqual(row["buyer_arrival"], 1)
        self.assertEqual(row["intent_then_cancel"], 1)
        self.assertEqual(row["arrival_then_positive_thanks"], 0)
        self.assertEqual(row["arrival_then_other_sold"], 0)
        self.assertEqual(row["arrival_then_other_available"], 1)
        self.assertEqual(row["sold_then_available"], 1)
        self.assertEqual(row["total_messages"], 7)
        self.assertEqual(row["buyer_msg_ratio"], 4 / 7)
        self.assertEqual(row["avg_response_time_sec"], 60)
        self.assertEqual(row["seller_response_rate_1h"], 1 / 4)

    def test_empty_or_unusable_period(self):
        empty = listing_features(LISTING, [], PERIOD, {})
        self.assertEqual(empty["total_messages"], 0)
        self.assertIsNone(empty["buyer_msg_ratio"])
        self.assertIsNone(empty["median_response_time_sec"])
        invalid = listing_features(LISTING, [], None, {})
        self.assertIsNone(invalid["total_messages"])
        self.assertEqual(invalid["price_was_reduced"], 1)

    def test_reschedule_and_refusal_after_arrival(self):
        chat = [reply(0, "buyer", "Я на месте"),
                reply(1, "buyer", "Не получается приехать, можно перенести?")]
        result = listing_features(LISTING, [chat], PERIOD, {})
        self.assertEqual(result["reschedule"], 1)
        self.assertEqual(result["arrival_then_cancel"], 0)
        chat.append(reply(2, "buyer", "Извините, передумал"))
        self.assertEqual(listing_features(LISTING, [chat], PERIOD, {})["arrival_then_cancel"], 1)


if __name__ == "__main__":
    unittest.main()
