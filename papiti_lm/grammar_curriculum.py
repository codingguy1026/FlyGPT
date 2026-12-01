"""Small original grammar curriculum. No runtime grammar rules or answer lookup.

Train/dev lexical banks are distinct within each grammar family. These are
synthetic examples and diagnostic minimal pairs, not a representative language
benchmark. Only the grammatical side of each train pair is used for training.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

@dataclass(frozen=True)
class Pair:
    lang: str
    family: str
    good: str
    bad: str


def particle(noun, consonant, vowel):
    last = ord(noun[-1]) - 0xAC00
    if not 0 <= last < 11172:
        raise ValueError("expected Hangul noun")
    return consonant if last % 28 else vowel


def curriculum(split):
    if split not in ("train", "dev"):
        raise ValueError("split must be train or dev")
    train = split == "train"
    subjects = (["The boy", "The girl", "My father", "My mother", "The teacher",
                 "Our neighbor", "My sister", "The doctor"] if train else
                ["The driver", "My uncle", "The farmer", "The student"])
    verbs = ([("read", "reads", "books"), ("like", "likes", "music"),
              ("watch", "watches", "movies"), ("play", "plays", "games"),
              ("drink", "drinks", "water"), ("eat", "eats", "rice"),
              ("write", "writes", "letters"), ("visit", "visits", "friends")]
             if train else [("clean", "cleans", "rooms"), ("open", "opens", "windows"),
                            ("buy", "buys", "fruit"), ("draw", "draws", "pictures")])
    for subj, (base, singular, obj), end in product(
            subjects, verbs, ["every day.", "at home.", "in the morning."] if train
            else ["on Monday.", "after lunch."]):
        yield Pair("en", "agreement", f"{subj} {singular} {obj} {end}",
                   f"{subj} {base} {obj} {end}")
    past = ([("walk", "walked", "to school"), ("cook", "cooked", "dinner"),
             ("call", "called", "a friend"), ("finish", "finished", "the work"),
             ("go", "went", "to town"), ("see", "saw", "a bird"),
             ("take", "took", "a bus"), ("make", "made", "a cake")]
            if train else [("find", "found", "a key"), ("leave", "left", "the house"),
                           ("meet", "met", "a friend"), ("wash", "washed", "the car")])
    for subj, (base, inflected, obj), start in product(
            ["I", "We", "They", "You"] if train else ["He", "She"],
            past, ["Yesterday", "Last week", "Last night"] if train
            else ["Last Monday", "Two days ago"]):
        yield Pair("en", "past", f"{start}, {subj.lower() if subj != 'I' else subj} {inflected} {obj}.",
                   f"{start}, {subj.lower() if subj != 'I' else subj} {base} {obj}.")
    nouns = (["book", "pen", "dog", "car", "chair", "apple", "orange", "egg",
              "old book", "empty box", "small bag", "red flower"] if train
             else ["umbrella", "onion", "blue coat", "interesting story"])
    for start, noun in product(["I saw", "We found", "She bought", "He has"] if train
                               else ["They found", "You need"], nouns):
        a, b = ("an", "a") if noun[0] in "aeiou" else ("a", "an")
        yield Pair("en", "article", f"{start} {a} {noun}.", f"{start} {b} {noun}.")
    for subj, verb, end in product(["I", "We", "They", "You"] if train else ["My friends", "The children"],
                                   [("can", "can to"), ("will", "will to"), ("must", "must to")],
                                   ["read this book.", "go home.", "help our friends.", "open the door."]
                                   if train else ["find the answer.", "close the window."]):
        a, b = verb
        yield Pair("en", "modal", f"{subj} {a} {end}", f"{subj} {b} {end}")

    people = (["동생", "친구", "학생", "선생님", "아버지", "어머니", "형", "누나",
               "아기", "아이", "고양이", "사람"] if train
              else ["할머니", "할아버지", "소년", "소녀", "강아지"])
    subjects_ko = (["나는", "우리는", "그는", "그녀는"] if train else ["저는", "그들은"])
    objects = ([("책", "읽었다"), ("편지", "썼다"), ("물", "마셨다"),
                ("사과", "먹었다"), ("영화", "보았다"), ("음악", "들었다"),
                ("가방", "샀다"), ("문", "열었다")] if train
               else [("신문", "읽었다"), ("우유", "마셨다"), ("사진", "보았다"),
                     ("창문", "열었다"), ("공", "던졌다")])
    for noun, pred, adv in product(people,
            ["집에 갔다", "학교에 왔다", "웃었다", "밖에 나갔다", "잠을 잤다"] if train
            else ["책을 읽었다", "노래를 불렀다"],
            ["오늘", "어제", "아침에"] if train else ["저녁에", "조금 전에"]):
        good = particle(noun, "이", "가")
        bad = "가" if good == "이" else "이"
        yield Pair("ko", "subject_particle", f"{adv} {noun}{good} {pred}.",
                   f"{adv} {noun}{bad} {pred}.")
    for subj, (noun, verb), adv in product(subjects_ko, objects,
            ["어제", "오늘", "아침에", "집에서"] if train else ["저녁에", "조금 전에"]):
        good = particle(noun, "을", "를")
        bad = "를" if good == "을" else "을"
        yield Pair("ko", "object_particle", f"{subj} {adv} {noun}{good} {verb}.",
                   f"{subj} {adv} {noun}{bad} {verb}.")
    for noun, pred in product(people,
            ["아주 친절하다", "기분이 좋다", "책을 좋아한다", "지금 집에 있다"] if train
            else ["음악을 좋아한다", "밖에서 놀고 있다"]):
        good = particle(noun, "은", "는")
        bad = "는" if good == "은" else "은"
        yield Pair("ko", "topic_particle", f"{noun}{good} {pred}.", f"{noun}{bad} {pred}.")
    # Desire construction: a verb stem + -고 싶다, not -고 싶는다.
    for subj, phrase in product(subjects_ko,
            ["학교에 가고", "책을 읽고", "음악을 듣고", "친구를 만나고",
             "물을 마시고", "영화를 보고"] if train
            else ["사진을 찍고", "신문을 읽고", "공을 던지고"]):
        yield Pair("ko", "desire", f"{subj} {phrase} 싶다.",
                   f"{subj} {phrase} 싶는다.")


def eligible_pairs(tok, split, excluded=()):
    from papiti_lm.corpus import UNK
    from scripts.train_papiti_foundation import key
    seen = set(excluded)
    out = []
    for pair in curriculum(split):
        keys = {key(pair.good), key(pair.bad)}
        if len(keys) != 2 or keys & seen:
            continue
        if any(UNK in tok.encode(s) for s in (pair.good, pair.bad)):
            continue
        seen.update(keys)
        out.append(pair)
    return out
