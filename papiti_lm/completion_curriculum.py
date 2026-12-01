"""Original synthetic phase-one material, not a natural-text benchmark.

Only train() sentences are training targets. Diagnostic pairs are separate
lexical and construction banks. No inference-time rules or response lookup.
"""
from __future__ import annotations

from papiti_lm.grammar_curriculum import Pair


# Explicit articles follow pronunciation, not the first written letter.
ARTICLE_NOUNS = (
    ("a", "book"), ("a", "small bird"), ("a", "yellow flower"),
    ("a", "wooden chair"), ("a", "blue bicycle"), ("a", "rabbit"),
    ("a", "university"), ("a", "uniform"), ("a", "useful map"),
    ("a", "European city"), ("a", "house"), ("a", "large tree"),
    ("a", "green leaf"), ("a", "white horse"), ("a", "glass bottle"),
    ("a", "brown dog"), ("a", "red umbrella"), ("a", "round clock"),
    ("an", "apple"), ("an", "orange"), ("an", "owl"),
    ("an", "old castle"), ("an", "empty basket"), ("an", "island"),
    ("an", "elephant"), ("an", "open door"), ("an", "interesting picture"),
    ("an", "unusual plant"), ("an", "eagle"), ("an", "ice cream cone"),
    ("an", "egg"), ("an", "enormous cloud"), ("an", "ancient building"),
    ("an", "airplane"), ("an", "electric train"),
)
# Small varied frames, not unrestricted noun-verb substitutions.
ARTICLE_FRAMES = (
    "In her picture, there is {}.",
    "The artist drew {}.",
    "I noticed {} in the photograph.",
    "We saw a picture of {}.",
    "There was a drawing of {} on the wall.",
    "He showed us a photograph of {}.",
)
EN_EVENTS = (
    ("the room grew dark", "we turned on the light"),
    ("the bus arrived", "the passengers got on"),
    ("the water boiled", "I turned off the stove"),
    ("the floor was wet", "we dried it with a towel"),
    ("the telephone rang", "she picked it up"),
    ("the soup was hot", "he waited before eating it"),
    ("the wind grew cold", "I put on my coat"),
    ("the shop was closed", "we went somewhere else"),
    ("the road was blocked", "the driver took another route"),
    ("the rain stopped", "the children went outside"),
    ("the cup was empty", "she filled it with water"),
    ("the music ended", "the audience clapped"),
    ("the pencil broke", "I sharpened another one"),
    ("the plants were dry", "he watered them"),
    ("the sun went down", "the street lights came on"),
    ("the cake was ready", "we took it out of the oven"),
    ("the suitcase was heavy", "they carried it together"),
    ("the door was locked", "I looked for my key"),
    ("the baby was asleep", "we spoke quietly"),
    ("the towel was dirty", "she put it in the laundry"),
    ("the bread was fresh", "we bought some"),
    ("the sky was clear", "we could see the stars"),
    ("the path was narrow", "we walked in a single line"),
    ("the room was cold", "he shut the window"),
    ("the ticket was cheap", "I bought one"),
    ("the train was late", "we waited at the station"),
    ("the bowl was full", "she stopped pouring"),
    ("the clock had stopped", "he changed its battery"),
    ("the birds began to sing", "I opened my eyes"),
    ("the bag was too small", "we used a larger one"),
    ("the letter was long", "I read it slowly"),
    ("the road was icy", "the driver slowed down"),
    ("the coffee had cooled", "she drank it"),
    ("the curtain was open", "sunlight entered the room"),
    ("the box was light", "the child carried it easily"),
    ("the stairs were steep", "we walked carefully"),
)
# Meaningful verb-object bundles. All four subjects fit each action.
EN_ACTIONS = (
    "packed a bag for the trip", "put the dishes on the shelf",
    "folded the clean clothes", "placed a cup on the table",
    "returned a book to the library", "washed the vegetables",
    "made a sandwich for lunch", "checked the time on a clock",
    "wrote a note on a piece of paper", "picked some flowers",
    "carried the groceries inside", "closed the curtains",
    "put the keys beside the door", "read the instructions carefully",
    "counted the chairs in the room", "drew a picture of the sea",
    "filled a bottle with water", "walked along the river",
    "listened to a song on the radio", "brushed the dust off the shelf",
    "tied the shoes before leaving", "looked at the clouds",
    "put the fruit in a bowl", "cut the bread into slices",
    "washed the cups after dinner", "opened a box of pencils",
    "chose a seat near the window", "put the letter in an envelope",
    "waited for a friend at the station", "put the umbrella by the entrance",
)
EN_SUBJECTS = ("I", "She", "He", "We")
EN_MISC = (
    "I waited for an hour before the bus came.",
    "She gave an honest answer to the question.",
    "It took us a whole day to finish the puzzle.",
    "He found a useful tool in the drawer.",
    "We took a break at noon.",
    "The moon was bright above the hills.",
    "I bought bread at the market.",
    "Water flows down the hill.",
    "She enjoys music while she works.",
    "We ate rice with vegetables.",
    "They play football on weekends.",
    "The book on the desk belongs to me.",
    "I found a key under the rug.",
    "The key opened the front door.",
    "The window beside the sink was open.",
    "He needs an hour to finish the work.",
    "An honest person keeps a promise.",
    "A useful tool can save time.",
    "The children are playing in the garden.",
    "There are two cups on the shelf.",
    "My shoes are wet from the rain.",
    "The soup smells wonderful.",
    "The trees move gently in the wind.",
    "Her coat is hanging beside the door.",
    "The bus stopped near the bridge.",
    "She is reading a letter from her friend.",
    "They were tired after the long walk.",
    "The room became quiet after the music ended.",
    "I heard a noise behind the door.",
    "The milk in the glass is cold.",
)
# Korean cause and conditional clauses are authored together with a
# compatible main clause, not made by randomly mixing nouns and verbs.
KO_EVENTS = (
    ("방이 어두워서", "불을 켰다"),
    ("날씨가 추워서", "따뜻한 옷을 입었다"),
    ("물이 부족해서", "물을 더 가져왔다"),
    ("길이 막혀서", "다른 길로 갔다"),
    ("문이 닫혀서", "밖에서 기다렸다"),
    ("버스가 늦어서", "정류장에서 기다렸다"),
    ("손이 더러워서", "손을 씻었다"),
    ("컵이 비어서", "물을 더 따랐다"),
    ("배가 고파서", "밥을 먹었다"),
    ("소리가 커서", "소리를 줄였다"),
    ("방이 더워서", "창문을 열었다"),
    ("책이 무거워서", "가방에 넣었다"),
    ("잠이 오지 않아서", "조용히 음악을 들었다"),
    ("신발이 젖어서", "신발을 바꾸어 신었다"),
    ("공기가 차가워서", "문을 닫았다"),
    ("시간이 남아서", "근처를 걸었다"),
    ("커피가 뜨거워서", "조금 기다렸다"),
    ("길을 몰라서", "지도에서 길을 찾았다"),
    ("햇빛이 강해서", "모자를 썼다"),
    ("가방이 작아서", "큰 가방을 가져왔다"),
    ("바람이 불어서", "창문을 닫았다"),
    ("전화가 와서", "전화를 받았다"),
    ("목이 말라서", "물을 마셨다"),
    ("숙제가 끝나서", "밖으로 나갔다"),
    ("음식이 식어서", "다시 데웠다"),
    ("시간이 늦어서", "집으로 돌아갔다"),
    ("비가 그쳐서", "공원에 갔다"),
    ("친구가 와서", "함께 점심을 먹었다"),
    ("해가 져서", "방 안으로 들어갔다"),
    ("문제가 어려워서", "책을 다시 읽었다"),
)
KO_ACTIONS = (
    "책상 위에 책을 놓았다", "물병에 물을 담았다",
    "창문 옆에 의자를 놓았다", "가방에 공책을 넣었다",
    "편지를 봉투에 넣었다", "부엌에서 밥을 준비했다",
    "책을 도서관에 돌려주었다", "길에서 친구를 만났다",
    "따뜻한 차를 마셨다", "공원에서 천천히 걸었다",
    "방 안의 불을 껐다", "컵과 접시를 씻었다",
    "옷을 깨끗하게 정리했다", "냉장고에서 우유를 꺼냈다",
    "상자 안에 사진을 넣었다", "나무 아래에 앉았다",
    "하늘의 구름을 바라보았다", "저녁에 음악을 들었다",
    "지도에서 길을 찾았다", "친구에게 편지를 보냈다",
    "학교 앞에서 버스를 기다렸다", "그림을 벽에 걸었다",
    "시계를 보고 시간을 확인했다", "시장에서 과일을 샀다",
    "책에서 새로운 단어를 찾았다", "정원에 물을 주었다",
    "식탁 위에 접시를 놓았다", "바닥에 떨어진 종이를 주웠다",
    "바구니에 사과를 넣었다", "따뜻한 물로 컵을 씻었다",
    "문 옆에 신발을 놓았다", "작은 종이에 이름을 적었다",
    "집에 오기 전에 가게에 들렀다", "오래된 사진을 꺼내 보았다",
    "아침에 빵과 우유를 먹었다", "친구와 함께 길을 걸었다",
)
KO_SUBJECTS = ("나는", "그는", "그녀는", "우리는", "동생은", "친구는")
KO_MISC = (
    "고양이가 의자 위에서 잠을 잔다.",
    "새가 나뭇가지 위에 앉아 있다.",
    "하늘에 흰 구름이 떠 있다.",
    "바람에 나뭇잎이 움직인다.",
    "책상 위에 작은 상자가 있다.",
    "아이들이 운동장에서 공을 차고 있다.",
    "저녁이 되자 가게의 불이 켜졌다.",
    "친구가 문을 열고 방 안으로 들어왔다.",
    "우유를 마신 뒤 컵을 씻었다.",
    "해가 뜨자 새들이 노래하기 시작했다.",
    "수업이 끝나면 도서관으로 갈 것이다.",
    "시간이 있으면 공원에서 만나자.",
    "음악을 들으면서 방을 정리했다.",
    "물을 마시고 나서 다시 책을 펼쳤다.",
    "친구가 내게 작은 선물을 주었다.",
    "창문을 열자 시원한 바람이 들어왔다.",
    "길 건너편에 작은 가게가 보인다.",
    "할머니가 따뜻한 차를 준비해 주셨다.",
    "종소리가 들리자 학생들이 자리에 앉았다.",
    "밥을 먹기 전에 손을 씻었다.",
    "가방을 들고 문 밖으로 나갔다.",
    "하루가 끝나고 집에 돌아왔다.",
    "작은 물고기가 물속에서 헤엄친다.",
    "창밖에서 아이들의 웃음소리가 들린다.",
    "친구와 나란히 앉아 이야기를 나누었다.",
    "그림을 그리던 아이가 연필을 내려놓았다.",
    "어머니가 시장에서 신선한 과일을 사 오셨다.",
    "문을 열었더니 방 안이 따뜻했다.",
    "차가운 물을 천천히 마셨다.",
    "해가 지기 전에 집에 도착했다.",
)


def initial(text):
    return text[0].upper() + text[1:]


def train():
    for article, noun in ARTICLE_NOUNS:
        for frame in ARTICLE_FRAMES:
            yield "en", "article", frame.format(article + " " + noun)
    for cause, result in EN_EVENTS:
        yield "en", "completion", initial(cause) + ", so " + result + "."
        yield "en", "coherence", initial(result) + " because " + cause + "."
    for action in EN_ACTIONS:
        for subject in EN_SUBJECTS:
            yield "en", "lexical", subject + " " + action + "."
    for text in EN_MISC:
        yield "en", "natural", text
    for cause, result in KO_EVENTS:
        for subject in ("나는", "그는", "우리는", "동생은"):
            yield "ko", "coherence", subject + " " + cause + " " + result + "."
    for action in KO_ACTIONS:
        for subject in KO_SUBJECTS:
            yield "ko", "lexical", subject + " " + action + "."
    for text in KO_MISC:
        yield "ko", "completion", text


# New diagnostic constructions and lexical items. These are narrow
# contrasts, not an exhaustive test of semantics or real-world grammar.
def diagnostics():
    for article, noun in (
        ("an", "hourglass"), ("a", "one-way street"),
        ("an", "honor"), ("a", "unit"), ("an", "upper floor"),
        ("a", "young artist"), ("an", "unfair rule"), ("a", "hotel"),
        ("an", "American flag"), ("a", "European painting"),
        ("an", "old violin"), ("a", "united group"),
    ):
        other = "an" if article == "a" else "a"
        yield Pair("en", "article", f"This is {article} {noun}.", f"This is {other} {noun}.")
    for good, bad in (
        ("The small boat floated across the lake.", "The small boat across the lake."),
        ("A black bird flew over the roof.", "A black bird over the roof."),
        ("The students stood beside the gate.", "The students beside the gate."),
        ("Her brother works in a bakery.", "Her brother in a bakery."),
        ("The clock on the tower struck twelve.", "The clock on the tower twelve."),
        ("The woman at the counter smiled.", "The woman at the counter."),
        ("The children are drawing pictures.", "The children drawing pictures."),
        ("The flowers on the hill bloomed.", "The flowers on the hill."),
    ):
        yield Pair("en", "completion", good, bad)
    for good, bad in (
        ("She spread butter on the toast.", "She spread buttre on the toast."),
        ("The gardener planted a rose.", "The gardener plnated a rose."),
        ("I put the receipt in my pocket.", "I put the reciept in my pocket."),
        ("They carried a basket upstairs.", "They carried a bastek upstairs."),
        ("He repaired the broken lamp.", "He repiared the broken lamp."),
        ("The farmer gathered the apples.", "The farmer gatheerd the apples."),
    ):
        yield Pair("en", "lexical", good, bad)
    for good, bad in (
        ("마당에서 강아지가 뛰어놀았다.", "마당에서 강아지가 뛰어놀고."),
        ("나무 뒤에서 새가 날아왔다.", "나무 뒤에서 새가 날아오고."),
        ("동생이 방 안에서 그림을 그렸다.", "동생이 방 안에서 그림을 그리고."),
        ("저녁에 가족이 함께 모였다.", "저녁에 가족이 함께 모이고."),
        ("물고기가 연못 속에서 움직였다.", "물고기가 연못 속에서 움직이고."),
        ("손님이 오자 문을 열었다.", "손님이 오자 문을 열고."),
        ("그 소식을 듣고 기뻐했다.", "그 소식을 듣고 기뻐하고."),
        ("산 위로 해가 떠올랐다.", "산 위로 해가 떠오르고."),
    ):
        yield Pair("ko", "completion", good, bad)
    for good, bad in (
        ("그녀는 종이에 글씨를 썼다.", "그녀는 종이에 글씨를 마셨다."),
        ("할아버지는 의자에 앉았다.", "할아버지는 의자에 읽었다."),
        ("동생이 꽃에 물을 주었다.", "동생이 꽃에 물을 입었다."),
        ("아이는 책장을 넘겼다.", "아이는 책장을 마셨다."),
        ("나는 연필로 그림을 그렸다.", "나는 연필로 그림을 먹었다."),
        ("우리는 강을 따라 걸었다.", "우리는 강을 따라 썼다."),
    ):
        yield Pair("ko", "coherence", good, bad)


# New free-writing prompts, never used to construct training targets.
NEW_PREFIXES = {
    "en": ("", "Near the lake, ", "The old bicycle ", "A sudden noise ",
           "Before the guests arrived, ", "The person at the counter "),
    "ko": ("", "강 건너편에 ", "작은 강아지가 ", "저녁 식사가 끝난 뒤 ",
           "오래된 시계가 ", "친구가 문을 두드리자 "),
}
