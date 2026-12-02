"""v0.8.2 authored grounding curriculum; no evaluation outputs are training targets.

Each family has two situations with distinct appropriate continuations.
Pronouns/zero subjects are alternate natural realizations, not hard-coded
inference rules. The independent development set is authored separately.
"""
from papiti_lm.context_curriculum_v081 import SUBJECTS

BANK = {
"en": (
 ("felt rain on the way home.","opened an umbrella.","saw snow on the way home.","walked carefully."),
 ("found milk that smelled bad.","poured the milk away.","found milk that was still cold.","put the milk back in the fridge."),
 ("noticed that a bus was late.","waited at the stop.","noticed that a bus had arrived.","got on the bus."),
 ("found a crowded room.","looked for an empty chair.","found an empty room.","sat near the window."),
 ("heard a friend call from behind.","turned around.","heard a friend say goodbye.","waved goodbye."),
 ("saw a puddle on the path.","walked around it.","saw a branch on the path.","moved the branch aside."),
 ("noticed a bag with a broken handle.","held the bag from the bottom.","noticed a bag with an open zipper.","closed the zipper."),
 ("found a shirt that was too small.","looked for a larger shirt.","found a shirt that was too large.","looked for a smaller shirt."),
 ("read a word that was unfamiliar.","looked up the word.","read a word that was familiar.","continued reading."),
 ("heard a quiet voice.","moved closer to listen.","heard a loud voice.","stepped back."),
 ("saw a red traffic light.","waited for the light to change.","saw a green traffic light.","crossed when it was safe."),
 ("found a notebook with no pages left.","took another notebook.","found a notebook with many blank pages.","wrote on a blank page."),
 ("noticed a door that would not close.","checked the door frame.","noticed a door that was already closed.","knocked on the door."),
 ("had a phone with no power.","charged the phone.","had a phone with no signal.","moved to another place."),
 ("saw a long message on the screen.","read the message slowly.","saw a short message on the screen.","read it quickly."),
 ("found a cup with a crack.","chose another cup.","found a cup with tea inside.","placed it on the table."),
 ("forgot a friend's birthday.","sent a late birthday message.","remembered a friend's birthday.","prepared a birthday card."),
 ("noticed a room full of smoke from burnt toast.","opened the door and moved away.","noticed a room with a pleasant smell.","smiled at the smell."),
 ("saw a child looking lost.","asked if the child needed help.","saw a child reading quietly.","left the child to read."),
 ("found a jacket without pockets.","carried the keys in a bag.","found a jacket with pockets.","put the keys in a pocket."),
 ("felt tired after a long walk.","sat down to rest.","felt rested after a break.","stood up again."),
 ("noticed the floor was slippery.","walked slowly.","noticed the floor was dry.","walked across it."),
 ("received an invitation to a party.","checked the date of the party.","received a thank you card.","read the note inside."),
 ("saw a bus going the wrong way.","checked the bus number.","saw a bus going the right way.","waited for it to stop."),
),
"ko": (
 ("집에 가다가 비를 맞았다.","우산을 폈다.","집에 가다가 눈을 보았다.","조심히 걸었다."),
 ("우유에서 이상한 냄새가 났다.","우유를 버렸다.","우유가 아직 차가웠다.","우유를 냉장고에 넣었다."),
 ("버스가 늦는 것을 알았다.","정류장에서 기다렸다.","버스가 도착한 것을 보았다.","버스에 올랐다."),
 ("방에 사람이 많았다.","빈 의자를 찾았다.","방에 아무도 없었다.","창가에 앉았다."),
 ("뒤에서 친구가 부르는 소리를 들었다.","뒤를 돌아보았다.","친구가 인사하는 소리를 들었다.","손을 흔들었다."),
 ("길에 물이 고인 것을 보았다.","물을 피해 걸었다.","길에 나뭇가지가 떨어진 것을 보았다.","나뭇가지를 옮겼다."),
 ("가방 손잡이가 끊어진 것을 보았다.","가방 밑을 받쳤다.","가방이 열려 있는 것을 보았다.","가방을 닫았다."),
 ("옷이 너무 작았다.","더 큰 옷을 찾았다.","옷이 너무 컸다.","더 작은 옷을 찾았다."),
 ("모르는 단어를 읽었다.","단어의 뜻을 찾았다.","아는 단어를 읽었다.","계속 읽었다."),
 ("작은 목소리를 들었다.","가까이 다가갔다.","큰 목소리를 들었다.","뒤로 물러났다."),
 ("빨간 신호를 보았다.","신호가 바뀌기를 기다렸다.","초록 신호를 보았다.","주위를 살피고 길을 건넜다."),
 ("공책에 빈 쪽이 없었다.","다른 공책을 꺼냈다.","공책에 빈 쪽이 많았다.","빈 쪽에 글을 썼다."),
 ("문이 닫히지 않았다.","문을 살펴보았다.","문이 이미 닫혀 있었다.","문을 두드렸다."),
 ("전화기의 전원이 꺼졌다.","전화기를 충전했다.","전화가 연결되지 않았다.","다른 곳으로 이동했다."),
 ("화면에 긴 글이 있었다.","글을 천천히 읽었다.","화면에 짧은 글이 있었다.","글을 빨리 읽었다."),
 ("컵에 금이 간 것을 보았다.","다른 컵을 골랐다.","컵 안에 차가 있는 것을 보았다.","컵을 책상에 놓았다."),
 ("친구의 생일을 잊었다.","늦게 생일 인사를 보냈다.","친구의 생일을 기억했다.","생일 카드를 준비했다."),
 ("빵이 타서 냄새가 났다.","그곳에서 나왔다.","빵에서 좋은 냄새가 났다.","기분이 좋아졌다."),
 ("길을 잃은 아이를 보았다.","아이에게 도움이 필요한지 물었다.","책을 읽는 아이를 보았다.","조용히 지나갔다."),
 ("옷에 주머니가 없었다.","열쇠를 가방에 넣었다.","옷에 주머니가 있었다.","열쇠를 주머니에 넣었다."),
 ("오래 걸어서 피곤했다.","앉아서 쉬었다.","휴식을 마쳐 힘이 났다.","다시 일어났다."),
 ("바닥이 미끄러웠다.","천천히 걸었다.","바닥이 말라 있었다.","바닥을 가로질러 걸었다."),
 ("잔치 초대를 받았다.","잔치 날짜를 확인했다.","감사 편지를 받았다.","편지를 읽었다."),
 ("버스가 다른 방향으로 가는 것을 보았다.","버스 번호를 확인했다.","버스가 원하는 방향으로 가는 것을 보았다.","버스가 멈추기를 기다렸다."),
),
}

# Subjects and situations intentionally not copied from v080/v081 dev.
DEV = {
"en": (
 ("The cyclist noticed a heavy wind.","The cyclist rode more slowly.","The cyclist noticed a quiet road.","The cyclist kept riding."),
 ("The cashier saw a customer holding coins.","The cashier counted the coins.","The cashier saw a customer holding a card.","The cashier asked for the card."),
 ("The florist found a vase that was empty.","The florist put flowers in the vase.","The florist found a vase that was leaking.","The florist used another vase."),
 ("The swimmer found the pool closed.","The swimmer waited outside.","The swimmer found the pool open.","The swimmer entered the pool."),
 ("The passenger heard the name of her stop.","She got ready to leave.","The passenger heard the name of a different stop.","She stayed in her seat."),
 ("The guest found a room with no chair.","The guest asked for a chair.","The guest found a room with a broken lamp.","The guest asked for another lamp."),
 ("The reporter noticed a long answer.","The reporter made notes.","The reporter noticed a missing answer.","The reporter asked the question again."),
 ("The singer found the stage too quiet.","The singer checked the microphone.","The singer found the stage too loud.","The singer asked for less sound."),
),
"ko": (
 ("자전거를 타던 사람에게 바람이 세게 불었다.","그는 속도를 줄였다.","자전거를 타던 사람이 한적한 길을 보았다.","그는 계속 달렸다."),
 ("계산원이 손님의 동전을 보았다.","계산원은 동전을 세었다.","계산원이 손님의 카드를 보았다.","계산원은 카드를 받았다."),
 ("꽃집 주인이 빈 꽃병을 보았다.","주인은 꽃병에 꽃을 넣었다.","꽃집 주인이 물이 새는 꽃병을 보았다.","주인은 다른 꽃병을 썼다."),
 ("수영 선수가 수영장 문이 닫힌 것을 보았다.","선수는 밖에서 기다렸다.","수영 선수가 수영장 문이 열린 것을 보았다.","선수는 안으로 들어갔다."),
 ("승객이 내릴 곳의 이름을 들었다.","승객은 내릴 준비를 했다.","승객이 다른 곳의 이름을 들었다.","승객은 자리에 앉아 있었다."),
 ("방문객이 의자가 없는 방을 보았다.","방문객은 의자를 부탁했다.","방문객이 조명이 고장 난 방을 보았다.","방문객은 다른 조명을 부탁했다."),
 ("기자가 긴 대답을 들었다.","기자는 내용을 적었다.","기자가 대답을 듣지 못했다.","기자는 다시 질문했다."),
 ("가수가 무대의 소리가 작은 것을 알았다.","가수는 소리를 확인했다.","가수가 무대의 소리가 큰 것을 알았다.","가수는 소리를 줄여 달라고 했다."),
),
}

def pronoun(subject):
    if subject in ("The boy","The man","My brother","My father","Her uncle"):
        return "He"
    if subject in ("The girl","The woman","My sister","My mother","His aunt"):
        return "She"
    return "They"

def candidates(lang):
    for family, (c1,t1,c2,t2) in enumerate(BANK[lang]):
        for i, subject in enumerate(SUBJECTS[lang]):
            # Use an entire pair in the same realization style, preventing the
            # style itself from leaking which continuation is correct.
            alternate=(family+i)%3==0
            target_subject=(pronoun(subject) if lang=="en" else "") if alternate else subject
            def sentence(s, fragment):
                return (s+" " if s else "")+fragment
            yield {"lang":lang,"family":family,"subject":subject,
                   "style":"anaphora" if alternate else "explicit",
                   "contexts":[sentence(subject,c1),sentence(subject,c2)],
                   "targets":[sentence(target_subject,t1),sentence(target_subject,t2)]}
