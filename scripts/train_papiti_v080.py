"""v0.8.0: phase-two context-conditioned continuation pilot.

Same target sentences, target token budgets, initialization, and replay.
Control learns standalone targets; context arm learns the same targets
after a relevant preceding sentence. No inference-time rules.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example, UNK, RESERVED
from scripts.train_papiti_foundation import PROMPTS, key, digest
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, NOISE, SEED, metrics
from scripts.train_papiti_v077 import bank_digest
from scripts.train_papiti_grammar import pair_scores
from scripts.audit_papiti_v075 import rollout_audit
from scripts import train_papiti_v0794 as prev
from scripts import train_papiti_v0793 as prior

VERSION = "v0.8.0-context"
OUT = Path("artifacts/papiti_v080_context")
START = prev.OUT/"verbs"/"epoch_01.pt"
ARMS = ("control","context")
LR = .00005
REPEATS = 6
REPLAY_PER_LANGUAGE = 1024

# Original authored contrastive scenarios, with coherent outcomes for
# each context. Only the correct context-target pair is used for training.
# No answer strings are inserted at inference time.
TRAIN = {
"en": (
 ("The room was too dark.","She switched on the lamp.","The room was too hot.","She opened a window."),
 ("He missed the bus.","He walked to work.","He missed lunch.","He bought a sandwich."),
 ("The cup was empty.","She poured some tea.","The cup was dirty.","She washed it."),
 ("The child was cold.","He put on a sweater.","The child was hungry.","He ate some bread."),
 ("The door was locked.","We looked for the key.","The door was open.","We went inside."),
 ("The dog heard a bell.","It ran to the door.","The dog felt tired.","It lay on the floor."),
 ("The phone rang.","He answered the call.","The alarm rang.","He got out of bed."),
 ("The cake was ready.","They took it out of the oven.","The cake was gone.","They baked another one."),
 ("The floor was wet.","I dried it with a towel.","The floor was dusty.","I swept it with a broom."),
 ("The train arrived.","The passengers got on.","The train stopped for repairs.","The passengers waited."),
 ("The bag was heavy.","She carried it with both hands.","The bag was torn.","She bought a new one."),
 ("The soup was too hot.","He let it cool.","The soup was too salty.","He added some water."),
 ("The baby was asleep.","We spoke quietly.","The baby was awake.","We played together."),
 ("The battery was dead.","He charged the device.","The screen was dirty.","He wiped it clean."),
 ("The street was crowded.","We walked slowly.","The street was empty.","We crossed it easily."),
 ("The garden was dry.","They watered the plants.","The garden was full of leaves.","They gathered the leaves."),
 ("His shoes were wet.","He changed his socks.","His shoes were untied.","He tied the laces."),
 ("The shop was closed.","She came back later.","The shop was open.","She bought some fruit."),
 ("The pencil broke.","The boy sharpened another one.","The paper tore.","The boy found a new sheet."),
 ("The music ended.","The audience clapped.","The movie began.","The audience became quiet."),
 ("The water was boiling.","She turned off the heat.","The water was cold.","She heated it."),
 ("The road was blocked.","The driver took another route.","The road was clear.","The driver continued."),
 ("The glass fell.","It broke on the floor.","The balloon rose.","It floated into the sky."),
 ("The book was interesting.","I kept reading.","The book was too difficult.","I asked for help."),
),
"ko": (
 ("방 안이 어두웠다.","누나는 불을 켰다.","방 안이 더웠다.","누나는 창문을 열었다."),
 ("버스가 떠났다.","아이는 다음 차를 기다렸다.","버스가 도착했다.","아이는 차에 올라탔다."),
 ("물이 없었다.","그는 물을 가져왔다.","물이 차가웠다.","그는 물을 데웠다."),
 ("동생이 배고파했다.","언니는 밥을 주었다.","동생이 목말라 했다.","언니는 물을 주었다."),
 ("비가 쏟아졌다.","우리는 우산을 폈다.","햇빛이 강했다.","우리는 모자를 썼다."),
 ("손이 더러웠다.","아버지는 손을 씻었다.","손이 차가웠다.","아버지는 장갑을 꼈다."),
 ("문이 잠겨 있었다.","나는 열쇠를 찾았다.","문이 열려 있었다.","나는 안으로 들어갔다."),
 ("종이 울렸다.","학생들은 자리에 앉았다.","수업이 끝났다.","학생들은 교실을 나갔다."),
 ("전화가 왔다.","그녀는 전화를 받았다.","편지가 왔다.","그녀는 편지를 읽었다."),
 ("신발이 젖었다.","그는 신발을 말렸다.","신발이 작았다.","그는 큰 신발을 샀다."),
 ("아이가 잠들었다.","가족은 조용히 말했다.","아이가 깨어났다.","가족은 아이를 안았다."),
 ("가방이 무거웠다.","친구가 함께 들었다.","가방이 비어 있었다.","친구가 책을 넣었다."),
 ("음식이 뜨거웠다.","나는 조금 기다렸다.","음식이 식었다.","나는 다시 데웠다."),
 ("나무가 말라 있었다.","할머니는 물을 주셨다.","나무가 쓰러졌다.","할머니는 도움을 요청하셨다."),
 ("길이 막혔다.","기사는 다른 길로 갔다.","길이 비어 있었다.","기사는 계속 달렸다."),
 ("연필이 부러졌다.","동생은 새 연필을 꺼냈다.","공책이 찢어졌다.","동생은 새 공책을 가져왔다."),
 ("바람이 불었다.","어머니는 창문을 닫았다.","공기가 답답했다.","어머니는 창문을 열었다."),
 ("강아지가 배고팠다.","주인은 밥을 주었다.","강아지가 지쳤다.","주인은 쉬게 했다."),
 ("냉장고가 비어 있었다.","우리는 시장에 갔다.","냉장고가 더러웠다.","우리는 냉장고를 닦았다."),
 ("가게가 문을 닫았다.","손님은 돌아갔다.","가게가 문을 열었다.","손님은 물건을 골랐다."),
 ("음악이 끝났다.","사람들은 박수를 쳤다.","공연이 시작됐다.","사람들은 조용해졌다."),
 ("옷이 젖었다.","나는 옷을 갈아입었다.","옷이 구겨졌다.","나는 옷을 다렸다."),
 ("날이 밝았다.","새들이 노래했다.","날이 저물었다.","새들이 둥지로 돌아갔다."),
 ("책이 재미있었다.","그는 계속 읽었다.","책이 어려웠다.","그는 선생님께 물었다."),
),
}
# Held-out paired situations. Same two candidate continuations evaluated
# under both contexts to cancel unconditional target preferences.
DEV = {
"en": (
 ("The aquarium was leaking.","The keeper moved the fish to another tank.","The aquarium was dirty.","The keeper cleaned the glass."),
 ("A violin string snapped.","The musician replaced the string.","The violin was out of tune.","The musician adjusted the pegs."),
 ("The runner twisted her ankle.","She sat down to rest.","The runner crossed the finish line.","She celebrated with her team."),
 ("The boat ran out of fuel.","The sailor asked for assistance.","The boat reached the dock.","The sailor tied it to the pier."),
 ("The flour spilled across the counter.","The baker brushed it away.","The flour was still in the sack.","The baker measured a small amount."),
 ("The lens was foggy.","The photographer wiped it.","The lens was too far from the subject.","The photographer moved closer."),
 ("The tent was torn.","The camper repaired the fabric.","The tent was packed away.","The camper unfolded it."),
 ("The letter had no stamp.","The clerk attached one.","The letter had no address.","The clerk asked where to send it."),
),
"ko": (
 ("수족관에서 물이 샜다.","직원은 물고기를 옮겼다.","수족관의 유리가 더러웠다.","직원은 유리를 닦았다."),
 ("기타 줄이 끊어졌다.","연주자는 줄을 바꿨다.","기타 소리가 낮았다.","연주자는 줄을 조였다."),
 ("등산객이 발을 다쳤다.","일행은 그를 쉬게 했다.","등산객이 정상에 올랐다.","일행은 함께 사진을 찍었다."),
 ("배에 연료가 없었다.","선장은 도움을 요청했다.","배가 항구에 닿았다.","선장은 밧줄을 묶었다."),
 ("밀가루가 바닥에 쏟아졌다.","요리사는 바닥을 쓸었다.","밀가루가 봉지에 있었다.","요리사는 필요한 만큼 덜었다."),
 ("렌즈에 물기가 맺혔다.","사진사는 렌즈를 닦았다.","대상이 너무 멀리 있었다.","사진사는 가까이 다가갔다."),
 ("천막이 찢어졌다.","여행자는 천을 꿰맸다.","천막이 접혀 있었다.","여행자는 천막을 펼쳤다."),
 ("봉투에 우표가 없었다.","직원은 우표를 붙였다.","봉투에 주소가 없었다.","직원은 주소를 물었다."),
),
}

def continuation(tok,lang,context,target,limit):
    prefix=context+" " if context else ""
    text=prefix+target
    x,y=tok.sequence(Example("context-continuation",PROMPTS[lang],text),limit)
    p=tok.encode(prefix)
    if tok.encode(text)!=p+tok.encode(target):
        raise ValueError("context boundary is not token-aligned")
    offset=len(tok.prompt(PROMPTS[lang]))-1
    y[offset:offset+len(p)]=[-100]*len(p)
    return x,y

def eligible(tok,lang,c,t,limit):
    text=c+" "+t
    return (UNK not in tok.encode(text)
            and len(tok.prompt(PROMPTS[lang]))+len(tok.encode(text))<=limit
            and tok.encode(text)==tok.encode(c+" ")+tok.encode(t))

def prepare(a):
    from papiti_lm.model import load_checkpoint
    pa=argparse.Namespace(**vars(a))
    pa.start_checkpoint=a.v0793_checkpoint
    ref,tok,_,groups,dev,new_dev,known,rows,seq,psig,pinfo=prev.prepare(pa)
    model,ct,meta=load_checkpoint(a.start_checkpoint)
    if meta.get("version")!=prev.VERSION or meta.get("epoch")!=1 or meta.get("arm")!="verbs" or meta.get("signature")!=dict(psig,arm="verbs"):
        raise ValueError("expected matching v0794 verbs epoch 1")
    if model.config!=ref.config or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
        raise ValueError("architecture/tokenizer mismatch")
    # Keep all article and predicate supplements, and a matched subset of
    # the first 3072 bilingual foundation replay rows.
    base=[(x,y) for x,y,_ in seq]
    replay=[]
    for i,lang in enumerate(PROMPTS):
        p=tok.prompt(PROMPTS[lang])
        choices=[(x,y) for x,y in base[:2*prior.REPLAY] if x[:len(p)]==p]
        replay.extend(random.Random(800100+i).sample(choices,REPLAY_PER_LANGUAGE))
    replay.extend(base[2*prior.REPLAY:])
    all_train={key(r["text"]) for r in rows["train"]}|known
    all_train.update(key(tok.decode([t for t in y if t>=RESERVED])) for _,y in base)
    held={key(r["text"]) for s in ("valid","old_valid") for r in rows[s]}
    held.update(key(t) for p in (*dev,*new_dev,*prior.DEV) for t in (p.good,p.bad))
    held.update(key(r["text"]) for r in pinfo["holdout"])
    devkeys={key(t) for bank in DEV.values() for q in bank for t in q}
    held|=devkeys
    train=[]
    test=[]
    for lang in PROMPTS:
        for c1,t1,c2,t2 in TRAIN[lang]:
            for c,t in ((c1,t1),(c2,t2)):
                # Entire context-target pair and targets must be distinct
                # from existing development sentences. Common standalone
                # training phrases may have been encountered before.
                if {key(c),key(t),key(c+" "+t)} & held:
                    continue
                if eligible(tok,lang,c,t,model.config.context):
                    train.append({"lang":lang,"context":c,"target":t})
        for c1,t1,c2,t2 in DEV[lang]:
            if len({key(c1),key(c2),key(t1),key(t2)})!=4:
                continue
            # Exclude exact historical train components and any exact overlap
            # with the authored training bank. No semantic-disjoint guarantee.
            newkeys={key(t) for bank in TRAIN.values() for q in bank for t in q}
            if {key(c1),key(c2),key(t1),key(t2)} & (all_train|newkeys):
                continue
            if all(eligible(tok,lang,c,t,model.config.context) for c in (c1,c2) for t in (t1,t2)):
                test.append({"lang":lang,"contexts":[c1,c2],"targets":[t1,t2]})
    if min(sum(r["lang"]==l for r in train) for l in PROMPTS)<20:
        raise ValueError("insufficient encodable context training pairs")
    if min(sum(r["lang"]==l for r in test) for l in PROMPTS)<2:
        raise ValueError("insufficient held-out paired contexts; inspect tokenizer and exact exclusions")
    # Balance languages after filtering.
    n=min(sum(r["lang"]==l for r in train) for l in PROMPTS)
    train=[r for l in PROMPTS for r in random.Random(800200).sample([r for r in train if r["lang"]==l],n)]
    curricula={}
    for arm in ARMS:
        extra=[continuation(tok,r["lang"],r["context"] if arm=="context" else "",r["target"],model.config.context)
               for r in train]*REPEATS
        curricula[arm]=replay+extra
    for (_,ya),(_,yb) in zip(curricula["control"],curricula["context"]):
        if [t for t in ya if t!=-100]!=[t for t in yb if t!=-100]:
            raise ValueError("target mismatch between arms")
    sig={"version":VERSION,"parent":psig,"start_sha256":digest(a.start_checkpoint),
         "script_sha256":digest(Path(__file__)),"seed":SEED,"batch":BATCH,"lr":LR,
         "replay_noise":NOISE,"context_repeats":REPEATS,"replay_count":len(replay),
         "train_sha256":bank_digest(train),"dev_sha256":bank_digest(test),
         "train_count":len(curricula["control"])}
    info={"train":train,"dev":test,"train_unique_by_language":dict(Counter(r["lang"] for r in train)),
          "dev_pairs_by_language":dict(Counter(r["lang"] for r in test)),
          "replay_count":len(replay),"train_count":len(curricula["control"]),
          "target_tokens":{a:sum(sum(t!=-100 for t in y) for _,y in s) for a,s in curricula.items()},
          "limitations":"Small authored pilot, repeated examples, exact exclusions only; no broad world-knowledge claim. Control and context arms share targets, not input token counts. Sealed test not read."}
    return model,tok,meta,groups,dev,new_dev,all_train,rows,curricula,sig,info,pinfo

def score_context(model,tok,lang,c,t):
    import torch
    x,y=continuation(tok,lang,c,t,model.config.context)
    xx=torch.tensor([x],dtype=torch.long)
    yy=torch.tensor(y,dtype=torch.long)
    m=yy.ne(-100)
    with torch.inference_mode():
        lp=model(xx)[0].log_softmax(-1)
        vals=lp[m].gather(-1,yy[m].unsqueeze(-1)).squeeze(-1)
    return float(vals.sum())

def context_probe(model,tok,dev):
    model.eval()
    out={}
    for lang in PROMPTS:
        cases=[]
        for r in dev:
            if r["lang"]!=lang:
                continue
            c1,c2=r["contexts"]; t1,t2=r["targets"]
            a=score_context(model,tok,lang,c1,t1)
            b=score_context(model,tok,lang,c1,t2)
            c=score_context(model,tok,lang,c2,t1)
            d=score_context(model,tok,lang,c2,t2)
            # Difference of differences: identical targets under both
            # contexts cancel their unconditional length/frequency bias.
            margin=(a-b)+(d-c)
            cases.append({"contexts":[c1,c2],"targets":[t1,t2],"scores":[a,b,c,d],
                          "paired_margin":margin,"paired_win":margin>0,
                          "choice_wins":int(a>b)+int(d>c)})
        out[lang]={"n":len(cases),"paired_wins":sum(r["paired_win"] for r in cases),
                   "mean_paired_margin":sum(r["paired_margin"] for r in cases)/len(cases),
                   "choice_wins":sum(r["choice_wins"] for r in cases),"details":cases}
    return out

def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seqs,sig,info,pinfo=p
    out=a.output_dir/a.arm
    out.mkdir(parents=True,exist_ok=True)
    if (out/"epoch_01.pt").exists():
        raise ValueError("existing checkpoint; use new output")
    rng=random.Random(800300)
    noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) if i<info["replay_count"] else (x,y)
           for i,(x,y) in enumerate(seqs[a.arm])]
    torch.manual_seed(SEED)
    loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                      generator=torch.Generator().manual_seed(SEED+1))
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    print(json.dumps({"arm":a.arm,"signature":sig,"steps":len(loader)},ensure_ascii=False),flush=True)
    model.train()
    total=count=0
    for step,(x,y) in enumerate(loader,1):
        opt.zero_grad(set_to_none=True)
        loss=model.loss(x,y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        n=int(y.ne(-100).sum())
        total+=float(loss.detach())*n
        count+=n
        if step%50==0:
            print(json.dumps({"arm":a.arm,"step":step,"steps":len(loader),"train_nll":total/count}),flush=True)
    result={"arm":a.arm,**metrics(model,tok,groups,dev),
            "new_diagnostics":pair_scores(model,tok,new_dev),
            "context_probe":context_probe(model,tok,info["dev"]),
            "train_nll":total/count,"steps":len(loader)}
    print(json.dumps(result,ensure_ascii=False),flush=True)
    save_checkpoint(out/"epoch_01.pt",model,tok,dict(meta,version=VERSION,arm=a.arm,epoch=1,signature=dict(sig,arm=a.arm)))
    write_json(out/"metrics_01.json",result)
    print("Training finished:",out,flush=True)

def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seqs,sig,info,pinfo=p
    models=[("reference",model)]
    for arm in ARMS:
        m,ct,md=load_checkpoint(a.output_dir/arm/"epoch_01.pt")
        if md.get("signature")!=dict(sig,arm=arm) or md.get("epoch")!=1 or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
            raise ValueError("checkpoint mismatch "+arm)
        models.append((arm,m))
    rng=random.Random(76091)
    samples={}
    for lang in PROMPTS:
        group=[r for r in rows["valid"] if r["lang"]==lang and UNK not in tok.encode(r["text"])]
        samples[lang]=rng.sample(group,min(64,len(group)))
    fixed={l:list(dict.fromkeys((*prior.PREFIXES[l],*prior.NEW_PREFIXES[l]))) for l in PROMPTS}
    fresh={l:[c+" " for r in info["dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
    results=[]
    review=[]
    for name,m in models:
        mk=known|{key(r["target"]) for r in info["train"]} if name!="reference" else known
        rec=prior.generation(m,tok,mk,fixed,((0.,42),(.8,2026)))
        extra=prior.generation(m,tok,mk,fresh,((0.,42),(.8,80001),(.8,80002)))
        result={"model":name,**metrics(m,tok,groups,dev),
                "new_diagnostics":pair_scores(m,tok,new_dev),
                "article_by_correct_form":prior.article_scores(m,tok,dev),
                "predicate_probe":prev.probe(m,tok,pinfo["holdout"]),
                "context_probe":context_probe(m,tok,info["dev"]),
                "generation":prior.summarize_groups(rec),
                "context_generation":prior.summarize_groups(extra),
                "validation_rollouts":{l:rollout_audit(m,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=rec,context_records=extra))
        review.extend((name,r) for r in extra)
    write_json(a.output_dir/"compare_epoch_01.json",{"results":results,"signature":sig,
               "curriculum":info,"sealed_test_read":False})
    random.Random(80099).shuffle(review)
    blind=[]
    mapping={}
    for i,(name,r) in enumerate(review):
        ident=f"R{i:03d}"
        mapping[ident]={"model":name,"seed":r["seed"],"temperature":r["temperature"]}
        blind.append({"id":ident,"lang":r["lang"],"context":r["prefix"],
                      "continuation":tok.decode(r["generated_token_ids"]),
                      "grammar_ok":None,"complete":None,"context_appropriate":None,"natural":None})
    write_json(a.output_dir/"blind_review_01.json",blind)
    write_json(a.output_dir/"blind_key_01.json",mapping)
    print("Reports saved:",a.output_dir,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--v078-checkpoint",type=Path,default=prior.V078_START)
    p.add_argument("--v0792-checkpoint",type=Path,default=prior.START)
    p.add_argument("--v0793-checkpoint",type=Path,default=prev.START)
    p.add_argument("--start-checkpoint",type=Path,default=START)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.set_defaults(per_language=2500,author_cap=.15,mine_per_language=128)
    a=p.parse_args()
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode=="prepare":
        info=prepared[-2]
        write_json(a.output_dir/"curricula.json",info)
        print(json.dumps({k:v for k,v in info.items() if k not in ("train","dev")},ensure_ascii=False),flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)

if __name__=="__main__":
    main()
