"""v0.7.9.4: matched predicate-target loss experiment.

Both arms start from v0793 B and receive exactly the same replay and
annotated natural training sentences. Only B adds a predicate-token CE
term. No forced decoding, answer lookup, or evaluation target training.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example, RESERVED, UNK, EOS, PAD
from papiti_lm.grammar_curriculum import Pair
from scripts.train_papiti_foundation import PROMPTS, digest, key
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, NOISE, SEED, metrics
from scripts.train_papiti_v077 import bank_digest, prefix_of
from scripts.train_papiti_grammar import pair_scores
from scripts.audit_papiti_v075 import rollout_audit
from scripts import train_papiti_v0793 as prev

VERSION = "v0.7.9.4-predicate-focus"
OUT = Path("artifacts/papiti_v0794_verbs")
START = prev.OUT/"completion"/"epoch_01.pt"
ARMS = ("control","verbs")
LR = .00003
AUX_WEIGHT = .25
SUPPLEMENT = 256

# Conservative surface forms for marking existing authentic training text.
# These are training-time annotations, not a grammar parser or output filter.
EN_SUBJECT = re.compile(r"^(?:I|You|He|She|We|They|It|(?:The|A|An|My|Our|His|Her|Their) [A-Za-z]+(?: [A-Za-z]+){0,1})$",re.I)
EN_VERBS = set("""am is are was were has have had do does did can could will would should must
went came saw made took gave got found knew thought left felt bought brought kept
stood sat ran ate drank wrote read said told began met heard slept spoke became
walk walks walked run runs eat eats drink drinks write writes reads speak speaks
open opens opened close closes closed look looks looked wait waits waited work works
worked play plays played live lives lived like likes liked love loves loved
want wants wanted need needs needed help helps helped call calls called
ask asks asked answer answers answered start starts started stop stops stopped
learn learns learned study studies studied move moves moved carry carries carried
wash washes washed clean cleans cleaned cook cooks cooked watch watches watched
listen listens listened smile smiles smiled laugh laughs laughed arrive arrives arrived
leave leaves return returns returned turn turns turned sit sits stand stands
sleep sleeps go goes come comes see sees take takes give gives find finds
use uses used remember remembers remembered forget forgets forgot understand understands
know knows think thinks believe believes believed feel feels buy buys sell sells sold
drive drives drove put puts bring brings send sends sent meet meets hear hears
enjoy enjoys enjoyed teach teaches taught finish finishes finished choose chooses chose""".split())
KO_END = re.compile(r"(?:먹|마시|읽|쓰|가|오|걷|걸|뛰|달리|앉|서|눕|자|일어나|보|듣|들|말하|묻|물|대답하|열|닫|찾|만나|주|받|사|팔|만들|배우|가르치|공부하|일하|기다리|웃|울|쉬|놀|타|내리|올라가|내려가|시작하|끝내|준비하|정리하|씻|닦|요리하|옮기|놓|넣|꺼내|돌아가|돌아오|생각하|좋아하|사랑하|기억하|이해하|도와주|도착하|출발하|살|살아|잡|잡아|펴|접|입|벗|신|그리|찍|세우|켜|끄|불|부르|심|피|내|보내|연습하|설명하|지나가|고치|섞|끓이|따르|떠나|머무르)(?:(?:다|는다|ㄴ다|았다|었다|였다|했다|갔다|왔다|았어|었어|했어|아요|어요|해요|습니다|ㅂ니다|겠습니다|겠다|았어요|었어요|했어요|아|어|해))$")
KO_CONTRACTED = set("""갔다 왔다 했다 봤다 줬다 샀다 썼다 폈다 껐다 켰다
봤어요 갔어요 왔어요 했어요 줬어요 샀어요 썼어요 폈어요 껐어요 켰어요
간다 온다 한다 본다 준다 산다 쓴다 편다 끈다 켠다
먹는다 읽는다 듣는다 걷는다 뛰었다 달렸다 불렀다 그렸다 들었다
열었다 닫았다 만났다 만들었다 기다렸다 배웠다 가르쳤다
보냈다 도왔다 깨웠다 일어났다 도착했다 출발했다 돌아왔다
마셨다 씻었다 닦았다 앉았다 잡았다 입었다 벗었다 신었다
찾았다 웃었다 울었다 놀았다 쉬었다 탔다 내렸다 끝냈다
설명했다 공부했다 일했다 준비했다 정리했다 기억했다 이해했다
좋아했다 사랑했다 생각했다 말했다 대답했다 물었다""".split())
# Explicitly annotated original fallback/rehearsal sentences; no test nouns
# or previously observed failure prompts are used.
AUTHORED = {
 "en": (
 ("The courier","delivered","the parcel before noon."),
 ("My cousin","washed","the dishes after lunch."),
 ("The rabbit","hopped","under the wooden fence."),
 ("A sparrow","landed","on the roof."),
 ("The nurse","checked","the patient's temperature."),
 ("Our team","finished","the exercise before sunset."),
 ("The shopkeeper","counted","the coins in the drawer."),
 ("Her uncle","fixed","the broken handle."),
 ("The puppy","chased","a falling leaf."),
 ("The wind","shook","the branches."),
 ("A cyclist","crossed","the narrow bridge."),
 ("The chef","chopped","the onions carefully."),
 ("The painter","mixed","two shades of green."),
 ("The child","drew","a circle on the paper."),
 ("The passengers","waited","outside the terminal."),
 ("The horse","pulled","the cart along the road."),
 ("The kettle","whistled","on the stove."),
 ("The farmer","gathered","the eggs at dawn."),
 ("A student","borrowed","a dictionary."),
 ("The workers","lifted","the heavy crate together."),
 ("The dog","slept","beside the fireplace."),
 ("The visitors","entered","through the side door."),
 ("The rain","filled","the shallow ditch."),
 ("The pilot","checked","the instruments."),
 ("The snow","covered","the rooftops."),
 ("The fox","hid","among the bushes."),
 ("The tailor","sewed","a button onto the coat."),
 ("The volunteers","sorted","the donated clothes."),
 ("The drummer","practiced","a simple rhythm."),
 ("The train","slowed","before the crossing."),
 ("The ants","carried","crumbs to their nest."),
 ("The teacher","explained","the new rule."),
 ),
 "ko": (
 ("동생은 우유를","마셨다","."), ("아버지는 창문을","닫았다","."),
 ("아이들은 종이배를","접었다","."), ("할아버지는 편지를","읽었다","."),
 ("강아지는 마당에서","뛰었다","."), ("친구는 의자에","앉았다","."),
 ("학생들은 노래를","불렀다","."), ("누나는 머리를","감았다","."),
 ("선생님은 문제를","설명했다","."), ("새는 가지 위에","앉았다","."),
 ("그는 약속 시간을","기억했다","."), ("우리는 저녁을","준비했다","."),
 ("동생은 공을","잡았다","."), ("어머니는 꽃을","심었다","."),
 ("아이들은 운동장에서","달렸다","."), ("그녀는 가방을","열었다","."),
 ("나는 종이를","접었다","."), ("우리는 함께 길을","걸었다","."),
 ("친구는 물건을","찾았다","."), ("그는 가게에서 우유를","샀다","."),
 ("나는 옷을","정리했다","."), ("동생은 그림을","그렸다","."),
 ("그녀는 컵을","씻었다","."), ("학생은 이름을","썼다","."),
 ("아버지는 책을","꺼냈다","."), ("친구는 버스를","탔다","."),
 ("우리는 문 앞에서","기다렸다","."), ("그는 상자를","옮겼다","."),
 ("아이들은 음악을","들었다","."), ("나는 불을","켰다","."),
 ("그녀는 손을","닦았다","."), ("동생은 신발을","신었다","."),
 ),
}
# Holdout prompts, distinct from authored subjects and prior development.
# Verbs are not globally held out: transfer to novel subject/context is tested.
HOLDOUT = {
 "en": (
 ("The dentist ","examined"," the patient's teeth."),
 ("The whale ","swam"," across the bay."),
 ("The photographer ","adjusted"," the lens."),
 ("The orchestra ","played"," a quiet melody."),
 ("The climber ","reached"," the ledge."),
 ("The plumber ","replaced"," the leaking pipe."),
 ("The librarian's assistant ","stacked"," the magazines."),
 ("A migrating goose ","flew"," over the marsh."),
 ),
 "ko": (
 ("등대지기는 불을 ","켰다","."),
 ("탐험가는 지도를 ","펼쳤다","."),
 ("어부는 그물을 ","당겼다","."),
 ("간호사는 환자의 이름을 ","불렀다","."),
 ("기자는 수첩에 내용을 ","적었다","."),
 ("택배 기사는 초인종을 ","눌렀다","."),
 ("합창단은 노래를 ","불렀다","."),
 ("목수는 나무를 ","잘랐다","."),
 ),
}

def natural_span(lang,text):
    if lang=="en":
        # Only a short explicit subject followed by a known verb. Ambiguous
        # noun/verb forms remain possible, so audit the exported annotations.
        for m in re.finditer(r"[A-Za-z]+",text):
            if m.group().lower() not in EN_VERBS:
                continue
            if EN_SUBJECT.fullmatch(text[:m.start()].strip()) and m.end()<len(text):
                return m.start(),m.end()
    else:
        m=re.search(r"([가-힣]+)[.!?]$",text)
        if m and m.start()>0 and (KO_END.fullmatch(m.group(1)) or m.group(1) in KO_CONTRACTED):
            return m.start(1),m.end(1)
    return None

def focus_mask(tok,text,span,lang,context):
    """Align using actual BPE pieces, including tokens spanning punctuation."""
    x,y=tok.sequence(Example("predicate",PROMPTS[lang],text),context)
    ids=tok.encode(text)
    offset=len(tok.prompt(PROMPTS[lang]))-1
    mask=[False]*len(y)
    pos=0
    for i,t in enumerate(ids):
        piece=tok.decode([t])
        end=pos+len(piece)
        if pos<span[1] and end>span[0]:
            mask[offset+i]=True
        pos=end
    if pos!=len(text) or tok.decode(ids)!=text or not any(mask):
        raise ValueError("predicate token alignment failed")
    if any(m and t<RESERVED for m,t in zip(mask,y)):
        raise ValueError("predicate focus contains reserved token")
    return x,y,mask

def prepare(a):
    from papiti_lm.model import load_checkpoint
    pa=argparse.Namespace(**vars(a))
    pa.start_checkpoint=a.v0792_checkpoint
    ref,tok,_,groups,dev,new_dev,known,rows,seqs,psig,pinfo=prev.prepare(pa)
    model,ct,meta=load_checkpoint(a.start_checkpoint)
    if meta.get("version")!=prev.VERSION or meta.get("arm")!="completion" or meta.get("epoch")!=1 or meta.get("signature")!=dict(psig,arm="completion"):
        raise ValueError("expected matching v0793 completion epoch 1")
    if model.config!=ref.config or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
        raise ValueError("checkpoint architecture/tokenizer mismatch")
    base=seqs["completion"]
    # Exact and first-two-word quarantine for new additions. Earlier replay
    # is inherited unchanged. The sealed test is not evaluated or read here.
    held={key(r["text"]) for s in ("valid","old_valid") for r in rows[s]}
    held.update(key(t) for p in (*dev,*new_dev,*prev.DEV) for t in (p.good,p.bad))
    train_keys={key(r["text"]) for r in rows["train"]}
    old_keys={key(tok.decode([t for t in y if t>=RESERVED])) for _,y in base}
    held_stems={l:{key(prefix_of(t)) for p in (*dev,*new_dev,*prev.DEV)
                   if p.lang==l for t in (p.good,p.bad)}
                |{key(prefix_of(t)) for t in (*prev.PREFIXES[l],*prev.NEW_PREFIXES[l],*prev.FRESH[l])}
                |{key(prefix_of(r["text"])) for s in ("valid","old_valid") for r in rows[s] if r["lang"]==l}
                |{key(prefix_of(p)) for p,_,_ in HOLDOUT[l]} for l in PROMPTS}
    holdout=[]
    for lang,triples in HOLDOUT.items():
        for prefix,verb,tail in triples:
            text=prefix+verb+tail
            held.add(key(text))
            if key(text) in train_keys|old_keys|known or UNK in tok.encode(text):
                continue
            if tok.encode(text)[:len(tok.encode(prefix))]!=tok.encode(prefix):
                continue
            if len(tok.prompt(PROMPTS[lang]))+len(tok.encode(text))>model.config.context:
                continue
            holdout.append({"lang":lang,"prefix":prefix,"verb":verb,"text":text})
    if min(sum(r["lang"]==l for r in holdout) for l in PROMPTS)<4:
        raise ValueError("insufficient encodable independent predicate probes")
    records=[]
    selected=[]
    used=set(old_keys)|held
    def eligible(lang,text):
        return (key(text) not in used and key(prefix_of(text)) not in held_stems[lang]
                and UNK not in tok.encode(text)
                and 3<=len(text.split())<=20
                and len(tok.prompt(PROMPTS[lang]))+len(tok.encode(text))<=model.config.context)
    for i,lang in enumerate(PROMPTS):
        pool=[]
        for r in rows["train"]:
            if r["lang"]!=lang:
                continue
            text=r["text"].strip()
            if not eligible(lang,text) or not text.endswith((".","!","?")):
                continue
            span=natural_span(lang,text)
            if span and not re.search(r"\b(?:Tom|Mary)\b",text,re.I) and not (lang=="ko" and ("톰" in text or "메리" in text)):
                pool.append((text,span,str(r["id"]),"natural"))
        rng=random.Random(794100+i)
        rng.shuffle(pool)
        stems=Counter()
        count=0
        # Use the small manually authored bank when encodable and disjoint.
        authored=[]
        for pre,verb,tail in AUTHORED[lang]:
            text=pre+" "+verb+(" "+tail if lang=="en" else tail)
            if key(text) not in train_keys and eligible(lang,text):
                authored.append((text,(len(pre)+1,len(pre)+1+len(verb)),None,"authored"))
        for text,span,source_id,source in authored+pool:
            stem=key(prefix_of(text))
            if not eligible(lang,text) or stems[stem]>=4:
                continue
            x,y,mask=focus_mask(tok,text,span,lang,model.config.context)
            used.add(key(text))
            stems[stem]+=1
            count+=1
            records.append({"lang":lang,"text":text,"verb":text[span[0]:span[1]],
                            "span":list(span),"source":source,"id":source_id,"focus_tokens":sum(mask)})
            selected.append((x,y,mask))
            if count==SUPPLEMENT:
                break
        if count!=SUPPLEMENT:
            raise ValueError(f"insufficient annotated {lang} rows: {count}/{SUPPLEMENT}")
    seq=[(x,y,[False]*len(y)) for x,y in base]+selected
    sig={"version":VERSION,"parent":psig,"start_sha256":digest(a.start_checkpoint),
         "script_sha256":digest(Path(__file__)),"seed":SEED,"lr":LR,"batch":BATCH,"noise_rate":NOISE,
         "aux_weight":AUX_WEIGHT,"supplement_sha256":bank_digest(records),
         "holdout_sha256":bank_digest(holdout),"train_count":len(seq)}
    info={"supplements":records,"holdout":holdout,
          "source_counts":dict(Counter(r["lang"]+"/"+r["source"] for r in records)),
          "focus_tokens":sum(r["focus_tokens"] for r in records),
          "target_tokens":sum(sum(t!=-100 for t in y) for _,y,_ in seq),
          "limitations":"Natural spans use conservative surface cues, not parsed grammar. Authored spans are explicit. Historical exposure and semantic overlap cannot be ruled out. Same train rows and token budgets, one seed. No new repetition UL in either arm."}
    return model,tok,meta,groups,dev,new_dev,known|old_keys|{key(r["text"]) for r in records},rows,seq,sig,info

def collate(batch):
    import torch
    from papiti_lm.cli import _collate
    x,y=_collate([(x,y) for x,y,_ in batch])
    focus=torch.zeros_like(y,dtype=torch.bool)
    for i,(_,_,m) in enumerate(batch):
        focus[i,:len(m)]=torch.tensor(m,dtype=torch.bool)
    return x,y,focus

def objective(logits,y,focus,weight):
    import torch
    import torch.nn.functional as F
    losses=F.cross_entropy(logits.transpose(1,2),y,ignore_index=-100,reduction="none")
    ce=losses[y.ne(-100)].mean()
    active=focus & y.ne(-100)
    aux=losses[active].mean() if active.any() else ce.new_zeros(())
    return ce+weight*aux,ce,aux

def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seq,sig,info=p
    out=a.output_dir/a.arm
    out.mkdir(parents=True,exist_ok=True)
    if (out/"epoch_01.pt").exists():
        raise ValueError("existing checkpoint; choose a new output directory")
    rng=random.Random(794300)
    noisy=[(corrupt_context(x,y,rng,NOISE)[0],y,m) for x,y,m in seq]
    torch.manual_seed(SEED)
    loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=collate,
                      generator=torch.Generator().manual_seed(SEED+1))
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    weight=AUX_WEIGHT if a.arm=="verbs" else 0.
    sig=dict(sig,arm=a.arm)
    print(json.dumps({"arm":a.arm,"train_count":len(seq),"steps":len(loader),"signature":sig,
                      "source_counts":info["source_counts"],"focus_tokens":info["focus_tokens"]}),flush=True)
    model.train()
    total=count=ft=fc=0
    for step,(x,y,m) in enumerate(loader,1):
        opt.zero_grad(set_to_none=True)
        loss,ce,aux=objective(model(x),y,m,weight)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        n=int(y.ne(-100).sum())
        f=int(m.sum())
        total+=float(ce.detach())*n
        count+=n
        ft+=float(aux.detach())*f
        fc+=f
        if step%50==0:
            print(json.dumps({"arm":a.arm,"step":step,"steps":len(loader),
                              "train_nll":total/count,"focus_nll":ft/fc if fc else None}),flush=True)
    result={**metrics(model,tok,groups,dev),"new_diagnostics":pair_scores(model,tok,new_dev),
            "predicate_probe":probe(model,tok,info["holdout"]),
            "arm":a.arm,"train_nll":total/count,"focus_nll":ft/fc,"focus_tokens":fc,"steps":len(loader)}
    print(json.dumps(result,ensure_ascii=False),flush=True)
    save_checkpoint(out/"epoch_01.pt",model,tok,dict(meta,version=VERSION,arm=a.arm,epoch=1,signature=sig))
    write_json(out/"metrics_01.json",result)
    print("Training finished:",out,flush=True)

def probe(model,tok,holdout):
    """Teacher-forced predicate NLL and premature EOS at the provided prefix.
    First-token preference is not a test of generating the entire verb."""
    import torch
    model.eval()
    result={}
    with torch.inference_mode():
        for lang in PROMPTS:
            entries=[]
            for r in holdout:
                if r["lang"]!=lang:
                    continue
                pre=tok.prompt(PROMPTS[lang])+tok.encode(r["prefix"])
                ids=tok.encode(r["text"])
                k=len(tok.encode(r["prefix"]))
                start=len(r["prefix"])
                end=start+len(r["verb"])
                pos=0
                vi=[]
                for i,t in enumerate(ids):
                    nxt=pos+len(tok.decode([t]))
                    if pos<end and nxt>start:
                        vi.append(i)
                    pos=nxt
                if not vi or vi[0]!=k:
                    raise ValueError("heldout predicate alignment mismatch")
                full=tok.prompt(PROMPTS[lang])+ids
                logp=model(torch.tensor([full],dtype=torch.long))[0].log_softmax(-1)
                off=len(tok.prompt(PROMPTS[lang]))-1
                scores=[float(logp[off+i,ids[i]]) for i in vi]
                eos=float(logp[off+k,EOS])
                entries.append({"prefix":r["prefix"],"verb":r["verb"],"tokens":len(scores),
                                "verb_nll":-sum(scores)/len(scores),"eos_probability":float(logp[off+k,EOS].exp()),
                                "first_token_beats_eos":scores[0]>eos})
            result[lang]={"n":len(entries),"verb_nll":sum(r["verb_nll"]*r["tokens"] for r in entries)/sum(r["tokens"] for r in entries),
                          "mean_eos_probability":sum(r["eos_probability"] for r in entries)/len(entries),
                          "first_token_beats_eos":sum(r["first_token_beats_eos"] for r in entries),
                          "details":entries}
    return result

def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seq,sig,info=p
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
    fixed={l:list(dict.fromkeys((*prev.PREFIXES[l],*prev.NEW_PREFIXES[l]))) for l in PROMPTS}
    fresh={l:[r["prefix"] for r in info["holdout"] if r["lang"]==l] for l in PROMPTS}
    results=[]
    review=[]
    for name,m in models:
        rec=prev.generation(m,tok,known,fixed,((0.,42),(.8,2026)))
        old=prev.generation(m,tok,known,prev.FRESH,((0.,42),(.8,79301),(.8,79302)))
        extra=prev.generation(m,tok,known,fresh,((0.,42),(.8,79401),(.8,79402)))
        result={"model":name,**metrics(m,tok,groups,dev),
                "new_diagnostics":pair_scores(m,tok,new_dev),
                "predicate_probe":probe(m,tok,info["holdout"]),
                "article_by_correct_form":prev.article_scores(m,tok,dev),
                "generation":prev.summarize_groups(rec),"previous_fresh_generation":prev.summarize_groups(old),
                "fresh_generation":prev.summarize_groups(extra),
                "validation_rollouts":{l:rollout_audit(m,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=rec,previous_fresh_records=old,fresh_records=extra))
        review.extend((name,r) for r in rec+old+extra)
    write_json(a.output_dir/"compare_epoch_01.json",{"results":results,"signature":sig,
               "curriculum":info,"sealed_test_read":False,
               "limitations":"Same data and training seed; B changes only the loss. Predicate probes use teacher forcing; inspect blind output for actual grammar and meaning. No independent sealed test."})
    random.Random(79499).shuffle(review)
    blind=[]
    mapping={}
    for i,(name,r) in enumerate(review):
        ident=f"R{i:03d}"
        mapping[ident]={"model":name,"seed":r["seed"],"temperature":r["temperature"]}
        blind.append({"id":ident,"lang":r["lang"],"prefix":r["prefix"],"output":r["output"],
                      "grammar_ok":None,"predicate_ok":None,"complete":None,"coherent":None,"natural":None})
    write_json(a.output_dir/"blind_review_01.json",blind)
    write_json(a.output_dir/"blind_key_01.json",mapping)
    print("Reports saved:",a.output_dir,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--v078-checkpoint",type=Path,default=prev.V078_START)
    p.add_argument("--v0792-checkpoint",type=Path,default=prev.START)
    p.add_argument("--start-checkpoint",type=Path,default=START)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.set_defaults(per_language=2500,author_cap=.15,mine_per_language=128)
    a=p.parse_args()
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode=="prepare":
        info=prepared[-1]
        write_json(a.output_dir/"curricula.json",info)
        print(json.dumps({k:v for k,v in info.items() if k not in ("supplements","holdout")},ensure_ascii=False),flush=True)
        print("Train count:",len(prepared[-3]),"holdout:",dict(Counter(r["lang"] for r in info["holdout"])),flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)

if __name__=="__main__":
    main()
