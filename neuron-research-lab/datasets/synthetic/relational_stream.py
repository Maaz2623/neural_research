"""Synthetic continual relational stream with repeats, revisions and noise."""
import itertools
import numpy as np

def make_episode(seed,contexts=3,subjects=6,relations=2,values=12,updates=36,
                 probabilities=(0.40,0.35,0.25)):
    rng=np.random.default_rng(seed);slots=list(itertools.product(range(contexts),range(subjects),range(relations)))
    truth={slot:int(rng.integers(values)) for slot in slots};history={slot:[val] for slot,val in truth.items()};events=[]
    for slot in rng.permutation(len(slots)):
        c,s,r=slots[int(slot)];events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':truth[(c,s,r)],'group':'initial'})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'initial'})
    for _ in range(updates):
        slot=slots[int(rng.integers(len(slots)))];c,s,r=slot;choice=float(rng.random())
        if choice<probabilities[0]:
            observed=truth[slot];group='redundant';events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':observed,'group':group})
            events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':group})
        elif choice<probabilities[0]+probabilities[1]:
            old=truth[slot]
            if len(history[slot])>1 and rng.random()<0.25: new=history[slot][-2]
            else:
                choices=[v for v in range(values) if v!=old];new=int(rng.choice(choices))
            # A true change is presented twice consecutively, enabling event confirmation.
            for _rep in range(2):events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':new,'group':'revision'})
            truth[slot]=new;history[slot].append(new)
            events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':new,'group':'revision'})
        else:
            old=truth[slot];choices=[v for v in range(values) if v!=old];noise=int(rng.choice(choices))
            events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':noise,'group':'noise'})
            events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':old,'group':'noise'})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'final'})
    return events

def make_episode_delayed(seed,contexts=3,subjects=6,relations=2,values=12,updates=36,
                         probabilities=(0.40,0.35,0.25),block_size=4):
    """V2 protocol: interleave several relation events before querying any of them."""
    rng=np.random.default_rng(seed);slots=list(itertools.product(range(contexts),range(subjects),range(relations)))
    truth={slot:int(rng.integers(values)) for slot in slots};history={slot:[val] for slot,val in truth.items()};events=[]
    for idx in rng.permutation(len(slots)):
        c,s,r=slots[int(idx)];events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':truth[(c,s,r)],'group':'initial'})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'initial'})
    remaining=updates
    while remaining:
        n=min(block_size,remaining);selected=[slots[int(i)] for i in rng.choice(len(slots),size=n,replace=False)];pending_queries=[]
        for slot in selected:
            c,s,r=slot;choice=float(rng.random())
            if choice<probabilities[0]:
                group='redundant';observed=truth[slot]
                events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':observed,'group':group})
            elif choice<probabilities[0]+probabilities[1]:
                group='revision';old=truth[slot]
                if len(history[slot])>1 and rng.random()<0.25:new=history[slot][-2]
                else:new=int(rng.choice([v for v in range(values) if v!=old]))
                for _ in range(2):events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':new,'group':group})
                truth[slot]=new;history[slot].append(new)
            else:
                group='noise';old=truth[slot];noise=int(rng.choice([v for v in range(values) if v!=old]))
                events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':noise,'group':group})
            pending_queries.append((slot,group))
        # Query after a batch of four unrelated facts; do not expose the answer as the immediately preceding event.
        rng.shuffle(pending_queries)
        for slot,group in pending_queries:
            c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':group})
        remaining-=n
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'final'})
    return events

def make_episode_single_revision(seed,contexts=3,subjects=6,relations=2,values=12,updates=36,
                                probabilities=(0.30,0.45,0.25),block_size=4):
    """Delayed queries, but every real revision is a single observation.

    This removes the duplicate-confirmation cue used by delayed_queries_v2.
    Noise remains a single contradictory observation. The two event types are
    intentionally observationally indistinguishable to a rule without context.
    """
    rng=np.random.default_rng(seed);slots=list(itertools.product(range(contexts),range(subjects),range(relations)))
    truth={slot:int(rng.integers(values)) for slot in slots};history={slot:[val] for slot,val in truth.items()};events=[]
    for idx in rng.permutation(len(slots)):
        c,s,r=slots[int(idx)];events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':truth[(c,s,r)],'group':'initial'})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'initial'})
    remaining=updates
    while remaining:
        n=min(block_size,remaining);selected=[slots[int(i)] for i in rng.choice(len(slots),size=n,replace=False)];pending_queries=[]
        for slot in selected:
            c,s,r=slot;choice=float(rng.random());old=truth[slot]
            if choice<probabilities[0]:
                group='redundant';observed=old
            elif choice<probabilities[0]+probabilities[1]:
                group='revision';observed=int(rng.choice([v for v in range(values) if v!=old]))
                truth[slot]=observed;history[slot].append(observed)
            else:
                group='noise';observed=int(rng.choice([v for v in range(values) if v!=old]))
            events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':observed,'group':group})
            pending_queries.append((slot,group))
        rng.shuffle(pending_queries)
        for slot,group in pending_queries:
            c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':group})
        remaining-=n
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'final'})
    return events

def make_episode_repeated_evidence(seed,contexts=3,subjects=6,relations=2,values=12,updates=108,
                                  probabilities=(0.30,0.35,0.35)):
    """Online relational stream; queries occur only after all updates.

    True revisions persist and may receive later redundant observations.
    Noise changes only the observation, so subsequent redundant observations
    tend to support the previous stable relation instead.
    """
    rng=np.random.default_rng(seed);slots=list(itertools.product(range(contexts),range(subjects),range(relations)))
    truth={slot:int(rng.integers(values)) for slot in slots};events=[]
    for idx in rng.permutation(len(slots)):
        c,s,r=slots[int(idx)];events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':truth[(c,s,r)],'group':'initial'})
    for _ in range(updates):
        slot=slots[int(rng.integers(len(slots)))];c,s,r=slot;choice=float(rng.random());old=truth[slot]
        if choice<probabilities[0]:
            group='redundant';observed=old
        elif choice<probabilities[0]+probabilities[1]:
            group='revision';observed=int(rng.choice([v for v in range(values) if v!=old]));truth[slot]=observed
        else:
            group='noise';observed=int(rng.choice([v for v in range(values) if v!=old]))
        events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':observed,'group':group})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'final'})
    return events

def make_episode_switching_noise(seed,contexts=3,subjects=6,relations=2,values=12,updates=108,
                                 revision_probability=0.35,noise_rates=(0.05,0.50),switch_fraction=0.5):
    """Continuous stream with a mid-episode shift in transient noise rate."""
    rng=np.random.default_rng(seed);slots=list(itertools.product(range(contexts),range(subjects),range(relations)))
    truth={slot:int(rng.integers(values)) for slot in slots};events=[]
    for idx in rng.permutation(len(slots)):
        c,s,r=slots[int(idx)];events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':truth[(c,s,r)],'group':'initial'})
    switch=int(updates*switch_fraction)
    for t in range(updates):
        noise=float(noise_rates[0] if t<switch else noise_rates[1]);redundant=1-revision_probability-noise
        if redundant<0:raise ValueError('noise + revision exceeds 1')
        slot=slots[int(rng.integers(len(slots)))];c,s,r=slot;choice=float(rng.random());old=truth[slot]
        if choice<redundant:group='redundant';observed=old
        elif choice<redundant+revision_probability:
            group='revision';observed=int(rng.choice([v for v in range(values) if v!=old]));truth[slot]=observed
        else:group='noise';observed=int(rng.choice([v for v in range(values) if v!=old]))
        events.append({'kind':'observe','context':c,'subject':s,'relation':r,'value':observed,'group':group,'phase':'before' if t<switch else 'after'})
    for slot in slots:
        c,s,r=slot;events.append({'kind':'query','context':c,'subject':s,'relation':r,'value':truth[slot],'group':'final'})
    return events

def corrupt_relation_keys(events,seed,probability,contexts,subjects,relations):
    """Corrupt each key field independently on non-initial observations only.

    Initial bindings and final queries remain clean. Every architecture receives
    the same corrupted observation keys; `key_corrupted_fields` is metadata and
    is not consumed by model interfaces.
    """
    if not 0.<=probability<1.:raise ValueError('key corruption probability must be in [0, 1)')
    rng=np.random.default_rng(seed);limits=(contexts,subjects,relations);names=('context','subject','relation')
    for event in events:
        if event['kind']!='observe' or event.get('group')=='initial' or probability==0.:
            continue
        changed=[]
        for name,limit in zip(names,limits):
            if rng.random()<probability:
                old=int(event[name]);new=int(rng.integers(limit-1));new+=int(new>=old)
                event[name]=new;changed.append(name)
        event['key_corrupted_fields']=changed
    return events

def encode_event(event,contexts,subjects,relations,values):
    x=np.zeros(2+contexts+subjects+relations+values,dtype=np.float32)
    x[0 if event['kind']=='observe' else 1]=1.0;offset=2
    x[offset+event['context']]=1.0;offset+=contexts
    x[offset+event['subject']]=1.0;offset+=subjects
    x[offset+event['relation']]=1.0;offset+=relations
    if event['kind']=='observe':x[offset+event['value']]=1.0
    return x

def encode_episode(events,contexts=3,subjects=6,relations=2,values=12,length=None):
    xs=np.stack([encode_event(e,contexts,subjects,relations,values) for e in events])
    ys=np.full((len(events),),-100,dtype=np.int64);groups=np.full((len(events),),-1,dtype=np.int64)
    group_ids={'initial':0,'redundant':1,'revision':2,'noise':3,'final':4}
    for i,e in enumerate(events):
        if e['kind']=='query':ys[i]=e['value'];groups[i]=group_ids[e['group']]
    if length is not None and len(events)<length:
        xs=np.pad(xs,((0,length-len(events)),(0,0)));ys=np.pad(ys,(0,length-len(events)),constant_values=-100);groups=np.pad(groups,(0,length-len(events)),constant_values=-1)
    return xs,ys,groups
