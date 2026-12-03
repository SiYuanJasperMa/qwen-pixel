"""Paired case and source-image-cluster statistics on complete frozen outcomes."""
import collections
import math
import random


def mcnemar_exact(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.


def cluster_sign_exact(differences):
    values=[abs(v) for v in differences if v]
    observed=abs(sum(differences));counts={0:1}
    for value in values:
        next_counts=collections.Counter()
        for total,count in counts.items():
            next_counts[total+value]+=count;next_counts[total-value]+=count
        counts=next_counts
    return sum(count for total,count in counts.items() if abs(total)>=observed)/2**len(values)


def quantile(values,q):
    values=sorted(values);p=(len(values)-1)*q;lo=math.floor(p);hi=math.ceil(p)
    return values[lo]+(values[hi]-values[lo])*(p-lo)


def paired(tasks,model,reference,repetitions=10000,seed=2718):
    ids=[t['id'] for t in tasks]
    if len(ids)!=len(set(ids)) or set(model)!=set(ids) or set(reference)!=set(ids):
        raise ValueError('Paired statistics require all the same unique case IDs')
    if any(type(model[i]) is not bool or type(reference[i]) is not bool for i in ids):
        raise ValueError('Unknown outcomes cannot become paired failures')
    clusters=collections.defaultdict(list)
    for task in tasks:clusters[task['source_sha256']].append(task['id'])
    weights=[len(v) for v in clusters.values()]
    successes=[sum(model[i] for i in v) for v in clusters.values()]
    deltas=[sum(model[i]-reference[i] for i in values) for values in clusters.values()]
    b=sum(model[i] and not reference[i] for i in ids);c=sum(reference[i] and not model[i] for i in ids)
    rng=random.Random(seed);samples=[];rates=[]
    for _ in range(repetitions):
        draw=[rng.randrange(len(weights)) for _ in weights]
        samples.append(sum(deltas[i] for i in draw)/sum(weights[i] for i in draw))
        rates.append(sum(successes[i] for i in draw)/sum(weights[i] for i in draw))
    return {'status':'paired_verified','unique_cases':len(ids),'source_image_clusters':len(clusters),
        'reference_success':sum(reference.values()),'model_success':sum(model.values()),
        'model_only_success':b,'reference_only_success':c,'difference':(b-c)/len(ids),
        'mcnemar_exact_two_sided_p':mcnemar_exact(b,c),
        'source_image_cluster_exact_two_sided_p':cluster_sign_exact(deltas),
        'nonzero_image_clusters':sum(d!=0 for d in deltas),
        'paired_cluster_bootstrap_difference_ci95':[quantile(samples,.025),quantile(samples,.975)],
        'model_source_cluster_bootstrap_ci95':[quantile(rates,.025),quantile(rates,.975)],
        'cluster_bootstrap_repetitions':repetitions,'cluster_bootstrap_seed':seed}


def holm(values):
    result={};last=0.
    ordered=sorted(values.items(),key=lambda kv:kv[1])
    for i,(name,p) in enumerate(ordered):
        last=max(last,min(1.,p*(len(ordered)-i)));result[name]=last
    return result
