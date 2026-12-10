"""Dependency-light, auditable inference for the validated Phase 4 two-stage ranker.

Compact coefficients and catalog are exported from the actual sklearn model
trained on the provided Instacart archive, seed 42. This is NOT retraining.
"""
from __future__ import annotations
import base64, zlib, json, math, time
from collections import Counter
from pathlib import Path
import numpy as np
from diagnostics import history_diagnostics

DATA_DIR = Path(__file__).resolve().parent / 'assets'


def unpack(name):
    payload=(DATA_DIR/name).read_text(encoding='ascii')
    return json.loads(zlib.decompress(base64.b85decode(payload)).decode('utf-8'))

class NextBasketEngine:
    def __init__(self,asset_dir=DATA_DIR):
        self.forest=json.loads(zlib.decompress(base64.b85decode((asset_dir/'forest.b85').read_text())).decode())
        data=json.loads(zlib.decompress(base64.b85decode((asset_dir/'catalog.b85').read_text())).decode())
        self.mapping={int(p):i+1 for i,p in enumerate(data['product_ids'])}
        self.inverse={i+1:int(p) for i,p in enumerate(data['product_ids'])}
        self.global_counts={i+1:int(n) for i,n in enumerate(data['counts']) if n>0}
        self.global_top=sorted(self.global_counts,key=lambda i:(-self.global_counts[i],i))
        self.names={int(p):n for p,n in data['names'].items()}
        self.demo={str(uid):b for uid,b in data['profiles'].items()}
        self.max_history_baskets=5
        self.basket_width=20
        self.decay=.7
        self.candidate_budget=50
        self.version='phase4-seed42-hgb-25'

    def candidates_features(self,baskets):
        hb,bw,decay,budget=self.max_history_baskets,self.basket_width,self.decay,self.candidate_budget
        recent=[b[-bw:] for b in baskets[-hb:]]
        freq=Counter();weighted=Counter();last_age={};first_age={};basket_freq=Counter()
        for age,basket in enumerate(reversed(recent)):
            mapped=[self.mapping[p] for p in basket if p in self.mapping]
            for item in mapped:
                freq[item]+=1
                weighted[item]+=decay**age
                if item not in last_age:last_age[item]=age
                first_age[item]=age
            basket_freq.update(set(mapped))
        parts=[(sorted(freq,key=lambda p:(-freq[p],p)),int(budget*.50)),
               (sorted(weighted,key=lambda p:(-weighted[p],p)),int(budget*.25)),
               (self.global_top,budget-int(budget*.75))]
        selected=[];seen=set()
        for ranking,limit in parts:
            n=0
            for item in ranking:
                if item not in seen:
                    selected.append(item);seen.add(item);n+=1
                if n>=limit:break
        for ranking,_ in parts:
            for item in ranking:
                if len(selected)>=budget:break
                if item not in seen:selected.append(item);seen.add(item)
            if len(selected)>=budget:break
        selected=selected[:budget]
        total=max(1,sum(freq.values()));nb=max(1,len(recent))
        max_freq=max(freq.values(),default=1);max_glob=max(self.global_counts.values(),default=1)
        xs=[]
        for item in selected:
            f=freq[item];w=weighted[item];ages=last_age.get(item,hb)
            xs.append([np.log1p(f),f/total,f/max_freq,w,w/max(1.0,nb),np.exp(-ages),
                       ages/hb,first_age.get(item,hb)/hb,basket_freq[item]/nb,
                       np.log1p(self.global_counts.get(item,0)),self.global_counts.get(item,0)/max_glob,
                       float(f>0),len(baskets)/50.,len(recent)/hb,len(set(freq))/max(1,budget)])
        return selected,np.asarray(xs,dtype=np.float32)

    def raw_scores(self,x):
        # Histogram Gradient Boosting uses a sum of leaf values on top of a logit baseline.
        # Missing-feature and <= threshold branch direction match sklearn predictor nodes.
        output=np.full(len(x),self.forest['baseline'],dtype=np.float64)
        for nodes in self.forest['forest']:
            for i,row in enumerate(x):
                loc=0
                while not nodes[loc][5]:
                    feature,threshold,left,right,_,_,missing_left=nodes[loc]
                    v=float(row[feature])
                    loc=left if (missing_left if math.isnan(v) else v<=threshold) else right
                output[i]+=nodes[loc][4]
        return output

    def recommend(self,baskets,top_k=10):
        if not isinstance(baskets,list) or not (1<=len(baskets)<=200):
            raise ValueError('baskets must contain between 1 and 200 previous orders')
        for basket in baskets:
            if not isinstance(basket,list) or len(basket)>150:
                raise ValueError('each basket must be a list containing at most 150 product IDs')
            if any(type(p) is not int or p<=0 for p in basket):
                raise ValueError('product IDs must be positive integers')
        if not isinstance(top_k,int) or not (1<=top_k<=10):
            raise ValueError('top_k must be an integer in [1,10]')
        observed=history_diagnostics(baskets,self.mapping,self.max_history_baskets,self.basket_width)
        tick=time.perf_counter()
        items,x=self.candidates_features(baskets)
        raw=self.raw_scores(x)
        ids=np.argsort(-raw,kind='stable')[:top_k]
        ms=(time.perf_counter()-tick)*1000
        return {'model_version':self.version,'input_basket_count':len(baskets),
                'candidate_count':len(items),'latency_ms':round(ms,3),
                'top_k':top_k,'input_diagnostics':observed,'recommendations':[
                    {'rank':j+1,'product_id':self.inverse[items[int(i)]],
                     'product_name':self.names.get(self.inverse[items[int(i)]],f'Product {self.inverse[items[int(i)]]}'),
                     'score':round(float(raw[int(i)]),6)} for j,i in enumerate(ids)]}