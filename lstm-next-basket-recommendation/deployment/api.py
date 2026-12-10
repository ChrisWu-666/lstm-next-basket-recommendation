"""FastAPI service for validated Phase 4, not a productized recommender."""
from __future__ import annotations
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from fastapi.responses import RedirectResponse
from phase5_engine import NextBasketEngine

api=FastAPI(title='Next-Basket Recommendation API',version='0.1.0',description='Offline research model; 3,000-item training candidate universe, 50 retrieved per request.')
engine=NextBasketEngine()

@api.get('/',include_in_schema=False)
def home():
    return RedirectResponse(url='/docs')

class BasketInput(BaseModel):
    baskets:list[list[int]]=Field(min_length=1,max_length=200)
    top_k:int=Field(default=10,ge=1,le=10)

@api.get('/health')
def health():
    return {'status':'ok','model_version':engine.version,'catalog_size':len(engine.mapping),'demo_users':len(engine.demo)}

@api.get('/demo-users')
def demo_users():
    return {'user_ids':sorted([int(x) for x in engine.demo])}

@api.get('/recommend/{user_id}')
def recommend_for_demo_user(user_id:int):
    past=engine.demo.get(str(user_id))
    if past is None:
        raise HTTPException(status_code=404,detail='Unknown demo user. Use /demo-users or POST /recommend with history.')
    return {'demo_user_id':user_id,**engine.recommend(past)}

@api.post('/recommend')
def recommend_custom(input:BasketInput):
    try:
        return engine.recommend(input.baskets,input.top_k)
    except ValueError as e:
        raise HTTPException(status_code=422,detail=str(e)) from e

@api.get('/protocol')
def protocol():
    return {'dataset':'Instacart 2017 (public benchmark)','evaluation':'offline, 1,200 held-out next baskets',
            'recall_at_10':.31072070922661754,'baseline_window_recall':.29682002047251066,
            'catalog_size':len(engine.mapping),'candidates_per_user':50,
            'training_user_cohort':'first 1,200 eligible users; not independent cold-start cohort',
            'model':'HistGradientBoostingClassifier exported to compact tree scores',
            'note':'Inference score is a logit, not a calibrated probability; do not infer online uplift.'}