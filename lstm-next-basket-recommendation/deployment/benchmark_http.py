"""Controlled real-HTTP performance benchmark for the public research API.

Defaults to 20 sequential and 20 concurrent requests. No production SLA claim.
"""
import argparse
import concurrent.futures
import json
import math
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def percentile(values, fraction):
    if not values:
        raise ValueError("No latency observations")
    ordered=sorted(values)
    return ordered[max(0, math.ceil(fraction*len(ordered))-1)]


def request_json(url, timeout=30):
    start=time.perf_counter()
    with urlopen(Request(url,headers={"User-Agent":"NextBasketResearchBench/1.0"}),
                 timeout=timeout) as response:
        if response.status!=200:
            raise RuntimeError(f"HTTP {response.status}")
        result=json.load(response)
    return result, (time.perf_counter()-start)*1000


def run_mode(url,n,workers):
    times=[]
    errors=0
    wall=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(request_json,url) for _ in range(n)]
        for task in concurrent.futures.as_completed(tasks):
            try:
                result,elapsed=task.result()
                if not result.get("recommendations"):
                    errors+=1
                else:
                    times.append(elapsed)
            except Exception:
                errors+=1
    duration=time.perf_counter()-wall
    return {
        "requests":n,"concurrency":workers,"successes":len(times),"failures":errors,
        "p50_ms":round(percentile(times,.5),2) if times else None,
        "p95_ms":round(percentile(times,.95),2) if times else None,
        "p99_ms":round(percentile(times,.99),2) if times else None,
        "throughput_rps":round(len(times)/duration,2) if duration else None,
    }


def run(base_url,n=20,concurrency=4):
    parsed=urlparse(base_url)
    if parsed.scheme!="https" and parsed.hostname not in ("localhost","127.0.0.1"):
        raise ValueError("Use HTTPS for remote benchmarks")
    if not 1<=n<=100 or not 1<=concurrency<=4:
        raise ValueError("Limit to 1-100 requests and 1-4 workers")
    base=base_url.rstrip("/")
    health,_=request_json(base+"/health",timeout=60)
    demo,_=request_json(base+"/demo-users",timeout=60)
    ids=demo.get("user_ids",[])
    if not ids:
        raise RuntimeError("Service has no demo users")
    url=base+f"/recommend/{ids[0]}"
    request_json(url,timeout=60)  # exclude warm-up/cold start from the reported results
    return {
        "model_version":health.get("model_version"),
        "url":base,
        "note":"Client-to-Render HTTP timings with warm-up excluded, not a production SLA.",
        "serial":run_mode(url,n,1),
        "concurrent":run_mode(url,n,concurrency),
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base-url",default="https://next-basket-inference-api.onrender.com")
    parser.add_argument("--requests",type=int,default=20)
    parser.add_argument("--concurrency",type=int,default=4)
    parser.add_argument("--output",default="cloud_benchmark.json")
    args=parser.parse_args()
    report=run(args.base_url,args.requests,args.concurrency)
    with open(args.output,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
