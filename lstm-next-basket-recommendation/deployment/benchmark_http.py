"""Repeatable HTTP latency / throughput probe for the deployed demo API.

Usage:
python benchmark_http.py --base-url http://127.0.0.1:8000 --requests 200 --concurrency 4
Results describe this client and network path, NOT cloud-wide SLA.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import time
import urllib.request


def percentile(values, percentile_value):
    ordered=sorted(values)
    if not ordered:
        raise ValueError("no latency samples")
    position=(len(ordered)-1)*percentile_value/100
    lower=int(position)
    upper=min(lower+1,len(ordered)-1)
    return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)


def run(base_url,requests=200,concurrency=4,warmups=10,timeout=20):
    if requests<1 or concurrency<1 or warmups<0:
        raise ValueError("requests and concurrency must be positive, warmups non-negative")
    url=base_url.rstrip("/")+"/recommend/1"
    def one():
        t=time.perf_counter()
        with urllib.request.urlopen(url,timeout=timeout) as response:
            payload=json.load(response)
        if len(payload.get("recommendations",[]))!=10:
            raise RuntimeError("API response did not contain ten recommendations")
        return 1000*(time.perf_counter()-t)
    for _ in range(warmups):
        one()
    started=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        latencies=list(pool.map(lambda _:one(),range(requests)))
    seconds=time.perf_counter()-started
    return {
        "url":url,
        "requests":requests,
        "concurrency":concurrency,
        "warmups":warmups,
        "p50_ms":round(percentile(latencies,50),3),
        "p95_ms":round(percentile(latencies,95),3),
        "mean_ms":round(sum(latencies)/len(latencies),3),
        "wall_rps":round(requests/seconds,3),
        "note":"Client-observed HTTP timing, not model-only latency, not a guaranteed cloud SLA",
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base-url",default="http://127.0.0.1:8000")
    parser.add_argument("--requests",type=int,default=200)
    parser.add_argument("--concurrency",type=int,default=4)
    parser.add_argument("--warmups",type=int,default=10)
    args=parser.parse_args()
    print(json.dumps(run(args.base_url,args.requests,args.concurrency,args.warmups),
                     ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
