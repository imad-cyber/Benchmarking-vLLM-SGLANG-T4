"""Load test for any OpenAI-compatible server."""
import argparse, asyncio, csv, os, random, time, uuid
from openai import AsyncOpenAI

WORDS = "river stone market engine cloud paper signal garden copper window".split()

def filler(n):
    return " ".join(random.choice(WORDS) for _ in range(n))

SHARED = "You are a support agent. Company handbook: " + " ".join(
    random.Random(0).choice(WORDS) for _ in range(900))

def make_messages(workload):
    tag = uuid.uuid4().hex   # makes each request unique
    if workload == "shared":   # long common prefix, short unique end
        return [{"role": "system", "content": SHARED},
                {"role": "user", "content": f"Ticket {tag}: write a long reply about {filler(5)}."}]
    if workload == "copy":     # repetitive output, suits n-gram speculation
        return [{"role": "user", "content": f"Repeat this text exactly. {tag} {filler(150)}"}]
    return [{"role": "user", "content": f"{tag} {filler(200)} Write a long story using these words."}]

def pct(values, p):
    v = sorted(values)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

async def one(client, a, sem):
    async with sem:
        start = time.perf_counter()
        times, tokens = [], 0
        stream = await client.chat.completions.create(
            model=a.model, messages=make_messages(a.workload), max_tokens=a.max_tokens,
            temperature=0, stream=True, stream_options={"include_usage": True},
            extra_body={"ignore_eos": a.workload != "copy"})
        async for c in stream:
            if c.usage:
                tokens = c.usage.completion_tokens
            if c.choices and c.choices[0].delta.content:
                times.append(time.perf_counter())
        if not times:
            raise RuntimeError("no tokens received")
        gaps = [b - x for x, b in zip(times, times[1:])]
        tpot = (times[-1] - times[0]) / max(tokens - 1, 1)
        return times[0] - start, tpot, gaps, tokens

async def main(a):
    client = AsyncOpenAI(base_url=a.url, api_key="none", max_retries=0, timeout=600)
    await one(client, a, asyncio.Semaphore(1))   # warm-up, not counted
    sem = asyncio.Semaphore(a.concurrency)
    start = time.perf_counter()
    done = await asyncio.gather(*[one(client, a, sem) for _ in range(a.requests)],
                                return_exceptions=True)
    wall = time.perf_counter() - start
    ok = [d for d in done if not isinstance(d, BaseException)]
    if not ok:
        raise done[0]
    ttft = [d[0] * 1000 for d in ok]
    tpot = [d[1] * 1000 for d in ok]
    gaps = [g * 1000 for d in ok for g in d[2]]
    tps = sum(d[3] for d in ok) / wall
    row = {"label": a.label, "workload": a.workload, "concurrency": a.concurrency,
           "ok": len(ok), "failed": len(done) - len(ok),
           "ttft_p50_ms": round(pct(ttft, 50), 1), "ttft_p95_ms": round(pct(ttft, 95), 1),
           "tpot_p50_ms": round(pct(tpot, 50), 2), "tpot_p95_ms": round(pct(tpot, 95), 2),
           "itl_p95_ms": round(pct(gaps, 95), 2), "out_tok_per_s": round(tps, 1),
           "usd_per_M_out": round(a.gpu_price / (tps * 3600) * 1e6, 3)}
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--workload", choices=["random", "shared", "copy"], default="random")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--gpu-price", type=float, required=True, help="USD per GPU hour")
    p.add_argument("--csv", default="results.csv")
    asyncio.run(main(p.parse_args()))
