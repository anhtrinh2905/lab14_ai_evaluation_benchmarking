import asyncio
import json
import os
import time

from agent.main_agent import MainAgent, OptimizedMainAgent
from engine.llm_judge import LLMJudge
from engine.retrieval_eval import ExpertEvaluator
from engine.runner import BenchmarkRunner

# Ngưỡng Release Gate
GATE_THRESHOLDS = {
    "min_avg_score": 3.0,
    "min_hit_rate": 0.65,
    "min_agreement_rate": 0.5,
    "max_avg_latency_sec": 5.0,
    "max_cost_increase_pct": 30.0,
    "min_score_delta": 0.0,
}


def build_summary(
    results: list,
    agent_version: str,
    judge: LLMJudge,
    elapsed_sec: float,
) -> dict:
    total = len(results) or 1
    gen_tokens = sum(r.get("tokens_used", 0) for r in results)
    gen_cost = sum(r.get("cost_usd", 0) for r in results)
    judge_cost = judge.total_judge_cost_usd
    total_cost = gen_cost + judge_cost

    return {
        "metadata": {
            "version": agent_version,
            "total": len(results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(elapsed_sec, 2),
        },
        "metrics": {
            "avg_score": round(sum(r["judge"]["final_score"] for r in results) / total, 3),
            "hit_rate": round(sum(r["ragas"]["retrieval"]["hit_rate"] for r in results) / total, 3),
            "mrr": round(sum(r["ragas"]["retrieval"]["mrr"] for r in results) / total, 3),
            "agreement_rate": round(sum(r["judge"]["agreement_rate"] for r in results) / total, 3),
            "avg_faithfulness": round(sum(r["ragas"]["faithfulness"] for r in results) / total, 3),
            "avg_relevancy": round(sum(r["ragas"]["relevancy"] for r in results) / total, 3),
            "pass_rate": round(sum(1 for r in results if r["status"] == "pass") / total, 3),
            "avg_latency_sec": round(sum(r["latency"] for r in results) / total, 3),
            "total_tokens": gen_tokens + judge.total_judge_tokens,
            "cost_usd": {
                "generation": round(gen_cost, 4),
                "judging": round(judge_cost, 4),
                "total": round(total_cost, 4),
                "per_eval": round(total_cost / total, 6),
            },
        },
    }


async def run_benchmark_with_results(agent, agent_version: str):
    print(f"🚀 Khởi động Benchmark cho {agent_version}...")

    if not os.path.exists("data/golden_set.jsonl"):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None

    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng.")
        return None, None

    judge = LLMJudge(models=["gpt-4o-mini", "gpt-4o"])
    runner = BenchmarkRunner(agent, ExpertEvaluator(top_k=5), judge)

    start = time.perf_counter()
    results = await runner.run_all(dataset, batch_size=8)
    elapsed = time.perf_counter() - start

    summary = build_summary(results, agent_version, judge, elapsed)
    print(
        f"   ✓ {len(results)} cases | "
        f"score={summary['metrics']['avg_score']:.2f} | "
        f"hit_rate={summary['metrics']['hit_rate']*100:.1f}% | "
        f"{elapsed:.1f}s"
    )
    return results, summary


def evaluate_release_gate(v1_summary: dict, v2_summary: dict) -> dict:
    m1 = v1_summary["metrics"]
    m2 = v2_summary["metrics"]

    delta_score = m2["avg_score"] - m1["avg_score"]
    delta_hit = m2["hit_rate"] - m1["hit_rate"]
    cost_v1 = m1["cost_usd"]["per_eval"]
    cost_v2 = m2["cost_usd"]["per_eval"]
    cost_increase_pct = ((cost_v2 - cost_v1) / cost_v1 * 100) if cost_v1 > 0 else 0.0
    latency_improve_pct = (
        (m1["avg_latency_sec"] - m2["avg_latency_sec"]) / m1["avg_latency_sec"] * 100
        if m1["avg_latency_sec"] > 0
        else 0.0
    )

    quality_ok = delta_score >= GATE_THRESHOLDS["min_score_delta"]
    perf_tradeoff = (
        delta_score >= -0.1
        and latency_improve_pct >= 40
        and cost_increase_pct <= GATE_THRESHOLDS["max_cost_increase_pct"]
    )

    checks = {
        "score_improved": quality_ok or perf_tradeoff,
        "min_avg_score": m2["avg_score"] >= GATE_THRESHOLDS["min_avg_score"],
        "min_hit_rate": m2["hit_rate"] >= GATE_THRESHOLDS["min_hit_rate"],
        "min_agreement": m2["agreement_rate"] >= GATE_THRESHOLDS["min_agreement_rate"],
        "max_latency": m2["avg_latency_sec"] <= GATE_THRESHOLDS["max_avg_latency_sec"],
        "cost_within_budget": cost_increase_pct <= GATE_THRESHOLDS["max_cost_increase_pct"],
    }
    approved = all(checks.values())

    return {
        "decision": "APPROVE" if approved else "ROLLBACK",
        "delta": {
            "avg_score": round(delta_score, 3),
            "hit_rate": round(delta_hit, 3),
            "cost_per_eval_pct": round(cost_increase_pct, 2),
            "latency_improve_pct": round(latency_improve_pct, 2),
        },
        "checks": checks,
        "thresholds": GATE_THRESHOLDS,
    }


async def main():
    v1_results, v1_summary = await run_benchmark_with_results(MainAgent(), "Agent_V1_Base")
    v2_results, v2_summary = await run_benchmark_with_results(
        OptimizedMainAgent(), "Agent_V2_Optimized"
    )

    if not v1_summary or not v2_summary:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl.")
        return

    gate = evaluate_release_gate(v1_summary, v2_summary)

    print("\n📊 --- KẾT QUẢ SO SÁNH (REGRESSION) ---")
    print(f"V1 Score: {v1_summary['metrics']['avg_score']:.3f}")
    print(f"V2 Score: {v2_summary['metrics']['avg_score']:.3f}")
    print(f"Delta Score: {gate['delta']['avg_score']:+.3f}")
    print(f"V1 Hit Rate: {v1_summary['metrics']['hit_rate']*100:.1f}%")
    print(f"V2 Hit Rate: {v2_summary['metrics']['hit_rate']*100:.1f}%")
    print(f"Cost/eval V1: ${v1_summary['metrics']['cost_usd']['per_eval']:.6f}")
    print(f"Cost/eval V2: ${v2_summary['metrics']['cost_usd']['per_eval']:.6f}")

    print("\n🔒 --- RELEASE GATE ---")
    for check, passed in gate["checks"].items():
        print(f"  {'✅' if passed else '❌'} {check}")

    if gate["decision"] == "APPROVE":
        print("\n✅ QUYẾT ĐỊNH: CHẤP NHẬN BẢN CẬP NHẬT (APPROVE)")
    else:
        print("\n❌ QUYẾT ĐỊNH: TỪ CHỐI (ROLLBACK)")

    v2_summary["regression"] = {
        "baseline_version": v1_summary["metadata"]["version"],
        "baseline_metrics": v1_summary["metrics"],
        "gate": gate,
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
    with open("reports/v1_baseline.json", "w", encoding="utf-8") as f:
        json.dump({"summary": v1_summary, "results": v1_results}, f, ensure_ascii=False, indent=2)

    print("\n📁 Đã lưu reports/summary.json và reports/benchmark_results.json")


if __name__ == "__main__":
    asyncio.run(main())
