import asyncio
import time
from typing import Dict, List

# Giá ước tính USD / 1M tokens (OpenAI gpt-4o-mini generation)
GEN_COST_PER_TOKEN = 0.15 / 1_000_000


class BenchmarkRunner:
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict) -> Dict:
        start_time = time.perf_counter()

        response = await self.agent.query(test_case["question"])
        latency = time.perf_counter() - start_time

        ragas_scores = await self.evaluator.score(test_case, response)

        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"],
            response["answer"],
            test_case["expected_answer"],
        )

        tokens = response.get("metadata", {}).get("tokens_used", 0)
        cost_usd = tokens * GEN_COST_PER_TOKEN

        return {
            "case_id": test_case.get("id", ""),
            "test_case": test_case["question"],
            "case_type": test_case.get("metadata", {}).get("type", "unknown"),
            "difficulty": test_case.get("metadata", {}).get("difficulty", "unknown"),
            "agent_response": response["answer"],
            "retrieved_ids": response.get("retrieved_ids", []),
            "expected_retrieval_ids": test_case.get("expected_retrieval_ids", []),
            "latency": round(latency, 3),
            "tokens_used": tokens,
            "cost_usd": round(cost_usd, 6),
            "ragas": ragas_scores,
            "judge": judge_result,
            "status": "fail" if judge_result["final_score"] < 3 else "pass",
        }

    async def run_all(self, dataset: List[Dict], batch_size: int = 8) -> List[Dict]:
        results: List[Dict] = []
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            tasks = [self.run_single_test(case) for case in batch]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)
        return results
