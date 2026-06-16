import re
from typing import Dict, List


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


class RetrievalEvaluator:
    def calculate_hit_rate(
        self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 3
    ) -> float:
        if not expected_ids:
            return 1.0
        top_retrieved = retrieved_ids[:top_k]
        hit = any(doc_id in top_retrieved for doc_id in expected_ids)
        return 1.0 if hit else 0.0

    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        if not expected_ids:
            return 1.0
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_ids:
                return 1.0 / (i + 1)
        return 0.0

    async def evaluate_batch(self, cases: List[Dict], responses: List[Dict]) -> Dict:
        hit_rates = []
        mrrs = []
        for case, resp in zip(cases, responses):
            expected = case.get("expected_retrieval_ids", [])
            retrieved = resp.get("retrieved_ids", [])
            hit_rates.append(self.calculate_hit_rate(expected, retrieved))
            mrrs.append(self.calculate_mrr(expected, retrieved))
        n = len(hit_rates) or 1
        return {
            "avg_hit_rate": sum(hit_rates) / n,
            "avg_mrr": sum(mrrs) / n,
            "hit_rates": hit_rates,
            "mrrs": mrrs,
        }


class ExpertEvaluator:
    """RAGAS-style metrics + retrieval evaluation."""

    def __init__(self, top_k: int = 3):
        self.retrieval = RetrievalEvaluator()
        self.top_k = top_k

    def _faithfulness(self, answer: str, contexts: List[str]) -> float:
        if not contexts:
            no_info_phrases = (
                "không có thông tin",
                "không tìm thấy",
                "không biết",
                "không thể",
                "ngoài phạm vi",
            )
            return 0.9 if any(p in answer.lower() for p in no_info_phrases) else 0.5
        ctx_tokens = _tokenize(" ".join(contexts))
        ans_tokens = _tokenize(answer)
        if not ans_tokens:
            return 0.0
        overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
        return min(1.0, overlap * 1.5)

    def _relevancy(self, question: str, answer: str) -> float:
        q_tokens = _tokenize(question)
        a_tokens = _tokenize(answer)
        if not q_tokens or not a_tokens:
            return 0.0
        overlap = len(q_tokens & a_tokens) / len(q_tokens)
        return min(1.0, overlap * 2.0)

    async def score(self, case: Dict, response: Dict) -> Dict:
        expected_ids = case.get("expected_retrieval_ids", [])
        retrieved_ids = response.get("retrieved_ids", [])
        contexts = response.get("contexts", [])
        answer = response.get("answer", "")

        hit_rate = self.retrieval.calculate_hit_rate(
            expected_ids, retrieved_ids, top_k=self.top_k
        )
        mrr = self.retrieval.calculate_mrr(expected_ids, retrieved_ids)

        return {
            "faithfulness": round(self._faithfulness(answer, contexts), 3),
            "relevancy": round(self._relevancy(case["question"], answer), 3),
            "retrieval": {"hit_rate": hit_rate, "mrr": round(mrr, 3)},
        }
