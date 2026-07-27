import asyncio
import json
import sys
import os
import time

# 将上层 code/ 目录加入 Python 路径，并切换工作目录确保相对路径（ChromaDB 等）正确解析
_code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _code_dir)
os.chdir(_code_dir)

from rag import RagService


class RAGEvaluator:
    """RAG 评估器：异步并行执行所有题目，每题独立 session，避免历史膨胀"""

    def __init__(self, rag_service: RagService):
        self.rag = rag_service

    async def _evaluate_one(self, question: dict) -> dict:
        """异步评估单个问题（独立 session，无历史污染）"""
        start = time.time()
        try:
            answer = await self.rag.chain.ainvoke(
                {"input": question["question"]},
                {"configurable": {"session_id": f"eval_{question['id']}"}},
            )
        except Exception as e:
            import traceback
            answer = f"[ERROR] {type(e).__name__}: {e}\n{traceback.format_exc()}"
        latency = time.time() - start

        # 关键词命中率（子串匹配）
        hits = [kw for kw in question["expected_answer_contains"] if kw in answer]
        misses = [kw for kw in question["expected_answer_contains"] if kw not in answer]
        keyword_recall = (
            len(hits) / len(question["expected_answer_contains"])
            if question["expected_answer_contains"]
            else 0
        )

        return {
            "question_id": question["id"],
            "question": question["question"],
            "answer": answer[:500],  # 截取前 500 字符
            "latency_seconds": round(latency, 2),
            "keyword_recall": round(keyword_recall, 3),
            "keywords_hit": hits,
            "keywords_missed": misses,
            "passed": keyword_recall >= 0.6,
        }

    async def run_full_eval(self, test_file: str) -> dict:
        """并行运行全部评估（所有题目同时发起，总耗时 ≈ 最慢那道题的时间）"""
        with open(test_file, "r", encoding="utf-8") as f:
            questions = json.load(f)

        print(f"开始并行评估 {len(questions)} 道题目...")
        start = time.time()

        tasks = [self._evaluate_one(q) for q in questions]
        results = await asyncio.gather(*tasks)

        total_time = time.time() - start

        passed = sum(1 for r in results if r["passed"])
        avg_latency = sum(r["latency_seconds"] for r in results) / len(results)
        avg_recall = sum(r["keyword_recall"] for r in results) / len(results)

        print(f"评估完成，总耗时 {total_time:.1f}s（串行参考: {sum(r['latency_seconds'] for r in results):.0f}s）")

        return {
            "total": len(questions),
            "passed": passed,
            "pass_rate": f"{passed/len(questions)*100:.1f}%",
            "total_time": f"{total_time:.1f}s",
            "avg_latency": f"{avg_latency:.2f}s",
            "avg_keyword_recall": f"{avg_recall:.3f}",
            "details": results,
        }


if __name__ == "__main__":
    from datetime import datetime

    # 初始化 RAG 服务
    rag = RagService()
    evaluator = RAGEvaluator(rag)

    # 默认测试文件路径（同目录下的 test_question.json）
    test_file = os.path.join(os.path.dirname(__file__), "test_question.json")

    # 输出文件名带时间戳，默认保存到 eval 文件夹
    default_name = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), default_name)

    print(f"测试文件: {test_file}")
    report = asyncio.run(evaluator.run_full_eval(test_file))

    # 保存结果（始终用 UTF-8）
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 打印摘要（用 ASCII 兜底避免 Windows GBK 终端报错）
    summary = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n结果已保存至: {out_path}")
    print(f"详细回答内容请查看 JSON 文件")
