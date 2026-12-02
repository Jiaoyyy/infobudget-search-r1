"""计算 Search-R1 的格式奖励、EM/Token-F1 混合奖励及按需检索/信息增益惩罚。"""

from __future__ import annotations

from collections import Counter
import re
import unicodedata
from dataclasses import dataclass


ANSWER_PATTERN = re.compile(r"\s*Answer:(.*)", re.IGNORECASE)
ARTICLE_PATTERN = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RewardResult:
    """保存最终 reward 及其判定细节。"""

    reward: float
    valid_format: bool
    exact_match: bool
    answer: str | None
    search_cost: float = 0.0
    duplicate_queries: int = 0
    f1: float = 0.0
    zero_gain_searches: int = 0


def normalize_answer(text: str) -> str:
    """统一答案格式：转小写、去除标点和英文冠词，并合并多余空格。"""
    lowered = text.lower()
    without_punctuation = "".join(
        char for char in lowered if not unicodedata.category(char).startswith("P")
    )
    without_articles = ARTICLE_PATTERN.sub(" ", without_punctuation)
    return " ".join(without_articles.split())


def token_f1(prediction: str, reference: str) -> float:
    """计算标准词袋 Token-F1（0.0 到 1.0）。"""
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def max_token_f1(prediction: str, references: list[str]) -> float:
    """返回预测答案与所有参考答案之间的最高 Token-F1。"""
    if not references:
        return 0.0
    return max(token_f1(prediction, reference) for reference in references)


def normalize_query(text: str) -> str:
    """统一搜索词格式用于去重比较：转小写、去标点并合并空格。"""
    lowered = text.lower()
    without_punctuation = "".join(
        char for char in lowered if not unicodedata.category(char).startswith("P")
    )
    return " ".join(without_punctuation.split())


def count_duplicate_queries(
    queries: list[str],
    similarity_threshold: float = 0.8,
) -> int:
    """统计同一轨迹内完全重复或词集合高相似的无效搜索次数。"""
    seen_normalized: list[str] = []
    seen_token_sets: list[set[str]] = []
    duplicates = 0
    for raw_query in queries:
        normalized = normalize_query(raw_query)
        tokens = set(normalized.split())
        is_duplicate = False
        if not normalized:
            is_duplicate = True
        else:
            for prev_norm, prev_tokens in zip(seen_normalized, seen_token_sets):
                if normalized == prev_norm:
                    is_duplicate = True
                    break
                union = tokens | prev_tokens
                if union and (len(tokens & prev_tokens) / len(union)) >= similarity_threshold:
                    is_duplicate = True
                    break
        if is_duplicate:
            duplicates += 1
        else:
            seen_normalized.append(normalized)
            seen_token_sets.append(tokens)
    return duplicates


def extract_answer(text: str) -> str | None:
    """提取唯一 Answer: 标签行上的非空答案。"""
    matches = [
        match.group(1)
        for line in text.splitlines()
        if (match := ANSWER_PATTERN.fullmatch(line))
    ]
    if len(matches) != 1:
        return None
    answer = matches[0].strip()
    return answer or None


def score_answer(
    text: str,
    references: list[str],
    search_calls: int = 0,
    search_queries: list[str] | None = None,
    search_cost_penalty: float = 0.0,
    duplicate_query_penalty: float = 0.0,
    free_search_budget: int = 0,
    over_budget_penalty: float = 0.0,
    f1_weight: float = 0.0,
    zero_gain_searches: int = 0,
    zero_gain_penalty: float = 0.0,
) -> RewardResult:
    """计算轨迹奖励：支持原版 EM、EM+F1 混合奖励、分段预算惩罚与零信息增益惩罚。"""
    duplicate_queries = count_duplicate_queries(search_queries or [])
    redundancy_cost = (
        duplicate_query_penalty * duplicate_queries
        + zero_gain_penalty * zero_gain_searches
    )

    answer = extract_answer(text)
    if answer is None:
        return RewardResult(
            reward=round(-0.1 - redundancy_cost, 6),
            valid_format=False,
            exact_match=False,
            answer=None,
            search_cost=redundancy_cost,
            duplicate_queries=duplicate_queries,
            f1=0.0,
            zero_gain_searches=zero_gain_searches,
        )

    normalized = normalize_answer(answer)
    exact_match = any(normalized == normalize_answer(reference) for reference in references)
    f1 = 1.0 if exact_match else max_token_f1(answer, references)

    if f1_weight > 0.0:
        base_reward = (1.0 - f1_weight) * float(exact_match) + f1_weight * f1
    else:
        base_reward = float(exact_match)

    # 仅在完全答对时扣除搜索步数成本，保留部分命中时的正向梯度且避免 Under-search 坍缩。
    if exact_match:
        if free_search_budget > 0 and over_budget_penalty > 0.0:
            within_budget = min(search_calls, free_search_budget)
            over_budget = max(0, search_calls - free_search_budget)
            step_cost = (
                search_cost_penalty * within_budget
                + over_budget_penalty * over_budget
            )
        else:
            step_cost = search_cost_penalty * search_calls
    else:
        step_cost = 0.0

    total_cost = step_cost + redundancy_cost
    return RewardResult(
        reward=round(base_reward - total_cost, 6),
        valid_format=True,
        exact_match=exact_match,
        answer=answer,
        search_cost=total_cost,
        duplicate_queries=duplicate_queries,
        f1=round(f1, 6),
        zero_gain_searches=zero_gain_searches,
    )
