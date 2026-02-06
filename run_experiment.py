#!/usr/bin/env python3
"""
人間可読性 vs AI可読性 実験スクリプト
タオリス人機和総研

同一ファクトセットを5文体に変換し、3モデルに質問応答させて正答率を比較する。
"""

import json
import os
import time
import re
import csv
from datetime import datetime
from pathlib import Path

# --- API Clients ---
import anthropic
import openai
from google import genai

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
gemini_client = genai.Client(api_key=GOOGLE_API_KEY)

# --- Config ---
TRIALS = 3
MODELS = {
    "claude-opus-4-5": "claude-opus-4-5-20251101",
    "gpt-5.2": "gpt-5.2",
    "gemini-3-pro": "gemini-3-pro-preview",
}
BASE_DIR = Path("/tmp/readability-experiment")
RESULTS_FILE = BASE_DIR / "results.json"
CSV_FILE = BASE_DIR / "results.csv"

JUDGE_PROMPT = """あなたは採点者です。以下の「正解」と「回答」を比較し、回答が正解の核心的な情報を含んでいるかを判定してください。

正解: {answer}
回答: {response}

判定基準:
- 核心的な数値、名称、概念が正解と一致または実質的に同等であれば「正解」
- 部分的に正しいが重要な情報が欠落している場合は「部分正解」
- 的外れまたは誤りがある場合は「不正解」

「正解」「部分正解」「不正解」のいずれか1つだけを回答してください。他の文字は一切含めないでください。"""


def call_model(model_key: str, system_prompt: str, user_prompt: str) -> str:
    """Call a model and return the response text."""
    model_id = MODELS[model_key]

    if model_key == "claude-opus-4-5":
        resp = anthropic_client.messages.create(
            model=model_id,
            max_tokens=1024,
            temperature=0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return resp.content[0].text

    elif model_key == "gpt-5.2":
        resp = openai_client.chat.completions.create(
            model=model_id,
            max_tokens=1024,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content

    elif model_key == "gemini-3-pro":
        resp = gemini_client.models.generate_content(
            model=model_id,
            contents=user_prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                max_output_tokens=1024,
            ),
        )
        return resp.text

    raise ValueError(f"Unknown model: {model_key}")


def judge_answer(question: str, correct_answer: str, model_response: str) -> str:
    """Use Claude to judge whether the response is correct."""
    prompt = JUDGE_PROMPT.format(answer=correct_answer, response=model_response)
    resp = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=50,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    verdict = resp.content[0].text.strip()
    # Normalize
    if "正解" in verdict and "不正解" not in verdict:
        return "correct"
    elif "部分" in verdict:
        return "partial"
    else:
        return "incorrect"


def calculate_readability(text: str) -> dict:
    """Calculate Japanese readability metrics."""
    # Remove markdown/structural markers
    clean = re.sub(r'[■・【】\n]+', '', text)
    clean = re.sub(r'[（(][^）)]*[）)]', '', clean)

    chars = len(clean)
    # Sentence count (split by 。！？)
    sentences = [s for s in re.split(r'[。！？\n]', clean) if len(s.strip()) > 0]
    num_sentences = max(len(sentences), 1)
    avg_sentence_length = chars / num_sentences

    # Kanji ratio
    kanji_count = len(re.findall(r'[\u4e00-\u9fff]', clean))
    kanji_ratio = kanji_count / max(chars, 1)

    # Hiragana ratio (indicator of "softness"/readability)
    hiragana_count = len(re.findall(r'[\u3040-\u309f]', clean))
    hiragana_ratio = hiragana_count / max(chars, 1)

    # Katakana ratio (indicator of technical/foreign terms)
    katakana_count = len(re.findall(r'[\u30a0-\u30ff]', clean))
    katakana_ratio = katakana_count / max(chars, 1)

    # Number of numeric tokens
    number_count = len(re.findall(r'\d[\d,.]*', clean))

    # Connective density (接続詞)
    connectives = ['しかし', 'ただし', 'また', 'さらに', '一方', 'そして', 'つまり',
                   'したがって', 'なぜなら', 'ところが', 'すなわち', 'もっとも',
                   'それでも', 'むしろ', 'なお', 'ちなみに', 'いわゆる']
    connective_count = sum(clean.count(c) for c in connectives)
    connective_density = connective_count / num_sentences

    # Question marks (FAQ-style indicator)
    question_count = text.count('？') + text.count('?')

    # Simple readability score (lower = easier to read for humans)
    # Based on: avg sentence length, kanji ratio, katakana ratio
    # Weighted formula (loosely inspired by Japanese readability research)
    readability_score = (avg_sentence_length * 0.4) + (kanji_ratio * 100 * 0.3) + (katakana_ratio * 100 * 0.3)

    return {
        "total_chars": chars,
        "num_sentences": num_sentences,
        "avg_sentence_length": round(avg_sentence_length, 1),
        "kanji_ratio": round(kanji_ratio, 3),
        "hiragana_ratio": round(hiragana_ratio, 3),
        "katakana_ratio": round(katakana_ratio, 3),
        "number_count": number_count,
        "connective_density": round(connective_density, 2),
        "question_count": question_count,
        "readability_score": round(readability_score, 1),
    }


def run_experiment():
    """Main experiment loop."""
    # Load data
    texts_tech = json.loads((BASE_DIR / "texts_tech.json").read_text())
    texts_biz = json.loads((BASE_DIR / "texts_biz.json").read_text())
    questions = json.loads((BASE_DIR / "questions.json").read_text())

    themes = {
        "tech": {"texts": texts_tech["styles"], "questions": questions["tech"]["questions"]},
        "biz": {"texts": texts_biz["styles"], "questions": questions["biz"]["questions"]},
    }

    system_prompt = "あなたは与えられた文章を正確に読み取り、質問に簡潔に回答するアシスタントです。文章に含まれる情報のみに基づいて回答してください。文章に記載されていない情報は推測せず、「記載なし」と回答してください。"

    results = []
    total_calls = 0
    start_time = datetime.now()

    for theme_key, theme_data in themes.items():
        for style_key, style_data in theme_data["texts"].items():
            text = style_data["text"]
            style_label = style_data["label"]

            # Calculate readability
            readability = calculate_readability(text)

            for model_key in MODELS:
                for trial in range(1, TRIALS + 1):
                    for q in theme_data["questions"]:
                        user_prompt = f"以下の文章を読んで、質問に答えてください。\n\n---\n{text}\n---\n\n質問: {q['question']}\n\n簡潔に回答してください。"

                        total_calls += 1
                        print(f"[{total_calls}/900] {theme_key}/{style_key}/{model_key}/T{trial}/{q['id']}", end=" ... ")

                        try:
                            response = call_model(model_key, system_prompt, user_prompt)
                            time.sleep(0.5)  # Rate limiting

                            verdict = judge_answer(q["question"], q["answer"], response)
                            time.sleep(0.3)

                            print(f"{verdict}")

                            results.append({
                                "theme": theme_key,
                                "style": style_key,
                                "style_label": style_label,
                                "model": model_key,
                                "trial": trial,
                                "question_id": q["id"],
                                "question_type": q["type"],
                                "question": q["question"],
                                "correct_answer": q["answer"],
                                "model_response": response,
                                "verdict": verdict,
                                "readability": readability,
                            })

                        except Exception as e:
                            print(f"ERROR: {e}")
                            results.append({
                                "theme": theme_key,
                                "style": style_key,
                                "style_label": style_label,
                                "model": model_key,
                                "trial": trial,
                                "question_id": q["id"],
                                "question_type": q["type"],
                                "question": q["question"],
                                "correct_answer": q["answer"],
                                "model_response": f"ERROR: {e}",
                                "verdict": "error",
                                "readability": readability,
                            })
                            time.sleep(2)

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\nDone! {total_calls} calls in {elapsed:.0f}s")

    # Save full results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Save CSV summary
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theme", "style", "style_label", "model", "trial",
            "question_id", "question_type", "verdict",
            "total_chars", "avg_sentence_length", "kanji_ratio",
            "hiragana_ratio", "katakana_ratio", "readability_score",
        ])
        for r in results:
            writer.writerow([
                r["theme"], r["style"], r["style_label"], r["model"], r["trial"],
                r["question_id"], r["question_type"], r["verdict"],
                r["readability"]["total_chars"],
                r["readability"]["avg_sentence_length"],
                r["readability"]["kanji_ratio"],
                r["readability"]["hiragana_ratio"],
                r["readability"]["katakana_ratio"],
                r["readability"]["readability_score"],
            ])

    print(f"Results saved to {RESULTS_FILE} and {CSV_FILE}")

    # Print summary
    print_summary(results)


def print_summary(results):
    """Print a summary table of results."""
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)

    # Group by style × model
    from collections import defaultdict
    scores = defaultdict(lambda: {"correct": 0, "partial": 0, "incorrect": 0, "error": 0, "total": 0})

    for r in results:
        key = (r["style_label"], r["model"])
        scores[key][r["verdict"]] += 1
        scores[key]["total"] += 1

    # Print table
    styles = sorted(set(r["style_label"] for r in results))
    models = sorted(set(r["model"] for r in results))

    print(f"\n{'文体':<20}", end="")
    for m in models:
        print(f" {m:>18}", end="")
    print()
    print("-" * (20 + 19 * len(models)))

    for style in styles:
        print(f"{style:<20}", end="")
        for model in models:
            key = (style, model)
            s = scores[key]
            if s["total"] > 0:
                accuracy = (s["correct"] + s["partial"] * 0.5) / s["total"] * 100
                print(f" {accuracy:>15.1f}%  ", end="")
            else:
                print(f" {'N/A':>15}  ", end="")
        print()

    # Readability scores
    print(f"\n{'文体':<20} {'可読性スコア':>12} {'平均文長':>10} {'漢字率':>8} {'ひらがな率':>10}")
    print("-" * 62)
    seen = set()
    for r in results:
        style = r["style_label"]
        if style not in seen:
            seen.add(style)
            rd = r["readability"]
            print(f"{style:<20} {rd['readability_score']:>12.1f} {rd['avg_sentence_length']:>10.1f} {rd['kanji_ratio']:>8.3f} {rd['hiragana_ratio']:>10.3f}")


if __name__ == "__main__":
    run_experiment()
