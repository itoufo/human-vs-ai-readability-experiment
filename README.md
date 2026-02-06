# Human Readability vs AI Readability Experiment

人間可読性 vs AI可読性 実験 ── 文体がAIの理解度に与える影響を検証

## Overview

同一の情報を5つの異なる文体で記述し、大規模言語モデル（Claude Opus 4.5）に質問応答テストを実施した実験のソースコードと結果データ。

**レポート**: [人間可読性 vs AI可読性 Vol.1](https://www.taolis.net/report/human-vs-ai-readability-writing-style-experiment-2026)

## Key Findings

| 文体 | 正答率 |
|------|--------|
| ジャーナリスト調 | **91.7%** |
| 学術論文調 | 86.7% |
| 口語/会話調 | 81.7% |
| SEO/LLMO最適化調 | 80.0% |
| 箇条書き/構造化 | 80.0% |

- **事実確認問題**: 文体による差はほぼなし（93〜100%）
- **推論問題**: 文体により23ポイント以上の差（60〜83%）
- **人間可読性とAI精度の相関**: ρ = 0.200（ほぼ無相関）

## Repository Structure

```
├── run_experiment.py      # Main experiment script
├── fact_sets.json         # Base fact sets (2 themes × 10 facts)
├── texts_tech.json        # Tech theme in 5 writing styles
├── texts_biz.json         # Business theme in 5 writing styles
├── questions.json         # Question sets (10 per theme)
├── results.json           # Full experiment results
├── results.csv            # Results in CSV format
└── README.md
```

## Experiment Design

### Themes
1. **量子コンピューティングの商用化動向** (Quantum Computing Commercialization)
2. **世界の半導体産業の再編** (Global Semiconductor Industry Restructuring)

### Writing Styles
1. **ジャーナリスト調** - Narrative, metaphors, inverted pyramid structure
2. **学術論文調** - Passive voice, citations, technical terminology
3. **箇条書き/構造化** - Markdown-style bullet points, high information density
4. **口語/会話調** - Casual, conversational, implicit context
5. **SEO/LLMO最適化調** - Keyword repetition, FAQ structure, explicit headings

### Questions
- 10 questions per theme (5 factual, 5 inference)
- 3 trials per question
- Total: 300 API calls per model

## Usage

```bash
# Set API keys
export ANTHROPIC_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
export GOOGLE_API_KEY="your-key"

# Run experiment
python run_experiment.py
```

## Requirements

- Python 3.10+
- anthropic
- openai
- google-genai

## Readability Metrics

The experiment calculates Japanese text readability using:
- **Average sentence length** (文の平均長)
- **Kanji ratio** (漢字率)
- **Hiragana ratio** (ひらがな率)
- **Katakana ratio** (カタカナ率)
- **Connective density** (接続詞密度)

Readability score formula:
```
score = (avg_sentence_length × 0.4) + (kanji_ratio × 100 × 0.3) + (katakana_ratio × 100 × 0.3)
```
Lower score = easier to read for humans.

## License

MIT License

## Author

[タオリス人機和総研](https://www.taolis.net) (Taolis Human-Machine Harmony Research Institute)
