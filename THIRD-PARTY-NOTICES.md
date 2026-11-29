# Third-Party Notices

## 1. Upstream Inspiration & `.asmbin` Format
This project implements a Windows x86-64 native CPU runner for the `.asmbin` v4 format introduced in:
- **llm-asm-universal-shell** (`forgamx-crypto/llm-asm-universal-shell`, MIT License)
- **llm.asm** (`alesha-pro/llm.asm`, Copyright (c) 2026 Alexey Fateev, MIT License)

`scripts/export_weights.py` is derived from `llm-asm-universal-shell` (MIT License).

## 2. Model Weights (Not Included)
**No model weights are included in this repository or its release assets.**
Users must obtain model weights separately from their respective providers (e.g., SB Intuitions Sarashina2.2, rinna, HuggingFaceTB SmolVLM) under each model's license and convert them locally using `scripts/export_weights.py` or `scripts/export_q4.py`.

## 3. External Web Sources (Optional, Opt-In)
When the user explicitly enables the "ネット検索 (Wiki/ニュース)" toggle in the Web UI, the runner queries:
- Japanese Wikipedia API (`https://ja.wikipedia.org/`)
- NHK News Major RSS (`https://www.nhk.or.jp/rss/news/cat0.xml`)
By default, web search is OFF and all inference runs 100% locally.
