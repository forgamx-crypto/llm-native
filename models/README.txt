このフォルダに `.v4.asmbin` 形式のモデルファイルを配置してください（モデル重みは非同梱です）。

例：Hugging Face から Sarashina2.2-3B-Instruct を取得して Q4_0 変換する手順

1. Python 環境を用意し、`numpy` / `sentencepiece` / `protobuf` を導入
   pip install numpy sentencepiece protobuf

2. Hugging Face からモデルを取得（例: Sarashina2.2-3B-Instruct）
   hf download sbintuitions/sarashina2.2-3b-instruct-v0.1 --local-dir hf/sarashina2.2-3b-instruct-v0.1

3. Q4_0 (.v4.asmbin) へ変換
   python scripts/export_q4.py --model-dir hf/sarashina2.2-3b-instruct-v0.1 --out models/sarashina2.2-3b-q4_0.v4.asmbin --max-seq-len 4096

   (Q8_0 にする場合は scripts/export_weights.py を使用してください)
