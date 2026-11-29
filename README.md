# LLM + RAG + ネット検索（Windows CPU Native `.v4.asmbin` Runner）

> **English Summary**
>
> A zero-dependency, single-binary **Windows x86-64 CPU-native LLM runner** (~1.6 MiB static `.exe`, C++17 + AVX2/FMA/F16C + runtime AVX-512 dispatch) for `.v4.asmbin` models, featuring **Q4_0 & Q8_0 quantized inference**, **batched prefill GEMM**, **BM25 Japanese+English local RAG**, **API-key-free Wikipedia & NHK News RSS web search**, and **Palette-style character personas & hierarchical summary memory**.
> - **No model weights included:** Convert Hugging Face models locally into `.v4.asmbin` using `scripts/export_q4.py` or `scripts/export_weights.py`.
> - **Performance (Ryzen 9 3900X, CPU-only):** Sarashina 0.5B **Q4_0** reaches **`67.53–69.07` tok/s** decode and **`254.22` tok/s** prefill (`0.00%` idle CPU); Sarashina 3B Q4_0 runs at **`11.75` tok/s** even on 4 threads.

---

## クイックスタート（3 ステップ）

1. **実行ファイルを用意する**
   - GitHub Releases から `llm-native.exe` をダウンロードし、このフォルダ直下（または `release-assets\`）に置きます。
   - *(自分でビルドする場合は MinGW-w64 `g++` 環境で `build.bat` を実行してください)*
2. **モデルを用意して変換する（モデル重みは非同梱です）**
   ```bat
   pip install numpy sentencepiece protobuf

   :: 例: Sarashina2.2-3B-Instruct を取得して Q4_0 (.v4.asmbin) へ変換
   hf download sbintuitions/sarashina2.2-3b-instruct-v0.1 --local-dir hf\sarashina2.2-3b-instruct-v0.1
   python scripts\export_q4.py --model-dir hf\sarashina2.2-3b-instruct-v0.1 --out models\sarashina2.2-3b-q4_0.v4.asmbin --max-seq-len 4096
   ```
   - Q8_0 で変換したい場合は `scripts\export_weights.py` を使用してください。
   - **おすすめの使い分け**:
     - **会話の自然さ重視**: `sbintuitions/sarashina2.2-3b-instruct-v0.1`（Q4_0 約 `1.8 GiB`・4T で約 `11 tok/s`）
     - **速度と自然さのバランス**: `sbintuitions/sarashina2.2-1b-instruct-v0.1`（Q4_0 約 `762 MiB`・4T で約 `32 tok/s`）
     - **最速・省メモリ**: `sbintuitions/sarashina2.2-0.5b-instruct-v0.1`（Q4_0 約 `432 MiB`・4T で約 `68 tok/s`）
3. **起動してブラウザで開く**
   - **`start.bat`** を実行し、ブラウザで **http://127.0.0.1:8911/** を開きます（既定 `--threads 4`）。

---

## Web UI でできること

- **チャット操作**: **Enter** で送信（日本語 IME 変換中は誤送信しません）、**Shift + Enter** で改行。
- **モデル フォルダ / ファイル指定**: ドロップダウンからのホットスワップに加え、「参照...」ボタン（Windows 標準ダイアログ）で別フォルダのモデルや単体 `.v4.asmbin` ファイルを直接ロード可能。
- **RAG（手元資料の検索拡張生成）**:
  - `rag-docs\` フォルダ内の `.txt` / `.md` / `.csv` / `.json` / `.log` を読み込み、**BM25＋日本語 1/2/3-gram** で検索して回答に引用します。
  - Web UI の「RAG ナレッジ管理」から別フォルダの読込、個別ファイル追加、テキスト直接貼り付けも可能。
- **ネット検索（API キー不要・オプトイン）**:
  - 「ネット検索(Wiki/ニュース)」を ON にした時だけ、日本語 Wikipedia API と NHK ニュース主要 RSS から最新情報を取得して回答します（OFF 時は完全ローカル動作）。
- **性格ファイル & 階層要約メモリ（Palette 方式）**:
  - `characters\<名前>.md` で性格・口調を定義（Web UI の「性格・記憶エディタ」から直接編集・新規作成・保存が可能）。
  - キャラクター別に会話履歴（`history\`）を永続化し、一定往復数（既定 20 往復）でローカルモデル自身が 1,000 字以内にバックグラウンド要約（`memory\<名前>.md`）します。
  - 日付や時刻を聞かれたときだけ、PC の現在日時を自動注入して回答します。

---

## 主な技術仕様・実測ベンチマーク

- **動作要件**: Windows 10 / 11 (64-bit)、AVX2 + FMA + F16C 対応 CPU（CPUID による AVX-512 実行時振り分け対応、※AVX-512 経路は実機未検証）。外部 DLL / Python ランタイム不要。
- **待機時 CPU**: `0.00%`（推論時のみ稼働）。
- **OpenAI 互換 API (`127.0.0.1:8911`)**: `GET /health`, `GET /v1/models`, `POST /v1/model/load`, `POST /v1/model/unload`, `POST /v1/chat/completions` 等。

### 実測表（Ryzen 9 3900X / CPU のみ / `temp=0`）

| モデル | 量子化 | サイズ | スレッド | ロード | prefill | decode |
|---|---|---:|---:|---:|---:|---:|
| Sarashina2.2-0.5B | Q8_0 | `810.24 MiB` | 12 | `0.257` 秒 | `223.27` tok/s | `35.50–36.02` tok/s |
| **Sarashina2.2-0.5B** | **Q4_0** | `432.11 MiB` | 4 / 12 | `0.148` 秒 | `97.17–254.22` tok/s | **`67.53–69.07` tok/s** |
| **Sarashina2.2-1B** | **Q4_0** | `761.83 MiB` | 4 | `0.315` 秒 | `52.76` tok/s | **`32.34` tok/s** |
| **Sarashina2.2-3B** | **Q4_0** | `1,807.12 MiB` | 4 | `0.687` 秒 | `18.06` tok/s | **`10.49–11.75` tok/s** |

*(起動オプション変更例: `start.bat --threads 12`、CLI ベンチモード: `llm-native.exe --bench --model models\... --threads 4 --temp 0`)*

---

## パッケージ構成

```text
.
├── README.md                  # 本ドキュメント
├── LICENSE                    # MIT License
├── THIRD-PARTY-NOTICES.md     # 謝辞・重み非同梱・外部検索先案内
├── .gitignore                 # 重み・履歴・ビルド生成物・release-assets/ を除外
├── start.bat                  # 起動スクリプト (既定 --threads 4, 127.0.0.1:8911)
├── build.bat                  # MinGW-w64 (g++) ビルドスクリプト
├── src/                       # C++17 推論エンジン・RAG・Web検索・HTTP/WebUI ソース
├── scripts/
│   ├── export_q4.py           # HF safetensors -> .asmbin v4 Q4_0 変換
│   └── export_weights.py      # HF safetensors -> .asmbin v4 Q8_0 変換
├── characters/
│   └── default.md             # 汎用性格サンプル
├── models/
│   └── README.txt             # モデル変換・配置手順（重み非同梱）
├── rag-docs/                  # ローカル RAG 用文書フォルダ
└── release-assets/            # git 管理外（GitHub Releases 用 llm-native.exe / SHA256SUMS.txt）
```

---

## ライセンス

- 本リポジトリのソースコード・スクリプトは **MIT License**（[LICENSE](LICENSE)）です。
- モデル重みは一切同梱していません。サードパーティ帰属については [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) を参照してください。
