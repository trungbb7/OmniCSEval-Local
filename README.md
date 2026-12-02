# OmniCSEval-Local (Portable English & Hebrew Pipeline)

Pipeline đánh giá **OmniCSEval** đã được tách riêng thành 2 nhánh (`english/` và `hebrew/`), chạy hoàn toàn bằng **Local LLM** (Ollama, vLLM, llama-server, LM Studio...) qua chuẩn OpenAI-compatible API, không phụ thuộc Claude subscription hay đường dẫn cứng.

## Cài đặt

1. Clone repo.
   ```bash
   git clone https://github.com/trungbb7/OmniCSEval-Local.git
   ```
2. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
3. Tạo file `.env` từ `.env.example` và chỉnh thông số Local LLM server:
   ```bash
   cp .env.example .env
   ```
   Ví dụ với Ollama:
   ```env
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_API_KEY=ollama
   LLM_MODEL=gpt-oss:20b
   LLM_CONCURRENCY=4
   ```
   (Hoặc truyền trực tiếp qua CLI flag `--base-url`, `--model`, `--concurrency` ở từng script.)

## Chuẩn bị dữ liệu đầu vào (`inputs/`)

Đặt các file tóm tắt cần đánh giá vào `english/inputs/<tên_model>/sample{i}_bundle.json` (hoặc `hebrew/inputs/<tên_model>/sample{i}_bundle.json`).
Mỗi file JSON cần có tối thiểu trường `"summary"` (và `"summ_sents"` nếu đã tách câu sẵn; nếu chưa có `"summ_sents"`, bước `00_prepare_inputs.py` / `00b_prepare_inputs.py` sẽ tự tách):

```json
{
  "summary": "...",
  "summ_sents": ["Sentence 0.", "Sentence 1."]
}
```

Repo này hiện tại có:

- Hebrew:
  - DictaLM-3.0-Nemotron-12B-Instruct-Q4_K_M
  - Gemma-3_4B_Hebrew-Lyrics-Finetune_Q4_K_M
  - Hebrew_Nemo-Q4_K_M
- English:
  - Mistral-3-14B-Instruct-Q4_K_M
  - Mistral-3-8B-Instruct-Q4_K_M
  - Mistral-3-3B-Instruct-Q4_K_M

## Cách chạy

### 1. Chạy English

Chạy từng bước:

```bash
python english/00_prepare_inputs.py          # Tùy chọn nếu chưa có summ_sents
python english/01_extract_atomic_facts.py
python english/02_extract_key_facts_matching.py
python english/03_verify_summary_facts.py
python english/04_merge_results.py
python english/05_compute_metrics.py
```

Hoặc chạy 1 lệnh:

```bash
python english/run_all.py
```

### 2. Chạy Hebrew

Chạy từng bước:

```bash
python hebrew/00_extract_key_facts.py        # Tạo key_facts + data/OmniCSEval-Hebrew-kf.json
python hebrew/00b_prepare_inputs.py          # Tùy chọn nếu chưa có summ_sents
python hebrew/01_extract_atomic_facts.py
python hebrew/02_extract_key_facts_matching.py
python hebrew/03_verify_summary_facts.py
python hebrew/04_merge_results.py
python hebrew/05_compute_metrics.py
```

Hoặc chạy 1 lệnh:

```bash
python hebrew/run_all.py
```

## Tính năng hỗ trợ sẵn

- **Resume tự động**: Nếu bị ngắt giữa chừng, chạy lại script sẽ tự động bỏ qua các `sample{i}` đã có file output.
- **Ghi log lỗi**: Các mẫu lỗi (nếu có) được ghi vào `error.jsonl` trong từng thư mục output để dễ kiểm tra và chạy lại.
