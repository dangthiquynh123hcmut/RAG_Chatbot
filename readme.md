# Hierarchy-Aware RAG cho tài liệu tiêu chuẩn

Hệ thống hỏi đáp trên tài liệu **PDF / DOCX** dài, phân tầng rõ ràng (Phần → Chương → Mục → Tiểu mục → Điều → Khoản → Điểm, hoặc kiểu giáo trình I. → 1. → 1.1 → a)).
Mục tiêu: từ câu hỏi, trả về **chính xác nguyên văn một tiêu mục cụ thể** trong tài liệu, kèm đường dẫn vị trí.

- Backend: **FastAPI**
- Vector DB: **PostgreSQL + pgvector** (kèm full-text search để tìm kiếm hybrid)
- Embedding / LLM / Rerank: chọn bằng `LLM_PROVIDER`
  - `bedrock` – Amazon Bedrock qua IAM credentials local: Claude Haiku 4.5, Titan Text Embeddings V2 (1024 chiều), Cohere Rerank 3.5
  - `openai` – `gpt-4o-mini`, `text-embedding-3-large` (rút gọn 1536 chiều)
- Frontend: **React + TypeScript** (Vite, strict mode)

## Luồng xử lý

```
PDF/DOCX ──► Markdown ──► Chuẩn hóa ──► Cây phân tầng ──► Chunk theo cấu trúc ──► Embedding ──► PostgreSQL
                                                                                                     │
Câu hỏi ──► Nhận diện số hiệu (Điều 3, Khoản 2, Mục 1.2…) ──► tra trực tiếp theo cấu trúc (refs JSONB) ─┤
        └─► Hybrid search (vector + keyword, gộp bằng RRF) ──► Rerank ──► LLM chọn mục + trích nguyên văn
                                                                       └─► Đối chiếu trích dẫn, xác định mục sâu nhất chứa nó
```

### 1. Chuyển sang Markdown (`backend/app/converters.py`, `backend/app/docling_pdf.py`)
Cả PDF và DOCX đều chuyển bằng **Docling**, Docling chưa cài hoặc chuyển lỗi thì tài liệu được đánh dấu `error` 
- **PDF: [Docling](https://github.com/docling-project/docling)** (mô hình nhận dạng bố cục + TableFormer), chạy offline với model đóng gói sẵn trong image (`DOCLING_ARTIFACTS_PATH`, `HF_HUB_OFFLINE=1`):

  | Phần tử | Xử lý |
  | --- | --- |
  | Header / footer / số trang | Docling gắn nhãn "furniture" → loại khỏi nội dung |
  | Tiêu đề | Cấp lấy theo **mục lục nhúng (bookmarks)** của PDF nếu có; không có thì theo số thứ tự. Lọc tiêu đề rác ("Click here to view code image") |
  | Bảng (kể cả ô gộp) | Trải phẳng thành bảng Markdown: ô gộp ngang lặp lại, tiêu đề nhiều tầng ghép thành "BLEU / EN-DE" |
  | Hình | Lưu PNG vào `storage/figures/<document_id>/`, chèn `![chú thích](figure://…)` + chú thích; tùy chọn mô tả bằng Claude vision (`FIGURE_DESCRIPTIONS`, tối đa `MAX_FIGURE_DESCRIPTIONS` hình lớn nhất/có chú thích) |
  | Công thức | Cắt ảnh vùng công thức → Claude vision chép thành LaTeX `$$ … $$` (`FORMULA_VLM`); |

- **DOCX: Docling** đọc thẳng cấu trúc file Word (không chạy model bố cục/TableFormer nên nhanh): cấp tiêu đề lấy theo style `Heading N` (`Title` → `#`, `Heading 1` → `##`…), danh sách tự đánh số của Word giữ số (`1.`, `2.`…), bảng kể cả ô gộp, công thức Word chuyển thẳng sang LaTeX, hình lưu và mô tả giống PDF, header/footer bị loại.
- Chunker không bao giờ cắt đôi khối code, công thức, hình; bảng dài được tách theo nhóm dòng và **lặp lại dòng tiêu đề** ở mỗi phần.

### 2. Chunking Hierarchy-Aware (`backend/app/hierarchy.py`)
- Nhận diện tiêu đề
- Chống nhận nhầm: kiểm tra **tính liên tiếp của số thứ tự** 
- Mỗi nút trong cây được lưu vào bảng `sections` với `path` (breadcrumb), `refs` (ví dụ `{"chapter":"2","article":"3","clause":"2","point":"b"}`), nội dung riêng và toàn văn.
- Chunk = đơn vị nhỏ nhất có tiêu đề (ví dụ một **Điều** gộp luôn các khoản/điểm của nó). Mục quá dài được tách theo đoạn có overlap, mỗi phần vẫn lặp lại tiêu đề. Không bao giờ gộp hai mục anh em vào một chunk.
- Văn bản dùng để embedding được thêm ngữ cảnh: `Tài liệu: … / Vị trí: Chương II > Mục 1 > Điều 3`.

### 3. Truy vấn (`services/search_backend.py`, `rerank.py`, `rag.py`)
1. **Tra theo số hiệu**: câu hỏi chứa "Điểm b khoản 2 Điều 3" → truy vấn `refs @> {...}` lấy đúng nút.
2. **Hybrid search**: pgvector (cosine, HNSW) + PostgreSQL full-text, gộp bằng Reciprocal Rank Fusion.
3. **Rerank** (`RERANKER`):
   - `llm` (mặc định, không cần cài thêm): OpenAI chấm điểm 0–10 từng ứng viên.
   - `cross_encoder`: `BAAI/bge-reranker-v2-m3` – cần `pip install sentence-transformers`.
   - `none`: giữ thứ tự RRF.
4. **Sinh câu trả lời**: LLM chỉ được dùng các nguồn, phải trả về trích dẫn nguyên văn.

## Cài đặt & chạy

### 1. Cấu hình
```powershell
Copy-Item .env.example .env
```

### 2. PostgreSQL + pgvector
```powershell
docker compose up -d db
```

### 3. Backend
```powershell
python -m venv venv
```
```powershell
venv\Scripts\Activate
```
```powershell
pip install -r backend\requirements-docling.txt
```
```powershell
pip install -r backend\requirements.txt
```
`requirements-docling.txt` cài PyTorch CPU + Docling – bắt buộc vì mọi PDF/DOCX đều chuyển bằng Docling. Chạy local không đặt `DOCLING_ARTIFACTS_PATH` thì Docling tự tải model từ HuggingFace ở lần chạy đầu.
```powershell
cd backend; uvicorn app.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

Hoặc chạy cả DB + backend bằng Docker:
```powershell
docker compose --profile full up -d --build
```

### 4. Frontend
```powershell
cd frontend; npm install; npm run dev
```
Mở http://localhost:5173

Kiểm tra kiểu TypeScript và build production:
```powershell
cd frontend; npm run typecheck; npm run build
```

### CLI tiện ích (chạy trong thư mục `backend`)
```powershell
python -m app.cli preview ..\data\van_ban.docx
```
```powershell
python -m app.cli ingest ..\data
```
```powershell
python -m app.cli ask "What does paragraph 2 of Article 3 provide?"
```
`preview` chỉ chuyển đổi và in cây phân tầng, không cần DB hay OpenAI – nên dùng để kiểm tra tài liệu trước khi nạp.

### Kiến trúc backend: router → service → repository → model

### Migration schema (Alembic)

Các lệnh dưới chạy trong thư mục `backend`. `DATABASE_URL` được lấy từ `.env`.
```powershell
alembic current
```
```powershell
alembic upgrade head
```
Tạo migration rỗng để viết tay (cho các đối tượng autogenerate bỏ qua):
```powershell
alembic revision -m "mo ta thay doi"
```
Xem SQL sẽ chạy mà không áp dụng vào DB:
```powershell
alembic upgrade head --sql
```

### Test
Chạy trong Docker bằng service `test` (profile `test`, chạy từ thư mục gốc). Service dùng lại image backend, mount `backend/app` và `backend/tests` nên luôn test code hiện tại mà không cần build lại image; pytest được cài từ `requirements-dev.txt` khi chạy, có cache trong volume `pip-cache`:
```powershell
docker compose --profile test run --rm test
```
Chạy một file hoặc truyền thêm tham số pytest:
```powershell
docker compose --profile test run --rm test tests/test_audit.py -v
```


## Audit chất lượng nạp tài liệu & embedding

### Audit file (không cần DB hay API)
```powershell
cd backend; python -m app.cli audit ..\data --md audit.md --json audit.json
```
Mỗi tài liệu được chuyển đổi + phân tầng + chunk giống hệt lúc nạp, rồi kiểm tra:

| Kiểm tra | Phát hiện |
| --- | --- |
| Unicode NFC | Chữ Việt dạng tổ hợp rời (NFD) – pipeline tự chuẩn hóa NFC, audit xác nhận Markdown đã chuẩn |
| Chất lượng chữ tiếng Việt | Âm tiết không hợp lệ, ký tự lạ → PDF dùng font TCVN3/VNI hoặc OCR kém |
| Độ đầy đủ nội dung | Tỷ lệ từ của file gốc còn trong Markdown, trang bị mất, từ bị mất nhiều nhất |
| Bảng biểu | Số bảng gốc so với số bảng Markdown |
| Tính liên tục số thứ tự | Thiếu / trùng Điều, Chương, Mục, Tiểu mục |
| Tiêu đề bị bỏ sót | Dòng giống tiêu đề (Chương, Mục, Điều…) nhưng nằm trong thân bài |
| Kích thước mục | Mục lá quá dài (nghi sót tiêu đề con), tiêu đề rỗng (nghi nhận nhầm) |
| Văn bản mồ côi | Tỷ lệ nội dung rơi vào phần mở đầu thay vì vào cấu trúc |
| Header/footer còn sót | Dòng ngắn lặp lại nhiều lần |
| Chunk | Chunk vượt ra ngoài mục của nó, chunk quá dài, phân bố độ dài |

Trạng thái: `PASS` / `INFO` / `WARN` / `FAIL`. Lệnh trả mã lỗi khi có `FAIL` (thêm `--strict` để tính cả `WARN`) – dùng được trong CI.

### Audit dữ liệu đã nạp trong PostgreSQL
```powershell
cd backend; python -m app.cli audit-db --self-retrieval 30
```
- Số chiều vector đúng `EMBEDDING_DIM`, không NaN / vector rỗng, norm ≈ 1 với Titan V2.
- Không có vector trùng nhau cho nội dung khác nhau, mọi chunk nằm gọn trong mục của nó.
- `--self-retrieval N`: lấy N tiêu đề mục ngẫu nhiên làm câu hỏi, đo Hit@1, Hit@5, MRR xem có tìm lại đúng mục đó không (gọi embedding API, tốn một ít chi phí). Thêm `--doc <id>` để audit một tài liệu.

## Đánh giá truy hồi & toàn hệ thống

### 1. Sinh bộ câu hỏi
```powershell
cd backend; python -m app.cli eval-generate ..\data --out ..\eval\datasets\v1.jsonl --sections 20 --per-section 2 --unanswerable 5
```
- Lấy mẫu các mục **không chồng lấn nhau** (không chọn cả mục cha lẫn mục con), phân tầng theo loại (Điểm, Khoản, Điều, mục số…).
- 4 loại câu hỏi: `reference` (sinh theo mẫu từ số hiệu, ví dụ "Điểm b khoản 2 Điều 3 quy định gì?"), `semantic` (diễn đạt lại, không lặp từ khóa), `factoid` (con số, thời hạn, ô trong bảng), `unanswerable` (cùng chủ đề nhưng tài liệu không có).
- Câu hỏi viết đúng ngôn ngữ của tài liệu; đoạn trích (`gold_quote`) phải khớp nguyên văn tài liệu, đáp án chuẩn (`gold_path`) được thu hẹp tới mục sâu nhất chứa đoạn trích; câu trùng và câu chép nguyên văn bị loại.
- **Lọc bằng critique LLM**: mỗi câu `semantic`/`factoid` được chấm 1–5 theo `groundedness` (mục trả lời rõ ràng, một đáp án), `standalone` (hiểu được mà không cần xem mục, không chung chung tới mức khớp tài liệu khác) và `relevance` (người dùng thật có hỏi không). Chỉ giữ câu đạt ≥ `--min-score` (mặc định 4) ở cả ba tiêu chí; điểm lưu trong trường `critique`. Vì khoảng một nửa số câu có thể bị loại, nên tăng `--per-section` (ví dụ 4). Tắt bằng `--no-critique`.
- Đáp án chuẩn lưu theo **đường dẫn mục**, không theo UUID, nên vẫn dùng được sau khi nạp lại tài liệu.
- **Bắt buộc người duyệt**: LLM có thể sinh câu "không có trong tài liệu" nhưng thực ra có. Sửa/xóa câu chưa đạt, đặt `"reviewed": true`, rồi chạy với `--reviewed-only`.

`--no-llm` chỉ sinh câu `reference` theo mẫu (miễn phí).

### 2. Chạy đánh giá
```powershell
cd backend; python -m app.cli eval-run ..\eval\datasets\v1.jsonl --backend db
```
- `--backend db`: đánh giá đúng dữ liệu đã nạp trong PostgreSQL.
- `--backend memory --docs ..\data`: dựng chỉ mục trong bộ nhớ từ file (cùng parser, chunker, embedding; embedding được cache trong `eval/.cache`) – dùng để so sánh cấu hình (model embedding, `CHUNK_MAX_CHARS`, reranker…) mà không phải nạp lại DB.
- `--stage retrieval|e2e|all`, `--reranker llm|bedrock|none` để so ablation, `--scope document` để chỉ tìm trong tài liệu của câu hỏi, `--no-judge` để bỏ giám khảo LLM, `--strict` để trả mã lỗi khi trượt ngưỡng (dùng cho CI).

Báo cáo lưu ở `eval/reports/<thời điểm>-report.md` (kèm `summary.json` và từng dòng kết quả `*-rows.jsonl` để phân tích lỗi):

| Nhóm | Chỉ số | Ý nghĩa | Ngưỡng |
| --- | --- | --- | --- |
| Truy hồi | Recall@1/3/5/10, Exact@k, MRR@10, nDCG@10 | Đo riêng từng nhánh: vector, keyword, hybrid (RRF), rerank, pipeline (gồm tra số hiệu), reference | pipeline R@5 ≥ 90%, rerank R@5 ≥ 85% |
| E2E | section_exact, granularity | Mục chính xác trả về có đúng mục đáp án không; nếu sai thì rộng hơn / hẹp hơn / sai hẳn | ≥ 75% |
| E2E | quote_verified, quote_f1 | Trích dẫn khớp nguyên văn tài liệu; độ trùng với đoạn trích chuẩn | ≥ 95%, ≥ 80% |
| E2E | citation_match | Số hiệu nêu trong câu trả lời ("Theo Khoản 2 Điều 3") khớp đáp án | ≥ 95% |
| E2E | faithfulness, correctness | Giám khảo LLM chấm mức bám nguồn và độ đúng | ≥ 95% |
| E2E | abstention | Tỷ lệ từ chối đúng với câu không có trong tài liệu | ≥ 80% |
| E2E | latency p50/p95 | Thời gian truy hồi + sinh câu trả lời | theo dõi |

Giám khảo mặc định là `EVAL_JUDGE_MODEL_BEDROCK=au.anthropic.claude-sonnet-5` (mạnh hơn model trả lời để giảm thiên vị). Nếu tài khoản chưa được cấp quyền model này, hệ thống tự lùi về `BEDROCK_LLM_MODEL` và ghi model thực tế vào báo cáo.

## Chạy với AWS Bedrock bằng IAM (test local)


### 2. Cấu hình `.env`
```
LLM_PROVIDER=bedrock
AWS_PROFILE=default
AWS_REGION=ap-southeast-2
EMBEDDING_DIM=1024
RERANKER=llm
```
`RERANKER=bedrock` để dùng Cohere Rerank 3.5 

### 3. Kiểm tra kết nối
```powershell
cd backend; python -m app.cli check-aws --all
```
Lệnh gọi STS, embedding, Converse và Rerank với câu mẫu ngắn và báo OK/FAIL từng bước.


## Đăng nhập

- Phiên đăng nhập dùng hai loại token:
  - **Access token**: JWT (HS256), gửi qua header `Authorization: Bearer …`. Frontend chỉ giữ token này trong bộ nhớ, không lưu vào `localStorage`.
  - **Refresh token**: chuỗi ngẫu nhiên nằm trong cookie `rag_refresh` (`httpOnly`, `SameSite=Strict`, path `/api/auth`), nên JavaScript trên trang không đọc được. DB chỉ lưu bản băm SHA-256 (bảng `refresh_tokens`, `auth_sessions`).
- Khi access token hết hạn, frontend tự gọi `POST /api/auth/refresh` rồi gửi lại request. Mỗi refresh token chỉ dùng được một lần và được thay bằng token mới (rotation).
  - Nếu một refresh token đã dùng bị gửi lại sau `REFRESH_REUSE_GRACE_SECONDS`, hệ thống coi là token bị đánh cắp và thu hồi cả phiên.