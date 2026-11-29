# Đánh giá hệ thống RAG: cách viết test case và cách chấm

Tài liệu này giải thích từ đầu đến cuối cách bộ test được tạo ra, hệ thống được chấm như thế nào, từng chỉ số có nghĩa là gì, và cách đọc báo cáo. Phần cuối là một ví dụ thật: đánh giá trên bài "Attention Is All You Need", gồm cả những lỗi đã tìm ra và cách sửa.

Mã nguồn liên quan nằm trong `backend/app/cli/evaluation/`:

| File | Vai trò |
| --- | --- |
| `generate.py` | Sinh câu hỏi từ tài liệu, lọc bằng critique |
| `dataset.py` | Định dạng một câu hỏi (`EvalItem`), đọc/ghi JSONL |
| `runner.py` | Chạy hệ thống trên từng câu hỏi và chấm điểm |
| `metrics.py` | Công thức Recall@k, MRR, nDCG, token F1 |
| `report.py` | Ngưỡng đạt/trượt, xuất báo cáo Markdown + JSON |
| `memory.py` | Backend chạy trong bộ nhớ, không cần DB |
| `commands.py` | Hai lệnh CLI `eval-generate` và `eval-run` |

---

## 1. Ý tưởng tổng thể

Một hệ thống RAG có hai phần có thể sai độc lập với nhau:

1. **Truy hồi (retrieval)**: có tìm ra đúng đoạn tài liệu chứa đáp án không?
2. **Sinh câu trả lời (generation)**: khi đã có đúng đoạn, LLM có trả lời đúng, bám nguồn, trích dẫn đúng chỗ, và biết từ chối khi tài liệu không có thông tin không?

Vì vậy đánh giá được tách thành hai giai đoạn, và mỗi câu hỏi trong bộ test phải mang theo **đáp án chuẩn cho cả hai**:

- Đáp án chuẩn cho truy hồi: **đường dẫn mục** chứa đáp án (`gold_path`), ví dụ `["5. Training", "5.2. Hardware and Schedule"]`.
- Đáp án chuẩn cho câu trả lời: **đoạn trích nguyên văn** (`gold_quote`) và **câu trả lời mẫu** (`reference_answer`).

```
Tài liệu ──► eval-generate ──► dataset.jsonl ──► (người duyệt) ──► eval-run ──► báo cáo
                │                                                   │
                ├─ lấy mẫu section                                  ├─ Giai đoạn 1: truy hồi
                ├─ LLM sinh câu hỏi                                 │   (Recall@k, MRR, nDCG theo từng nhánh)
                ├─ lọc tự động (quote, trùng, chép)                 └─ Giai đoạn 2: end-to-end
                └─ critique LLM (3 tiêu chí, 1–5)                       (đúng mục, trích dẫn, judge, từ chối)
```

Đáp án chuẩn được lưu theo **đường dẫn mục**, không theo ID trong DB, nên bộ test vẫn dùng được sau khi nạp lại tài liệu.

---

## 2. Cách viết test case (`eval-generate`)

### 2.1. Chọn section để hỏi

Không phải section nào cũng hợp để đặt câu hỏi. `_candidate_sections` chỉ giữ section:

- có nội dung thật (thân dài ít nhất 40 ký tự, không chỉ là tiêu đề);
- không quá dài (tối đa 6000 ký tự), vì section quá dài khiến câu hỏi mơ hồ, không rõ đáp án nằm ở đâu;
- nếu có mục con có tiêu đề thì không quá 2500 ký tự, để tránh hỏi ở mục cha khi đáp án thực ra nằm ở mục con.

Sau đó `_stratified_sample` **lấy mẫu phân tầng**:

- Chia section theo loại (point, clause, article, num, section...) và lấy lần lượt từ mỗi loại, để bộ test không bị dồn vào một loại.
- **Không chồng lấn**: không chọn cùng lúc một section và tổ tiên hay con cháu của nó. Nếu chọn cả "3.2" lẫn "3.2.1", hai câu hỏi có thể có cùng đáp án và việc chấm truy hồi sẽ bị nhập nhằng.
- Có `--seed` cố định nên chạy lại sẽ ra cùng tập section.

### 2.2. Bốn loại câu hỏi

| Loại | Cách tạo | Kiểm tra điều gì |
| --- | --- | --- |
| `reference` | Sinh theo mẫu, không dùng LLM: "What is Section 3.2.2 about?", "What does point b of paragraph 2 of Article 2 provide?" | Nhánh tra cứu trực tiếp theo số hiệu |
| `semantic` | LLM diễn đạt lại, **không** được nhắc số/tiêu đề mục, không chép câu trong tài liệu | Tìm theo nghĩa (vector) khi người dùng không dùng đúng từ của tài liệu |
| `factoid` | LLM hỏi một chi tiết cụ thể: con số, thời hạn, ô trong bảng | Tìm chi tiết chính xác (từ khóa), không bịa số |
| `unanswerable` | LLM nhìn mục lục tài liệu và đặt câu cùng chủ đề nhưng tài liệu **chắc chắn không** trả lời | Hệ thống có biết từ chối không |

Với `semantic` và `factoid`, LLM phải trả về thêm:

- `quote`: đoạn 1–2 câu **nguyên văn** trong section chứa đáp án;
- `answer`: câu trả lời ngắn, bám section.

### 2.3. Lọc tự động (không tốn thêm lời gọi LLM)

Mỗi câu LLM sinh ra phải qua các bước sau, sai một bước là bị loại:

1. **Đoạn trích phải có thật.** `quote_in(quote, section)` kiểm tra đoạn trích có nằm nguyên văn trong section không. Phép so khớp đã bỏ qua khác biệt về khoảng trắng và ký tự Markdown, và có phương án dự phòng chỉ so chữ và số. Nếu LLM bịa đoạn trích, câu hỏi bị loại.
2. **Câu semantic không được chép nguyên văn.** Nếu hơn 85% từ trong câu hỏi trùng với section thì câu đó thực chất là tìm từ khóa, không phải câu diễn đạt lại, nên bị loại.
3. **Không trùng lặp.** Hai câu giống nhau sau khi chuẩn hóa thì chỉ giữ câu đầu.
4. **Thu hẹp đáp án chuẩn.** `refine_gold` tìm mục con **sâu nhất** vẫn chứa đoạn trích và dùng mục đó làm `gold_path`. Ví dụ section được chọn là "Article 2" nhưng đoạn trích chỉ nằm trong "Paragraph 2" thì đáp án chuẩn là "Paragraph 2". Nhờ vậy có thể đo hệ thống trả về đúng mục chính xác hay chỉ trả về mục cha.

### 2.4. Lọc bằng critique LLM

Các bước trên không bắt được câu hỏi **mơ hồ** hoặc **vô ích**. Bước này dựa theo cookbook RAG evaluation của Hugging Face. Một LLM khác (model judge) chấm từng câu `semantic`/`factoid` theo 3 tiêu chí, thang 1–5:

| Tiêu chí | Câu hỏi đặt ra | 1 điểm | 5 điểm |
| --- | --- | --- | --- |
| `groundedness` | Section có trả lời câu này **rõ ràng, chỉ một đáp án** không? | Section không trả lời | Trả lời đầy đủ, một đáp án đúng |
| `standalone` | Hiểu được câu hỏi mà **không cần nhìn section** không? | Nhắc "this section", "the document", hoặc chung chung tới mức khớp nhiều tài liệu khác | Tự đủ nghĩa, cụ thể |
| `relevance` | Người dùng thật có hỏi câu này không? | Vô nghĩa, giả tạo, hỏi về định dạng | Câu hỏi tự nhiên, hữu ích |

Một số điểm thiết kế:

- **Nhận xét trước, điểm sau.** Prompt yêu cầu viết `evaluation` rồi mới cho `rating`, để model suy luận xong rồi mới chấm.
- **Mỗi mức điểm có mô tả cụ thể.** Thang điểm mơ hồ làm kết quả chấm dao động giữa các lần chạy.
- **Chỉ giữ câu đạt ≥ 4 ở cả ba tiêu chí** (`--min-score`). Điểm được lưu vào trường `critique` để người duyệt xem lại.
- Nếu lời gọi critique lỗi, câu hỏi vẫn được **giữ** với `critique` rỗng, không bị loại âm thầm.

`standalone` đặc biệt quan trọng với hệ thống này, vì khi chạy với phạm vi toàn bộ tài liệu, câu "What is the deadline?" có thể đúng ở section đã sinh ra nó nhưng khớp với hàng chục tài liệu khác. Retrieval khi đó bị tính là sai oan.

Critique loại khoảng 15–50% số câu tùy tài liệu, nên hãy **sinh dư** bằng cách tăng `--per-section` (ví dụ 4).

### 2.5. Người duyệt: bước không thể bỏ

Critique chỉ nhìn **một section**, nên không phát hiện được:

- **Câu trùng đáp án ở nhiều section.** Ví dụ "BLEU EN-DE là bao nhiêu?" có đáp án 28.4 ở Abstract, Results và trong bảng. Nếu `gold_path` chỉ ghi một chỗ, hệ thống tìm đúng chỗ khác vẫn bị tính là sai.
- **Lỗi parse tài liệu.** Ví dụ một bảng bị parser đặt sai section, kéo theo `gold_path` sai.
- Câu `unanswerable` thực ra **có** đáp án trong tài liệu.

Quy trình duyệt:

1. Mở file JSONL, đọc từng câu.
2. Sửa hoặc xóa câu chưa đạt; ghi lý do vào `notes`.
3. Đặt `"reviewed": true` cho câu đã duyệt.
4. Khi chạy chính thức, dùng `--reviewed-only`.

### 2.6. Định dạng một test case

```json
{
  "id": "nips-2017-attention-is-all-you-0054",
  "document": "NIPS-2017-attention-is-all-you-need-Paper.pdf",
  "question": "What is the dimensionality of the inner layer (dff) in the position-wise feed-forward networks?",
  "type": "factoid",
  "answerable": true,
  "gold_path": ["3. Model Architecture", "3.3. Position-wise Feed-Forward Networks"],
  "gold_refs": {"num": "3.3"},
  "gold_quote": "the inner-layer has dimensionality dff = 2048.",
  "reference_answer": "2048",
  "section_kind": "num",
  "critique": {"groundedness": 5, "standalone": 5, "relevance": 4},
  "reviewed": false,
  "notes": ""
}
```

| Trường | Dùng để |
| --- | --- |
| `document` | Tên file **đúng như trong DB** (cột `documents.filename`). Nếu sai tên, không câu nào khớp được. |
| `gold_path` | Chấm truy hồi và độ chính xác của mục trả về |
| `gold_refs` | Chấm trích dẫn số hiệu trong câu trả lời |
| `gold_quote` | Tính `quote_f1` |
| `reference_answer` | Đưa cho judge để chấm `correctness` |
| `answerable` | `false` thì chấm khả năng từ chối thay vì độ đúng |

---

## 3. Cách chấm hệ thống (`eval-run`)

### 3.1. Giai đoạn 1: truy hồi

Với mỗi câu có đáp án, `run_retrieval` chạy hàm `retrieve()` của hệ thống thật và ghi lại kết quả của **từng nhánh** để biết nhánh nào yếu:

| Nhánh | Là gì |
| --- | --- |
| `vector` | Tìm theo embedding (pgvector, cosine) |
| `keyword` | Full-text search của PostgreSQL |
| `hybrid` | Gộp vector và keyword bằng RRF (Reciprocal Rank Fusion) |
| `rerank` | Sắp xếp lại kết quả hybrid bằng reranker (LLM, Cohere hoặc cross-encoder) |
| `pipeline` | Kết quả cuối mà hệ thống dùng: tra số hiệu cộng với rerank |
| `reference` | Chỉ nhánh tra số hiệu; chỉ chấm các câu có số hiệu trong câu hỏi |

Mỗi nhánh trả về một danh sách mục đã xếp hạng. Một vị trí được tính là **trúng** khi đúng tài liệu và mục ở đó **bằng hoặc là mục cha** của `gold_path`. Lấy mục cha vẫn đọc được đáp án, nên vẫn tính là trúng. **Exact** chỉ tính khi đúng chính xác mục đó.

Các chỉ số, với N câu và `rank` là vị trí trúng đầu tiên (bắt đầu từ 0):

| Chỉ số | Công thức | Ý nghĩa |
| --- | --- | --- |
| Recall@k | số câu có `rank < k` / N | Tỉ lệ câu tìm thấy đáp án trong top k |
| Exact@k | như trên nhưng chỉ tính khớp chính xác | Hệ thống có chỉ đúng mục nhỏ nhất không |
| MRR@10 | trung bình `1 / (rank + 1)` | Đáp án nằm càng cao càng tốt: hạng 1 được 1 điểm, hạng 2 được 0.5 |
| nDCG@10 | trung bình `1 / log2(rank + 2)` | Giống MRR nhưng phạt nhẹ hơn khi đáp án ở hạng thấp |

Báo cáo còn tách Recall@5 theo loại câu hỏi. Nhờ đó có thể thấy, ví dụ, vector rất kém với câu `reference` (vì "Section 3.2.2" không mang nghĩa gì với embedding), và đó chính là lý do cần nhánh tra số hiệu.

### 3.2. Giai đoạn 2: end-to-end

`run_e2e` chạy toàn bộ: `retrieve()` rồi `generate_answer()`, đúng như khi người dùng hỏi qua API. Sau đó chấm:

| Chỉ số | Cách tính | Ý nghĩa |
| --- | --- | --- |
| `section_exact` | Mục chính (`primary`) trùng chính xác `gold_path` | Hệ thống trỏ đúng chỗ |
| `section_contains` | Trùng hoặc là mục cha | Trỏ đúng vùng, có thể rộng hơn cần thiết |
| `granularity` | Phân loại: `exact` / `broader` (rộng hơn) / `narrower` (hẹp hơn) / `wrong` (sai) / `no_answer` (không trả lời) | Cho biết sai theo kiểu nào |
| `answer_rate` | Tỉ lệ câu có đáp án mà hệ thống trả lời (`found=true`) | Hệ thống có quá rụt rè không |
| `quote_verified` | Đoạn trích của hệ thống có nguyên văn trong tài liệu | Chống bịa trích dẫn |
| `quote_f1` | Token F1 giữa đoạn trích của hệ thống và `gold_quote` | Trích có đúng đoạn chứa đáp án không |
| `citation_match` | Số hiệu nêu trong câu trả lời ("According to Section 5.2") khớp `gold_refs` | Người đọc có lần được đúng chỗ không |
| `faithfulness` | Judge chấm 0..1: tỉ lệ ý trong câu trả lời có trong nguồn | Mức bám nguồn, chống hallucination |
| `correctness` | Judge chấm `correct` / `partial` / `incorrect` so với `reference_answer` | Độ đúng của câu trả lời |
| `abstention` | Trên các câu `unanswerable`: tỉ lệ hệ thống trả lời "không tìm thấy" | Biết nói "không biết" |
| `latency_p50/p95` | Thời gian truy hồi cộng sinh câu trả lời | Trải nghiệm người dùng |

**Về judge (LLM chấm điểm):**

- Dùng model riêng, cấu hình qua `EVAL_JUDGE_MODEL` / `EVAL_JUDGE_MODEL_BEDROCK`. Tốt nhất là model mạnh hơn hoặc khác model trả lời, để giảm thiên vị khi model tự chấm bài của chính nó. Nếu tài khoản không có quyền dùng model này, hệ thống tự lùi về model trả lời và ghi model thực tế vào báo cáo end-to-end.
- Judge nhận: câu hỏi, câu trả lời mẫu, câu trả lời của hệ thống, và các nguồn hệ thống đã dùng.
- Chạy với `--no-judge` để bỏ bước này khi chỉ cần các chỉ số đo được bằng code (nhanh và không tốn tiền).

**Vì sao vừa có chỉ số đo bằng code, vừa có judge?** Chỉ số đo bằng code (`section_exact`, `quote_verified`, `citation_match`) khách quan và lặp lại được, nhưng không đánh giá được câu trả lời có *đúng ý* hay không. Judge đánh giá được ý nghĩa, nhưng tốn tiền và có thể dao động. Dùng cả hai thì bù cho nhau.

### 3.3. Ngưỡng đạt

Định nghĩa trong `report.py`:

| Chỉ số | Ngưỡng |
| --- | --- |
| retrieval.pipeline.recall@5 | ≥ 90% |
| retrieval.rerank.recall@5 | ≥ 85% |
| e2e.section_exact | ≥ 75% |
| e2e.quote_verified | ≥ 95% |
| e2e.quote_f1 | ≥ 80% |
| e2e.faithfulness | ≥ 95% |
| e2e.citation_match | ≥ 95% |
| e2e.abstention | ≥ 80% |

Chạy với `--strict` thì lệnh trả mã lỗi khi có chỉ số trượt ngưỡng, dùng để chặn merge trong CI.

---

## 4. Cách chạy

Backend chạy trong Docker (máy Windows chặn các thư viện native không được ký), nên các lệnh dưới đây chạy trong container `backend`. Thư mục `backend/storage` được mount vào `/app/storage`, nên dataset và báo cáo nằm trên máy bạn.

**Sinh bộ test:**

```powershell
docker exec chatbot_rag_openai-backend-1 python -m app.cli eval-generate /path/to/docs --out storage/eval/datasets/v2.jsonl --sections 20 --per-section 4 --unanswerable 8
```

| Tham số | Ý nghĩa |
| --- | --- |
| `--sections` | Số section lấy mẫu mỗi tài liệu |
| `--per-section` | Số câu LLM sinh cho mỗi section (sinh dư vì critique sẽ loại bớt) |
| `--unanswerable` | Số câu không có đáp án mỗi tài liệu |
| `--min-score` | Điểm critique tối thiểu (mặc định 4) |
| `--no-critique` | Bỏ bước critique |
| `--no-llm` | Chỉ sinh câu `reference` theo mẫu, miễn phí |

Lưu ý: tên file tài liệu dùng để sinh phải **trùng với tên trong DB**. File trong `storage/uploads` có tiền tố UUID, nên hãy chép ra thư mục khác với tên gốc trước khi sinh.

**Chạy đánh giá:**

```powershell
docker exec chatbot_rag_openai-backend-1 python -m app.cli eval-run storage/eval/datasets/v1.jsonl --backend db --out-dir storage/eval/reports
```

| Tham số | Ý nghĩa |
| --- | --- |
| `--stage retrieval\|e2e\|all` | Chỉ truy hồi (rẻ, nhanh), chỉ end-to-end, hoặc cả hai |
| `--backend db\|memory` | Dữ liệu đã nạp trong Postgres, hoặc dựng chỉ mục trong bộ nhớ từ file (`--docs`) để thử cấu hình khác mà không phải nạp lại DB |
| `--reranker llm\|bedrock\|cross_encoder\|none` | So sánh các reranker |
| `--scope all\|document` | Tìm trên mọi tài liệu, hoặc chỉ trong tài liệu của câu hỏi |
| `--types semantic,factoid` | Chỉ chạy một số loại câu |
| `--reviewed-only` | Chỉ chạy câu đã duyệt |
| `--no-judge` | Bỏ judge |
| `--strict` | Trả mã lỗi khi trượt ngưỡng |

**Kết quả** gồm 3 file trong `storage/eval/reports/`:

- `<thời điểm>-report.md`: báo cáo đọc được, gồm bảng ngưỡng, bảng chỉ số và các ca lỗi tiêu biểu;
- `<thời điểm>-summary.json`: số liệu tổng, dùng để so sánh giữa các lần chạy;
- `<thời điểm>-*-rows.jsonl`: kết quả **từng câu**, dùng để tìm nguyên nhân lỗi.

---

## 5. Cách đọc báo cáo và tìm nguyên nhân lỗi

Đọc từ trên xuống theo thứ tự sau:

1. **Bảng ngưỡng.** Chỉ số nào FAIL?
2. **Lỗi nằm ở truy hồi hay ở sinh câu trả lời?**
   - `pipeline.recall@5` thấp nghĩa là đoạn đúng không được đưa tới LLM, nên sửa truy hồi (chunking, embedding, từ khóa, reranker).
   - Recall tốt nhưng `section_exact` hoặc `correctness` thấp nghĩa là LLM có đoạn đúng mà vẫn trả lời sai, nên sửa prompt hoặc logic chọn nguồn.
3. **So các nhánh truy hồi.** Ví dụ hybrid tốt hơn hẳn vector thì từ khóa đang có ích; rerank kéo R@1 lên mạnh thì reranker đáng giữ dù tốn thêm một lời gọi LLM.
4. **Xem granularity.** Nhiều `broader` nghĩa là hệ thống trỏ về mục cha quá rộng; nhiều `no_answer` nghĩa là hệ thống từ chối quá nhiều.
5. **Mở file rows.** Lọc các câu sai và đọc `answer`, `quote`, `judge.reason` để thấy nguyên nhân cụ thể.

**Quan trọng: một chỉ số tệ chưa chắc là hệ thống tệ.** Hãy luôn kiểm tra xem lỗi nằm ở hệ thống, ở bộ test, hay ở chính cách đo. Ví dụ ở phần 6 có cả ba loại.

---

## 6. Ví dụ thật: đánh giá trên "Attention Is All You Need"

### 6.1. Sinh bộ test

- Lấy mẫu 19 section, mỗi section 4 câu, cộng 8 câu `unanswerable`.
- **Critique loại 13 câu.** Ví dụ:
  - "What is the arXiv identifier of the paper by Francois Chollet…?": relevance = 1, hỏi về danh sách tài liệu tham khảo.
  - "How many warmup steps were used during training?": standalone = 3, không nói rõ là mô hình nào.
- **Người duyệt loại thêm 6 câu** (lưu ở `v1.dropped.jsonl` kèm lý do), chủ yếu là câu trùng đáp án ở nhiều section mà critique không thể phát hiện. Ví dụ câu "28.4 BLEU" xuất hiện 3 lần với 3 `gold_path` khác nhau.
- **Kết quả: 77 câu**, gồm 13 reference, 28 semantic, 28 factoid và 8 unanswerable.

### 6.2. Kết quả truy hồi

| Nhánh | R@1 | R@5 | MRR@10 |
| --- | --- | --- | --- |
| vector | 63.8% | 91.3% | 0.763 |
| keyword | 37.7% | 85.5% | 0.572 |
| hybrid | 68.1% | 92.8% | 0.794 |
| rerank | 91.3% | 98.6% | 0.945 |
| pipeline | 92.8% | 100% | 0.958 |

Đọc bảng:

- **Hybrid tốt hơn từng nhánh riêng lẻ**, đúng như kỳ vọng của RRF.
- **Rerank là bước đóng góp nhiều nhất**: R@1 tăng từ 68% lên 91%.
- **Vector chỉ đạt 54% Recall@5 với câu `reference`**, còn nhánh tra số hiệu đạt 100%. Điều này cho thấy nhánh tra số hiệu là cần thiết.

### 6.3. End-to-end: lần chạy đầu tìm ra 2 lỗi

| Chỉ số | Lần 1 | Sau khi sửa |
| --- | --- | --- |
| section_exact | 98.6% | 100% |
| correctness | 98.6% | 100% |
| faithfulness | 98.6% | 99.9% |
| citation_match | **0%** | 100% |
| abstention | 100% | 100% |
| latency p50 / p95 | 5.3 s / 8.6 s | 5.1 s / 8.1 s |

**Lỗi 1: lỗi ở cách đo (`citation_match` = 0%).** Câu trả lời ghi "According to Section 5.2…", đúng hoàn toàn. Nhưng:

- heading "5.2. Hardware…" được lưu với khóa `num`, mà hàm chấm bỏ qua khóa `num`;
- "Section 1" lại được parse thành khóa `section`, không bao giờ trùng với gold.

Đã sửa `_citation_ok` trong `runner.py` để hai dạng so sánh được với nhau. Bài học: khi một chỉ số bằng 0% tròn, hãy nghi ngờ cách đo trước.

**Lỗi 2: lỗi ở hệ thống (câu "What is Section 5.4 about?" bị từ chối).** LLM trích toàn bộ section nhưng bỏ qua phần thân Table 2 nằm ở giữa. Mỗi đoạn văn đều đúng nguyên văn, nhưng ghép lại không còn là một chuỗi liền mạch trong tài liệu, nên bị quy tắc "đoạn trích phải được xác minh" từ chối. Đã sửa `quote_in` trong `rag.py`: nếu không khớp nguyên khối thì tách theo đoạn văn và chấp nhận khi **mọi đoạn đều có nguyên văn** trong tài liệu. Đoạn trích có thêm câu bịa vẫn bị từ chối.

Cả hai lỗi đều có test hồi quy trong `backend/tests/test_evaluation.py`.

### 6.4. Kết quả này nói lên điều gì và không nói lên điều gì

- **Có nói:** pipeline hoạt động đúng trên tài liệu này. Truy hồi, chọn mục, trích dẫn và từ chối đều tốt, và độ trễ khoảng 5–8 giây cho mỗi câu.
- **Không nói:** hệ thống sẽ tốt như vậy trên kho tài liệu thật. Bộ test này **quá dễ**, vì:
  - chỉ có 1 tài liệu, nên không có tài liệu nào gây nhiễu;
  - câu hỏi sinh từ chính section chứa đáp án, nên từ ngữ khá gần với tài liệu;
  - chưa có câu cần ghép thông tin từ nhiều section, và chưa có câu hỏi nối tiếp trong hội thoại.

Khi các chỉ số gần 100%, bộ test không còn phân biệt được cấu hình tốt và kém. Lúc đó cần làm bộ test khó hơn, không phải tự hào về con số.

---

## 7. Hạn chế và hướng phát triển

| Hạn chế | Hướng xử lý |
| --- | --- |
| Chỉ 1 tài liệu, chưa có nhiễu | Nạp thêm nhiều tài liệu, nhất là tài liệu cùng chủ đề dễ nhầm, rồi sinh lại |
| Câu hỏi do LLM sinh, gần từ ngữ của tài liệu | Bổ sung câu hỏi thật của người dùng (từ log), viết tay vài chục câu khó |
| Không có câu nhiều bước hoặc cần tổng hợp | Thêm loại câu cần 2–3 section để trả lời |
| Không đánh giá hội thoại nhiều lượt | Hệ thống hiện chưa dùng lịch sử hội thoại; khi thêm tính năng này cần thêm loại test tương ứng |
| Một câu chỉ có một `gold_path` | Cho phép nhiều `gold_path` khi đáp án hợp lệ nằm ở nhiều chỗ |
| Judge có thể dao động | Giữ temperature 0, chạy lại khi thay đổi lớn, đối chiếu với điểm của người trên một mẫu nhỏ |
| Chưa chạy tự động | Đưa `eval-run --backend memory --strict` trên bộ đã duyệt vào CI |
| Chưa so sánh được giữa các lần chạy | Lưu `summary.json` theo phiên bản code/cấu hình và vẽ xu hướng |

**Nguyên tắc chung:** bộ test là một phần của sản phẩm. Mỗi khi người dùng gặp một câu trả lời sai, hãy thêm câu đó vào bộ test (sau khi duyệt), để lỗi đã sửa không quay lại.
