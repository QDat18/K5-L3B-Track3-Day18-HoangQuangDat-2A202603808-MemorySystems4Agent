# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Hoàng Quang Đạt
- **MSSV:** 2A202603808
- **Thư mục / Repo:** `K5-L3B-Track3-Day18-HoangQuangDat-2A202603808-MemorySystems4Agent` (commit gốc trước khi làm bài: `fab9df1`)
- **Môi trường chạy thực tế:** Windows, Python `3.14.7` trong `.venv`
- **Lệnh cài đặt và kiểm chứng từ root repo:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  python -m pip install -r lab/config/requirements.txt
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
  python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
  python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
  ```

## Thiết kế CP1–CP3

Mình tách hệ thống nhớ của agent thành ba lớp rõ ràng thay vì dồn hết vào một `dict` trên RAM:

1. **Short-term (trong thread):** `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ giữ `SessionState.messages` theo `thread_id`. Sang thread mới là quên hoàn toàn và không tạo `User.md`.
2. **Persistent profile (`User.md`):** `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` thành `<state_dir>/profiles/<user>/User.md`. Để tránh lỗi bảo mật đường dẫn, `path_for` chặn `..`, `/`, `\`, `:`, null byte, chuẩn hóa ký tự lạ kèm hậu tố SHA-256 ngắn để hai user hợp lệ khác nhau không bao giờ ghi đè nhau, và kiểm tra `is_relative_to(root_dir)`. Khi ghi file mình dùng `write_bytes` chuẩn UTF-8 để `file_size()` khớp từng byte trên Windows (tránh lệch `\r\n`). Hồ sơ lưu dạng danh sách Markdown `- <key>: <value>` theo `PROFILE_FIELDS`; khi có fact mới thì `write_text`, còn khi đính chính fact cũ thì gọi `edit_text(..., count=1)`.
3. **Compact memory:** `CompactMemoryManager` (`lab/src/memory_store.py`) theo dõi từng `thread_id`. Khi tổng token (tính bằng `estimate_tokens`: `0` nếu chuỗi rỗng, `max(1, ceil(len(stripped) / 4))`) vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, phần tin nhắn cũ được tách ra nén bởi `summarize_messages`, giữ nguyên `keep_messages` tin nhắn mới nhất và tăng `compactions` lên 1. Các fact ổn định trích từ phần cũ được giữ lại trong `pinned_facts` để nén nhiều lần không làm mất thông tin nền như tên người dùng.

Về phần lọc dữ liệu đầu vào (`extract_profile_updates`), mình dùng `split_sentences` tách câu, loại bỏ câu hỏi (cả câu kết thúc bằng `?` lẫn câu mệnh lệnh hỏi lại như *"nhắc lại..."*, *"tóm tắt..."*), rồi tách mệnh đề để bỏ qua các đoạn phủ định (`không còn ở`, `không sống ở`...) và nhiễu (`chỉ là câu đùa`, `chỉ là nơi đi họp`, `công tác`, `du lịch`...). Nhờ vậy câu đính chính kiểu *"không còn ở Đà Nẵng, chuyển sang Huế"* chỉ giữ lại `Huế`. Logic trả lời dùng chung `answer_from_facts` được đặt trong `memory_store.py` để cả `BaselineAgent` và `AdvancedAgent` dùng chung cách đối chiếu.

## Hai bảng benchmark CP4

Số liệu dưới đây lấy nguyên văn từ log chạy thật tại [lab/results/benchmark.txt](../../lab/results/benchmark.txt):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3292 | 14765 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 2987 | 18158 | 0.57 | 3.21 | 202 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2711 | 22630 | 0.00 | 0.50 | 0 | 0 |
| Advanced | 2693 | 8210 | 0.33 | 2.33 | 250 | 8 |

**Định nghĩa phép đo và tính lặp lại:**
- **Cross-session recall:** Chuẩn hóa Unicode NFC và `casefold()` trước khi so khớp từng chuỗi trong `expected_contains`: đủ hết = `1.0`, có một phần = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Response quality (0–5):** Dùng công thức heuristic offline: `score = 4.0 * recall_points + 0.5 (nếu len >= 8) + 0.5 (nếu không phải câu từ chối "chưa có thông tin" / "không biết")`, kẹp trong `[0.0, 5.0]`. Đây chỉ là điểm đo cấu trúc câu trả lời offline, không phản ánh năng lực hiểu ngữ nghĩa của LLM thật.
- **Phạm vi cộng & cô lập state:** Mọi chỉ số `Agent tokens only`, `Prompt tokens processed` và `Compactions` đều cộng cả training thread lẫn từng recall thread (mỗi câu recall chạy trên một thread mới hoàn toàn). Mỗi suite và mỗi agent chạy trong `tempfile.TemporaryDirectory()` riêng, rồi tự dọn sau khi chạy. Mình đã chạy `python lab/src/benchmark.py` hai lần liên tiếp và kết quả khớp nhau tuyệt đối từng con số.

## Phân tích và test CP5

- **Nhớ qua instance mới & bài toán trade-off token:** Ở Standard benchmark, `AdvancedAgent` đạt recall `0.57` (so với `0.00` của `BaselineAgent` vốn quên sạch khi đổi thread), nhưng `Prompt tokens processed` lại cao hơn (`18158` so với `14765`). Lý do rất dễ hiểu: hội thoại trong Standard khá ngắn nên chưa chạm ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`), trong khi mọi lượt ở Advanced đều phải cõng thêm toàn bộ nội dung `User.md` vào prompt. Ngược lại, ở Long-Context Stress (16 lượt dài), compact kích hoạt `8` lần, kéo `Prompt tokens processed` từ `22630` xuống còn `8210` (giảm khoảng 63.7%).
- **Rủi ro của hệ thống nhớ offline:**
  - *Memory growth & fact sai:* `User.md` chỉ tăng nhẹ (202–250 bytes) vì lưu dạng key-value gọn. Tuy nhiên nếu regex trích nhầm một câu nhiễu, fact sai sẽ nằm lì trong hồ sơ và ảnh hưởng mọi phiên sau cho tới khi bị ghi đè.
  - *Summary mất thông tin:* Khi nén nhiều vòng, các đoạn hội thoại không khớp pattern `extract_profile_updates` bị cắt ngắn thành snippet rồi dần trôi mất.
  - *Giới hạn so khớp chuỗi:* Recall của Advanced mới đạt `0.57` (Standard) và `0.33` (Stress) vì nhiều câu trong dataset diễn đạt tự nhiên (không rơi đúng vào các mẫu regex cứng như *"tập trung vào..."*, *"bé corgi..."* hay tách ý bằng ngữ cảnh ngầm). Ngoài ra so khớp chuỗi không kiểm tra được trường hợp câu trả lời nhắc cả fact cũ lẫn fact mới nếu không test phủ định riêng.
- **Bốn test cá nhân và lỗi đã tự bắt được:**
  - Mình hoàn thiện 4 test trong [lab/tests/student/test_agents.py](../../lab/tests/student/test_agents.py): `test_user_markdown_read_write_edit` (CRUD + tách user), `test_compact_trigger` (kích hoạt nén + giữ `keep_messages`), `test_cross_session_recall` (so Baseline vs Advanced qua instance mới + correction + nhiễu ngoài dataset với user `"dat"`), và `test_compact_reduces_prompt_load_on_long_thread`.
  - **Lỗi thực tế mình gặp khi chạy thử:** Lúc mới chạy CP1, `test_repeated_compaction_preserves_earlier_stable_fact` fail vì `_NAME_RE` thiếu cờ không phân biệt hoa/thường ở chữ `"Mình"` đầu câu nên bỏ sót `"Mình tên là Ngọc An."`. Sau đó khi chạy benchmark CP4, mình lại phát hiện một lỗi nữa: các câu hỏi recall dạng mệnh lệnh kết thúc bằng dấu chấm (như `"Nhắc lại style trả lời mình thích và đồ uống yêu thích của mình."`) không bị `_is_question` chặn lại, khiến `extract_profile_updates` tưởng đó là câu khẳng định và ghi đè rác vào `User.md`. Sau khi sửa prefix `(?i:...)` cho `_NAME_RE` và bổ sung các cụm hỏi mệnh lệnh vào `_QUESTION_PHRASES`, toàn bộ test đều xanh (`27 passed` ở [lab/results/pytest-core.txt](../../lab/results/pytest-core.txt), `4 passed` ở [lab/results/pytest-student.txt](../../lab/results/pytest-student.txt), tổng `51 passed` khi chạy `test_lab.py -q`, và `check_frozen.py` báo `39/39` OK).

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (`0/10`: chưa triển khai confidence threshold, memory decay hay live mode).
- **Tự chấm phần bắt buộc (`97/100`):**

| Mã | Tiêu chí | Điểm tối đa | Tự chấm | Ghi chú |
|---|---|---:|---:|---|
| C1 | Estimator dùng chung, ổn định | 5 | 5 | `estimate_tokens` dùng chung, xác định, trả `0` khi rỗng |
| C2 | CRUD hồ sơ và đường dẫn user | 10 | 10 | `UserProfileStore` đủ read/write/edit, chặn path traversal, tách user |
| C3 | Compact có tác dụng | 15 | 15 | Giữ `keep_messages`, kế thừa `pinned_facts`, giảm prompt load rõ rệt |
| C4 | Baseline và counter | 10 | 10 | Nhớ cùng thread, quên thread mới, không tạo `User.md` |
| C5 | Persistent recall | 15 | 15 | Đọc lại `User.md` sau khi tạo instance mới, prompt gồm đủ 3 lớp |
| C6 | Correction, nhiễu, tách user | 10 | 8 | Xử lý được correction/nhiễu cơ bản và pass autograder, nhưng regex còn bỏ sót một số cách diễn đạt tự nhiên trong dataset (recall `0.57` / `0.33`) |
| C7 | Định nghĩa chỉ số | 10 | 10 | Đủ 6 cột, recall `0/0.5/1`, công thức quality `0–5` rõ ràng |
| C8 | Giao thức benchmark | 10 | 9 | Đúng thứ tự, thread recall mới, state sạch, lặp lại 100%; trừ nhẹ 1đ vì recall Advanced trên dataset chưa tối ưu hết |
| C9 | Test cá nhân | 5 | 5 | Đủ 4 test trong `test_agents.py` có assertion thật, `4 passed` |
| C10 | Báo cáo và bằng chứng | 10 | 10 | Đúng tên `2A202603808_HoangQuangDat.md`, đủ 3 log thật, phân tích đầy đủ |
| | **Tổng bắt buộc** | **100** | **97** | **Bonus: 0/10** |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI & phần hỗ trợ:** Mình có sử dụng trợ lý AI để rà soát yêu cầu từ `docs/contracts.md`, gợi ý cấu trúc regex tiếng Việt cho `extract_profile_updates` và kiểm tra tính nhất quán của giao thức benchmark trong `benchmark.py`. Toàn bộ code, test và số liệu đều do mình tự chạy kiểm chứng lại trên máy bằng `pytest` và `benchmark.py`.
- **Tài liệu tham khảo:** Các tài liệu hướng dẫn có sẵn trong thư mục `docs/` (`contracts.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `RULES.md`).
- **Khó khăn lớn nhất:** Cân bằng bộ trích xuất fact sao cho vừa bắt được thông tin tiếng Việt tự nhiên, vừa không ăn nhầm câu hỏi mệnh lệnh hay chi tiết tạm thời (đi họp, công tác, đùa), và không vi phạm nguyên tắc không hardcode theo chuỗi đáp án của dataset.

