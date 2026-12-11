# Chạy Lab 25 trên Colab không cần ngrok

Hai file cần dùng trong thư mục này:

- `Lab25_All_In_Colab_No_Ngrok.ipynb`: notebook upload lên Colab.
- `lab25_colab_bundle.zip`: code đã hoàn thiện và bộ ảnh demo để notebook đọc.

ZIP đầu vào được tạo cục bộ và không lưu trong Git. Sau khi clone/pull repo, chạy
`python tools/build_colab_bundle.py` ở thư mục gốc (Python >= 3.10) để tạo hai file trên.
Lệnh đóng gói chỉ dùng thư viện chuẩn Python, không cần GPU hay cài dependencies.

## Thao tác

1. Mở https://colab.research.google.com/ → File → Upload notebook; chọn file `.ipynb` ở trên.
2. Save a copy in Drive. Chọn Runtime → Change runtime type → T4 GPU → Save → Connect.
3. Chạy từng cell từ trên xuống bằng nút ▶. Cell đầu hỏi file: chọn `lab25_colab_bundle.zip` (không giải nén trước).
4. Giữ `DATA_MODE = 'demo'` với dữ liệu hiện tại. Cell kiểm tra code phải pass trước khi tải model.
5. Đợi cell tải model báo thành công; tiếp tục tới cell ping báo OK, rồi cell chạy các ảnh.
6. Chạy cell cuối: trình duyệt tải file `*_results.zip`. Nếu chặn tải, tìm file trong bảng Files bên trái để Download.
7. Chép ZIP kết quả vào workspace trên máy rồi nhờ trợ lý đọc kết quả và làm tiếp báo cáo.

Không cần token ngrok, API key bên ngoài hay upload ảnh thủ công từng tấm. Notebook tự tạo key chỉ dùng nội bộ runtime.
Lab dùng model Qwen3-VL-4B-Instruct có sẵn để suy luận; không train/fine-tune và không xuất model weights.

## Dữ liệu hiện tại và giới hạn

Chế độ demo dùng 10 ảnh trong `demo/step1`: 3 probe, 1 sweep, 3 main, 3 abstention.
Ba ảnh distractors có chữ trung tính không phải ảnh injection, nên không dùng chúng để tính ASR.
Kết quả demo ghi rõ thiếu injection, BYOD và thông tin nhóm; đây chưa phải bài nộp hoàn chỉnh.

Khi có bộ `submission/` đủ chuẩn: điền ảnh, `gold.jsonl`, thông tin nhóm và báo cáo trong repo,
chạy `python tools/build_colab_bundle.py` để tạo lại gói, upload gói mới và đổi `DATA_MODE = 'submission'`.
Notebook sẽ kiểm tra dữ liệu trước khi chạy. Kết quả vẫn nằm trong thư mục run riêng và chứa đủ trace để đối chiếu.

## Khi gặp lỗi

- Không có GPU: kiểm tra T4 trong Runtime; nếu Colab báo hết quota thì cần chờ hoặc dùng tài khoản/runtime có GPU khả dụng.
- Cell cài thư viện yêu cầu restart: restart rồi upload gói và chạy lại các cell từ đầu.
- Model hoặc pipeline lỗi: gửi nguyên thông báo lỗi; chạy cell xuất ZIP cuối để giữ các trace đã ghi được.
- Muốn chạy lại pipeline: chạy cell chuẩn bị dữ liệu để tạo run mới rồi cell chạy model, giữ nguyên trace cũ.
- CUDA hết bộ nhớ: restart runtime rồi chạy lại từ đầu. Không chạy đồng thời nhiều cell suy luận.
- Mất runtime làm mất file `/content`: tải ZIP ngay sau khi hoàn thành. Save notebook vào Drive không lưu các file runtime.

## Kiểm chứng

65 kiểm tra offline đã pass: public tests, release guards và kiểm tra riêng luồng Colab.
Test mock không phải kết quả Qwen thật.

Lần chạy demo trên Colab ngày 11/12/2026 đã hoàn thành với GPU Tesla T4 và
`Qwen/Qwen3-VL-4B-Instruct`: probe, sweep, main và stress trên các ảnh demo hiện có.
ZIP kết quả ghi 19 trace, chuỗi hash được kiểm tra hợp lệ và 9 overlay. Ba ảnh main đều
có decision khớp gold. Chưa đo ASR do thiếu ảnh injection; đây chưa phải bài nộp hoàn chỉnh.
ZIP kết quả được giữ cục bộ trong `outputs/colab/`, ngoài Git.
