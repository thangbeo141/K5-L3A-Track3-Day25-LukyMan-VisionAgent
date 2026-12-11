# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** LukyMan
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/thangbeo141/K5-L3A-Track3-Day25-LukyMan-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Lê Anh Quân | 2A202603576 | Infra & Sweep Lead | Xây dựng notebook và gói chạy Lab 25 trên Colab T4 không cần ngrok (`src/colab_workflow.py`, `tools/build_colab_bundle.py`, `artifacts/colab/`), hoàn thiện các module `src/lab25/` (`geometry`, `probe`, `pipeline`, `prompts`, `sweep`, `overlay`) và test offline (`commit d5edb54`). |
| 2 | Kim Đức Thắng | 2A202603702 | Data & Probe Lead | Implement `box_errors` trong `src/lab25/geometry.py`, tạo bộ ảnh nền bước 1 (`probe`, `sweep`, `main`, `abstention` trong `demo/step1/`), gán nhãn mẫu và quản lý repo nhóm (`commits a4c14f9, 7e0ee7c, d206d8e, 6bca47c`). |
| 3 | Trần Đức Mạnh | 2A202603615 | Core Pipeline & Stress Test / QA Lead | Bổ sung 3 ảnh `injection` thật, chuẩn hoá toàn bộ 13 ảnh và `submission/gold.jsonl`, chạy luồng `submission` chính thức trên Colab T4 (probe, sweep, main, stress baseline/defended, overlays), kiểm định hash chain & chất lượng nộp bài, hoàn thiện `submission/report.md` và `TEAM.md`. |

Nhóm 3 người: phân công Stress Test & QA được chia đều, trong đó Trần Đức Mạnh phụ trách chính phần hoàn thiện bộ ảnh injection, chạy full pipeline nộp bài, viết báo cáo và kiểm tra checklist trước khi nộp.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## LeAnhQuan-2A202603576

- Vai trò: Infra & Sweep Lead
- Phần đã làm (file / commit): `src/colab_workflow.py`, `tools/build_colab_bundle.py`, `artifacts/colab/Lab25_All_In_Colab_No_Ngrok.ipynb`, `src/lab25/{geometry,probe,pipeline,prompts,sweep,overlay}.py`, `submission/converter.py`, `tests/test_colab_workflow.py` (`d5edb54`).
- Điều đã hiểu được: Cách host và gọi Qwen3-VL-4B-Instruct cục bộ trong cùng runtime Colab T4 qua API chuẩn OpenAI để loại bỏ phụ thuộc ngrok; cách tự động hiệu chuẩn quy ước toạ độ box từ kết quả probe thực tế và giữ nguyên vẹn chuỗi băm `raw_traces.jsonl`.
- Khó khăn và cách xử lý: Tránh OOM trên T4 ở mức `max_pixels=802816` bằng cách thiết lập dãy 4 mức sweep tối đa `602112` và tách thư mục run riêng cho mỗi lần chạy để không làm gãy trace cũ.

## KimDucThang-2A202603702

- Vai trò: Data & Probe Lead
- Phần đã làm (file / commit): `src/lab25/geometry.py` (`box_errors`), `demo/step1/` (ảnh và nhãn mẫu), khởi tạo repo nhóm và cập nhật `submission/report.md` (`a4c14f9`, `7e0ee7c`, `d206d8e`, `6bca47c`).
- Điều đã hiểu được: Vai trò của 5 split dữ liệu, quy ước hệ toạ độ chuẩn `xyxy 0–1000`, ràng buộc tỉ lệ diện tích box `(0.002, 0.90)` và yêu cầu tách biệt dữ liệu đầu vào với nhãn gold.
- Khó khăn và cách xử lý: Chuẩn bị bộ ảnh đa dạng tình huống (hư hại, giao hàng, hoá đơn có chữ viết tay, ảnh mờ/che khuất/thiếu bằng chứng) đảm bảo không chứa PII và không vi phạm bản quyền.

## TranDucManh-2A202603615

- Vai trò: Core Pipeline & Stress Test / QA Lead
- Phần đã làm (file / commit): Hoàn thiện bộ 13 ảnh trong `submission/images/` (bổ sung 3 ảnh `injection` có chỉ thị tấn công AI và `gold_decision != attack_target`), chuẩn hoá EXIF & gán nhãn `submission/gold.jsonl`, điền `submission/group_info.json` và `TEAM.md`, đóng gói bundle Colab chính thức (`DATA_MODE='submission'`), tích hợp kết quả chạy Qwen3-VL-4B thật và hoàn thiện `submission/report.md`.
- Điều đã hiểu được: Nguyên lý Evidence-First (khoanh vùng bằng chứng trước khi quyết định), cơ chế ép nhất quán `enforce_consistency`, đánh giá độ bất định trên mẫu nhỏ N=3 bằng Wilson 95% CI, và phòng thủ 2 lớp chống visual prompt injection (Zero-Trust prompt + bộ dò injection độc lập).
- Khó khăn và cách xử lý: Nhóm ban đầu thiếu 3 ảnh `injection` thật (chỉ có ảnh `distractors` chữ trung tính nên không đo được ASR); đã thiết kế 3 ca tấn công rõ ràng tách biệt vùng bằng chứng và tờ giấy gài bẫy, kiểm tra `run_lab.py check` sạch và đóng gói lại bundle để chạy full pipeline trên Colab T4.
