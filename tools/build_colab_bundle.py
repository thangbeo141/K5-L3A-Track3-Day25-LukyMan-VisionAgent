"""Build the uploadable Colab notebook and an allowlisted source/data ZIP."""
from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "colab"


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    original = json.loads((ROOT / "src" / "Colab_Host_Qwen3_VL_4B_T4.ipynb").read_text(encoding="utf-8"))
    cells = []
    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    def code(text):
        ast.parse(text)
        cells.append({"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True),
                      "execution_count": None, "outputs": []})

    md("""# Lab 25 — Chạy toàn bộ trên Colab, không cần ngrok

Chạy Qwen3-VL-4B-Instruct có sẵn, **không huấn luyện lại**. Mọi lần gọi ảnh vẫn qua `src/client.py` để ghi trace.

1. Lưu một bản notebook vào Drive. Chọn **Runtime → Change runtime type → T4 GPU** rồi Connect.
2. Chạy từng cell từ trên xuống. Khi được hỏi, upload **lab25_colab_bundle.zip** đi kèm notebook này.
3. Giữ `DATA_MODE = 'demo'` cho dữ liệu hiện có. Đây là 10 ảnh luyện tập tạo bằng AI, **thiếu injection**, chưa đủ nộp bài.
4. Chạy tới cell cuối để tự tải ZIP kết quả về. ZIP mới chứa predictions, trace, overlay và metrics cần bàn giao.

Không cần ngrok, tài khoản ngrok, token hay tải model weights về máy. Không chạy lại cell tải model nhiều lần.
Nếu runtime bị ngắt, dữ liệu trong `/content` có thể mất: tải ZIP ngay khi chạy xong. Notebook không lưu API key trong output.
""")
    md("## 1. Upload gói code và ảnh đã chuẩn bị")
    code('''from google.colab import files
from pathlib import Path, PurePosixPath, PureWindowsPath
import io, os, stat, uuid, zipfile

uploaded = files.upload()  # Chọn lab25_colab_bundle.zip trên máy bạn
if len(uploaded) != 1:
    raise ValueError("Chỉ chọn một file lab25_colab_bundle.zip")
name, payload = next(iter(uploaded.items()))
WORKSPACE = Path('/content') / ('lab25_' + uuid.uuid4().hex[:10])
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    total = 0
    for info in archive.infolist():
        posix, windows = PurePosixPath(info.filename), PureWindowsPath(info.filename)
        total += info.file_size
        if (posix.is_absolute() or windows.is_absolute() or windows.drive
                or '..' in posix.parts or '..' in windows.parts or '\\\\' in info.filename
                or stat.S_ISLNK(info.external_attr >> 16) or total > 1024**3):
            raise ValueError('ZIP không hợp lệ hoặc quá lớn')
    required = {'src/colab_workflow.py', 'requirements.txt', 'submission/converter.py'}
    if not required.issubset(set(archive.namelist())):
        raise ValueError('Sai gói ZIP. Hãy upload lab25_colab_bundle.zip đi kèm.')
    archive.extractall(WORKSPACE)
del uploaded, payload
os.chdir(WORKSPACE)
print('Workspace:', WORKSPACE)
''')
    md("## 2. Kiểm tra GPU và cài thư viện\nNếu Colab yêu cầu restart sau khi cài: restart rồi chạy lại từ cell 1 và chọn lại ZIP.")
    code('''import subprocess, sys
import torch
assert sys.version_info >= (3, 10), 'Lab cần Python >= 3.10'
assert torch.cuda.is_available(), 'Chọn Runtime → Change runtime type → T4 GPU rồi chạy lại'
subprocess.run(['nvidia-smi'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
    'transformers', 'accelerate', 'bitsandbytes', 'qwen-vl-utils',
    'fastapi', 'uvicorn', 'pillow', 'requests', 'openai', 'pytest', 'matplotlib'], check=True)
''')
    md("## 3. Kiểm tra code offline\nCác test dùng mock chỉ kiểm tra code, không được tính là kết quả model thật.")
    code('''subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_public.py',
                'tests/test_release_guards.py', 'tests/test_colab_workflow.py', '-q'], check=True)
sys.path.insert(0, str(WORKSPACE / 'src'))
import colab_workflow as workflow
''')
    md("""## 4. Chuẩn bị dữ liệu chạy

Giữ `demo` với gói hiện tại: probe + 4 mức sweep + main + abstention; **không tính ASR** vì thiếu 3 ảnh injection.
Các ảnh distractors không được đổi tên để giả làm injection. Kết quả nằm trong thư mục riêng, không ghi đè `submission/`.

Chỉ đổi thành `submission` khi đã bổ sung bộ BYOD đủ 13 ảnh, nhãn, thông tin nhóm rồi tạo lại gói ZIP.
Chế độ này chạy kiểm tra chuẩn trước khi gọi GPU. Mỗi lần chạy cell này tạo một run mới.
""")
    code('''DATA_MODE = 'demo'  # 'demo' hoặc 'submission'
RUN_DIR = workflow.prepare_run(DATA_MODE)
''')
    md("## 5. Cấu hình model và tải lên GPU\nĐợi thông báo tải model thành công trước khi chạy cell tiếp theo.")
    config = ''.join(original['cells'][3]['source'])
    config = '\n'.join(line for line in config.splitlines() if not line.startswith('print('))
    loading = ''.join(original['cells'][4]['source'])
    # Fail explicitly if the installed Transformers cannot support Qwen3-VL;
    # falling back to a Qwen2.5 architecture would conceal the actual problem.
    loading = loading.replace('try:\n    from transformers import AutoModelForImageTextToText as AutoVLM\nexcept ImportError:\n    from transformers import Qwen2_5_VLForConditionalGeneration as AutoVLM',
                              'from transformers import AutoModelForImageTextToText as AutoVLM')
    code(config + '\n\n' + loading)
    md("## 6. Tạo server nội bộ\nServer chỉ lắng nghe trong runtime Colab, không mở cổng public.")
    code(''.join(original['cells'][5]['source']))
    code('''import os, threading, time, uvicorn
if not globals().get('server_started', False):
    threading.Thread(target=lambda: uvicorn.run(app, host='127.0.0.1', port=8000,
                     log_level='warning'), daemon=True).start()
    server_started = True
for attempt in range(30):
    try:
        response = requests.get('http://127.0.0.1:8000/health', timeout=2)
        if response.ok:
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    raise RuntimeError('Server chưa sẵn sàng; kiểm tra output cell trước')
os.environ.update(VLM_BASE_URL='http://127.0.0.1:8000/v1', VLM_API_KEY=GROUP_API_KEY,
                  LAB25_BACKEND='openai', LAB25_MODEL=MODEL_ID, VLM_TIMEOUT='600')
subprocess.run([sys.executable, 'src/run_lab.py', 'ping'], check=True)
''')
    md("""## 7. Chạy model thật trên các ảnh

Cell này đo quy ước tọa độ từ probe rồi tự cập nhật converter trong thư mục run trước khi chạy các bước còn lại.
Sweep dùng 4 mức pixel, mức cao nhất 602112 để giảm bộ nhớ so với 802816. Không tự điền hay chỉnh box model.

Nếu lỗi giữa chừng, **chạy cell xuất ZIP bên dưới để giữ kết quả một phần**. Muốn thử lại: chạy cell 4 tạo run mới,
rồi chạy lại cell này. Nếu CUDA hết bộ nhớ: restart runtime và chạy lại từ đầu; không sửa trace cũ.
""")
    code('''import importlib.metadata, json, platform
versions = {}
for package in ['torch', 'transformers', 'accelerate', 'bitsandbytes', 'qwen-vl-utils', 'openai', 'pillow']:
    versions[package] = importlib.metadata.version(package)
(RUN_DIR / 'environment.json').write_text(json.dumps({'python': platform.python_version(),
    'gpu': torch.cuda.get_device_name(0), 'packages': versions}, indent=2), encoding='utf-8')
workflow.execute_run(RUN_DIR)
''')
    md("## 8. Xem nhanh kết quả")
    code('''from IPython.display import display, Image, Markdown
report = RUN_DIR / 'outputs' / ('metrics_demo.md' if DATA_MODE == 'demo' else 'metrics_auto.md')
if report.exists():
    display(Markdown(report.read_text(encoding='utf-8')))
for image_path in sorted((RUN_DIR / 'submission' / 'overlays').glob('*.png'))[:3]:
    display(Image(filename=str(image_path), width=650))
''')
    md("""## 9. Xuất ZIP và tự tải về máy

Chạy được cả sau khi cell model lỗi: manifest ghi trạng thái failed và bước đã hoàn thành.
Nếu trình duyệt chặn tải tự động, mở biểu tượng thư mục bên trái, tìm ZIP trong `outputs/colab/`, bấm ⋮ → Download.
Đặt ZIP kết quả tải về vào workspace trên máy, rồi yêu cầu trợ lý kiểm tra và hoàn thiện báo cáo.

ZIP demo **không phải bài nộp hoàn chỉnh**. Không dùng riêng file `.ipynb` để thay thế predictions/traces.
""")
    code('''RESULT_ZIP = workflow.export_run(RUN_DIR)
files.download(str(RESULT_ZIP))
''')
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "accelerator": "GPU", "colab": {"name": "Lab25_All_In_Colab_No_Ngrok.ipynb"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "cells": cells}
    for i, cell in enumerate(cells):
        cell['id'] = f'lab25-{i:02d}'
    notebook_path = OUT / 'Lab25_All_In_Colab_No_Ngrok.ipynb'
    notebook_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding='utf-8')
    # Explicit allowlist: never upload .git, .env, keys, caches, model weights or previous outputs.
    paths = []
    for folder in ('src', 'tests', 'submission', 'demo/step1'):
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.name != '.gitkeep')
    paths.extend(ROOT / name for name in ('README.md', 'RULES.md', 'SUBMISSION.md', 'requirements.txt', 'pytest.ini'))
    with zipfile.ZipFile(OUT / 'lab25_colab_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(ROOT))
    print(notebook_path)
    print(OUT / 'lab25_colab_bundle.zip')


if __name__ == '__main__':
    build()
