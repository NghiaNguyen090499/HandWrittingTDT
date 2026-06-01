# Vietnamese Handwritten OCR with Improved TrOCR

Pipeline fine-tune TrOCR cho VNOnDB, có 3 hướng cải tiến:

- 2D positional encoding cho ViT encoder.
- Diacritic-aware auxiliary loss cho dấu tiếng Việt.
- Curriculum learning theo `word -> line -> paragraph`.

## Repository Layout

```text
main/
  config.py                  # cấu hình model/data/train
  dataset.py                 # VNOnDB Dataset + DataLoader
  improved_trocr.py          # build TrOCR + các cải tiến
  positional_encoding_2d.py  # 2D positional encoding
  diacritic_attention.py     # auxiliary loss cho vùng dấu
  curriculum_trainer.py      # training loop curriculum
  train.py                   # CLI entrypoint

HandWritting_NGHIA/
  01_convert_inkml.py
  02_dataset.py
  03_train.py
  04_evaluate.py
```

Data, checkpoints, virtualenv và cache được ignore khỏi Git. Đặt dữ liệu processed theo cấu trúc:

```text
HandWritting_NGHIA/data/processed/
  word/{train,val,test}/labels.txt
  line/{train,val,test}/labels.txt
  paragraph/{train,val,test}/labels.txt
```

Mỗi `labels.txt` có format:

```text
image_name.png<TAB>ground truth text
```

## Setup

Tạo môi trường Python:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Với GPU NVIDIA, cài PyTorch đúng CUDA theo hướng dẫn chính thức của PyTorch nếu lệnh trên cài bản CPU.

## Train on RTX GPU

RTX 5060 nên chạy CUDA, mixed precision mặc định bật:

```bash
python -m main.train \
  --config improved \
  --device cuda \
  --batch_size 4 \
  --grad_accum_steps 2 \
  --num_workers 4 \
  --output_dir checkpoints
```

Nếu VRAM dư, tăng `--batch_size` lên `8`. Nếu out-of-memory, giảm batch hoặc tăng `--grad_accum_steps`.

Chạy smoke test nhanh:

```bash
python -m main.train \
  --config improved \
  --device cuda \
  --batch_size 2 \
  --grad_accum_steps 2 \
  --num_workers 2 \
  --epochs_word 1 \
  --epochs_line 1 \
  --epochs_paragraph 0
```

Baseline không dùng 3 cải tiến:

```bash
python -m main.train --config baseline --device cuda --batch_size 8
```

## Notes

- Checkpoints lưu vào `checkpoints/` và không được commit.
- Data không được commit lên GitHub; dùng release/private storage hoặc hướng dẫn tải riêng.
- `--no_diacritic` sẽ giảm VRAM vì không yêu cầu encoder attentions.
# HandWrittingTDT
