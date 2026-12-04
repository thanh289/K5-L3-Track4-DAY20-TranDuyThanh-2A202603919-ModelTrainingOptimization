# Trần Duy Thanh (2A202603919) · Lab N20 — Tối ưu huấn luyện phân đoạn vết nứt bề mặt (CrackSeg)

## 1. Bài toán và dữ liệu

- **Bài toán & kế thừa từ Day 18:** Phân đoạn đối tượng (**Instance Segmentation**) phát hiện vết nứt bề mặt tường bê tông và mặt đường với mô hình gọn nhẹ **`yolo11n-seg.pt`** (Ultralytics YOLO11-Seg, 1 lớp `0: crack`, dung lượng trọng số ~6.04 MB). Trong Lab N20 này, toàn bộ quy trình tối ưu huấn luyện được xây dựng trên nền bài toán **CrackSeg Inspector** từ Day 18 nhằm cải thiện độ chính xác biên mask (`Mask mAP50-95`) mà không làm giảm khả năng bắt vết nứt (`Mask Recall`).
- **Nguồn dữ liệu & license:** Bộ dữ liệu công khai **`crack-seg`** từ Ultralytics (`https://docs.ultralytics.com/datasets/segment/crack-seg/`, nguồn cộng đồng Roboflow Universe, giấy phép **CC BY 4.0**). Toàn bộ ảnh có kích thước gốc `416 × 416`, nhãn dạng polygon YOLO-seg chuẩn hóa `[0, 1]`. Dữ liệu chỉ chứa bề mặt bê tông/mặt đường, không chứa thông tin cá nhân hay khuôn mặt nên an toàn để công khai.
- **Quy mô split & kiểm soát rò rỉ:** Giữ nguyên 3 tập tách biệt bằng `tools/prepare_data.py --source crack-seg --name crack-seg --keep-splits --max-side 0`:
  - `train`: **3.717 ảnh** (4.893 polygon vết nứt)
  - `val`: **200 ảnh** (249 polygon vết nứt)
  - `test`: **112 ảnh** (148 polygon vết nứt)
  - Kiểm toán trùng lặp xuyên split bằng mã băm MD5 cho kết quả **0 ảnh trùng** giữa `train vs val`, `train vs test` và `val vs test` (tương đồng với kiểm toán MD5 + aHash ở Day 18). Tập `test` được khóa hoàn toàn, chỉ mở đo 1 lần duy nhất sau khi chốt mô hình và ngưỡng trên `val`. *(Ghi nhận giới hạn: dataset công khai không kèm metadata địa điểm/buổi chụp nên không thể tách theo công trình.)*
- **Metric đánh giá:**
  - **Metric chính:** **`Mask mAP50-95`** (`map50_95` trong `eval_val.json`) — phản ánh chất lượng hình dạng và độ khớp biên mask chặt chẽ trên các đường nứt mảnh.
  - **Metric phụ:** **`Mask Recall`** (`recall` trong `eval_val.json`, kèm theo dõi `Mask mAP50` và `Precision`) — kiểm soát để việc tối ưu `mAP` không đánh đổi bằng việc bỏ sót vết nứt.
- **Người dùng mục tiêu & chi phí lỗi:** Kỹ sư bảo trì công trình và quản lý hạ tầng cần sàng lọc nhanh ảnh khảo sát tường/cầu đường để ưu tiên sửa chữa. Trong bài toán an toàn kết cấu, **lỗi bỏ sót vết nứt (False Negative) đắt hơn lỗi báo nhầm (False Positive)** vì kỹ sư có thể rà soát lại các ảnh bị cảnh báo, còn bỏ sót khe nứt nguy hiểm có thể dẫn đến xuống cấp hoặc mất an toàn công trình.

## 2. Baseline

- **Cấu hình Baseline (`base_s0`):** Kế thừa cấu hình Day 18 (`yolo11n-seg.pt`, `epochs=40`, `imgsz=640`, `batch=16`), nhưng **khắc phục bẫy `optimizer=auto`** bằng cách đặt tường minh **`optimizer=AdamW`** và **`lr0=0.002`** (khớp với giá trị thực mà `auto` đã chọn cho dữ liệu 1 lớp ở Day 18), lịch học mặc định của Ultralytics (`linear` decay, `lrf=0.01`, `warmup_epochs=3`, `close_mosaic=10`, `flipud=0.0`, `fliplr=0.5`, `hsv_v=0.4`, `patience=20`, `cache=ram`, `seed=0`).
- **Optimizer và LR thật sự (đọc từ `runs/base_s0/results.csv` cột `lr/pg0`):** `AdamW`, warm-up từ `0.000664` (epoch 1) lên đỉnh thật **`0.001898`** (epoch 3, thấp hơn `lr0=0.002` do lịch `linear` đã bắt đầu giảm trong pha warm-up), xuống `0.000565` ở epoch 30 và kết thúc ở **`0.000069`** tại epoch 40.
- **Thiết bị & chi phí chạy:** Kaggle GPU **NVIDIA Tesla T4** (`Python 3.13.16`, `PyTorch 2.11.0+cu130`, `Ultralytics 8.4.226`, đơn GPU `device=0` để bảo đảm callback lịch LR và seed nhất quán). Thời gian train **`26.74 phút/run`** (`runs/base_s0/run.json`).
- **Kết quả Baseline trên `val` (`runs/base_s0/eval_val.json`):**
  - `Mask mAP50-95`: **`0.2309`**
  - `Mask mAP50`: **`0.6740`**
  - `Mask Precision`: **`0.7491`** · `Mask Recall`: **`0.6595`**
  - `Box mAP50`: **`0.8126`** (`Box mAP50-95`: `0.6251`)
- **Lệnh chạy lại Baseline:**

```bash
python tools/prepare_data.py --source crack-seg --name crack-seg --keep-splits --max-side 0
python tools/train.py --name base_s0 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 seed=0
python tools/evaluate.py runs/base_s0 --data data/crack-seg/data.yaml --device 0 --preview
```

## 3. Chẩn đoán

### Đọc đường cong huấn luyện `base_s0`

![Đường cong huấn luyện baseline base_s0](runs/base_s0/n20_curves.png)

- **Chưa overfit nặng nhưng có tín hiệu chưa tận dụng hết giai đoạn tinh chỉnh cuối:** `val/seg_loss` giảm nhanh từ `2.861` (epoch 1) xuống vùng phẳng `1.21–1.25` (đáy `1.211` ở epoch 25, kết thúc `1.228` ở epoch 40 — không tăng vọt trở lại), trong khi `val Mask mAP50-95` vẫn nhích dần và đạt đỉnh ngay tại **epoch 40** (`0.2321` trong log train, `0.2309` khi eval độc lập).
- **Bước nhảy rõ rệt tại epoch 31 (khi tắt Mosaic):** `train/seg_loss` tụt thẳng đứng từ `1.488` (epoch 30) xuống `1.127` (epoch 31) và tiếp tục hạ xuống `1.064` ở epoch 40, kéo theo `val Mask mAP50-95` bật từ vùng `~0.205` lên `>0.230`. Tuy nhiên, ở thời điểm epoch 30, lịch `linear` đã giảm LR xuống chỉ còn `0.000565` (~30% đỉnh), có thể hạn chế biên độ tinh chỉnh ở 10 epoch cuối.
- **Không hỏng pipeline:** Loss giảm ổn định ngay từ đầu, Box mAP50 đạt `0.8126`, nhưng khoảng cách lớn giữa `Mask mAP50` (`0.6740`) và `Mask mAP50-95` (`0.2309`) cho thấy mô hình định vị được vùng nứt nhưng độ ôm biên mask ở ngưỡng IoU cao (`0.75–0.95`) còn hạn chế.

### Phân tích 3 ảnh lỗi thật trên tập `val` (`conf = 0.25`, từ `figures/val_errors_summary.csv`)

1. **Lỗi bỏ sót dọc dài (`FN`, `3241.rf.973fdcccb319fea610fd27fc61ad44bc.jpg` — IoU `0.123`, P `0.958`, R `0.124`):** Một khe nứt dọc mảnh chạy xuyên suốt từ đỉnh xuống đáy tường sơn nhám sáng màu (`GT = 1.16%`), nhưng mô hình chỉ bắt được đoạn ngắn sát mép dưới cùng (`pred = 0.15%`) và bỏ sót ~87% chiều dài đường nứt ở nửa trên.
   ![Lỗi 1 trên val - Bỏ sót khe nứt dọc mảnh](figures/val_error_01_fn.png)
2. **Lỗi báo nhầm do nhãn GT đứt đoạn & phình biên mask (`FP`, `3195.rf.e3ae0cd9816c8c0601044343d91cbc09.jpg` — IoU `0.202`, P `0.202`, R `0.999`):** Đường nứt dọc chạy dài toàn khung hình tường bê tông cũ, nhưng nhãn GT chỉ khoanh 2 đoạn rời ở nửa dưới (`0.41%`). Mô hình bắt trọn cả đoạn trên lẫn đoạn dưới (`2.00%`, Recall `0.999`) và mask hơi dày hơn vết nứt mảnh do độ phân giải prototype mask (`160×160`).
   ![Lỗi 2 trên val - Phình mask và kéo dài trên đường nứt bị gán nhãn thiếu đoạn](figures/val_error_02_fp.png)
3. **Lỗi lệch biên & nhầm vệt dọc bề mặt (`Low IoU`, `3894.rf.d8e427badfc9f1e09a14759d6c4dd1f3.jpg` — IoU `0.263`, P `0.263`, R `0.989`):** Mô hình bắt trọn vết nứt ngang chính (`GT = 1.61%`, Recall `0.989`) nhưng lại nhận nhầm 3 vệt sọc dọc/mối ván khuôn mờ trên tường bê tông thành vết nứt dọc (vùng đỏ lớn kéo diện tích dự đoán lên `6.05%`).
   ![Lỗi 3 trên val - Nhầm vệt sọc dọc bê tông thành vết nứt](figures/val_error_03_low_iou.png)

### Giả thuyết kiểm chứng

Từ đường cong và 3 ca lỗi trên tập `val`, đặt ra **4 giả thuyết cụ thể** (mỗi giả thuyết tương ứng đúng 1 kỹ thuật, mỗi run chỉ thay đổi 1 yếu tố trên cùng `seed=0`):
- **H1 (Lịch LR — `wsd`):** Lịch `linear` hạ LR quá sớm trước khi tắt mosaic ở epoch 31; dùng lịch **Warmup–Stable–Decay (`--schedule wsd --decay 0.2`)** giữ LR ổn định ở `0.002` rồi hạ nhanh theo `1-sqrt` ở 8 epoch cuối (epoch 33–40) sẽ giúp tinh chỉnh biên mask tốt hơn.
- **H2 (Augmentation theo miền — `flipud`):** Mặc định Ultralytics tắt lật dọc (`flipud=0.0`) theo giả định ảnh COCO, nhưng vết nứt tường/mặt đường **bất biến hướng trên/dưới**. Bật **`flipud=0.5`** tăng gấp đôi đa dạng hình học (đặc biệt giúp học cấu trúc đầu/đuôi của khe nứt dọc như Lỗi 1) mà không làm sai nhãn, giúp giảm lỗi khái quát và tăng `Mask mAP50-95`.
- **H3 (Lịch tắt Mosaic — `cm15`):** Vì `train/seg_loss` tụt mạnh và `mAP` tăng ngay sau khi tắt mosaic ở epoch 31, tắt mosaic sớm hơn 5 epoch (**`close_mosaic=15`**, bắt đầu tinh chỉnh ảnh nguyên từ epoch 26) có thể giúp mô hình có thêm thời gian ôm sát biên nét nứt mảnh.
- **H4 (Augmentation ánh sáng — `hsv`):** Các bề mặt tường có vệt nước/bóng đổ và vết nứt mờ tương phản thấp (Lỗi 1 & 3); tăng biến thiên độ sáng **`hsv_v=0.6`** (từ mặc định `0.4`) có thể giúp mô hình bớt nhạy cảm với thay đổi độ sáng nền.

## 4. Thí nghiệm

Toàn bộ thí nghiệm chạy trên **cùng dữ liệu `crack-seg`, cùng `yolo11n-seg.pt`, `epochs=40`, `imgsz=640`, `batch=16`, `optimizer=AdamW`, `lr0=0.002`** trên Kaggle Tesla T4. Hai metric theo dõi trong bảng là **`Mask mAP50-95 (val)`** (chính) và **`Mask Recall (val)`** (phụ).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Mask mAP50-95 (val) | Mask Recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (linear LR, `flipud=0`, `close_mosaic=10`, `hsv_v=0.4`) | — | 0.2309 | 0.6595 | 26.74 | Baseline seed 0 (`Mask mAP50 = 0.6740`, `P = 0.7491`) |
| `wsd_s0` | `--schedule wsd --decay 0.2` (LR đỉnh thật `0.002000`) | H1: giữ LR cao đến khi tắt mosaic rồi cooldown | 0.2325 | 0.6345 | 26.52 | Tăng rất nhẹ mAP50-95 (`+0.0016`) nhưng giảm mạnh Recall (`-0.0250`); không chọn |
| `flipud_s0` | `flipud=0.5` | H2: vết nứt bất biến hướng trên/dưới | **0.2441** | **0.6827** | 26.64 | **Tốt nhất ở seed 0**: tăng mạnh cả mAP50-95 (`+0.0132`), mAP50 (`0.6901`) và Recall (`+0.0232`) |
| `cm15_s0` | `close_mosaic=15` | H3: tắt mosaic sớm thêm 5 epoch để tinh chỉnh biên | 0.2248 | 0.6586 | 26.51 | **Thất bại**: giảm mAP50-95 (`-0.0061`) và mAP50 (`0.6406`) |
| `hsv_s0` | `hsv_v=0.6` | H4: tăng biến thiên độ sáng chống bóng đổ | 0.2270 | 0.6243 | 26.96 | **Thất bại**: giảm cả mAP50-95 (`-0.0039`), mAP50 (`0.6296`) lẫn Recall (`-0.0352`) |
| `base_s1` | Baseline ở `seed=1` | Ghép cặp seed 1 | 0.2301 | 0.6667 | 26.79 | Ổn định sát `base_s0` (`Mask mAP50 = 0.6670`) |
| `base_s2` | Baseline ở `seed=2` | Ghép cặp seed 2 | 0.2268 | 0.6690 | 26.75 | Ổn định sát `base_s0` (`Mask mAP50 = 0.6751`) |
| `flipud_s1` | `flipud=0.5` ở `seed=1` | Ghép cặp seed 1 cho cấu hình chốt | **0.2479** | 0.6667 | 26.74 | Vượt `base_s1` `+0.0178` mAP50-95, giữ nguyên Recall |
| `flipud_s2` | `flipud=0.5` ở `seed=2` | Ghép cặp seed 2 cho cấu hình chốt | **0.2493** | **0.6827** | 26.82 | Vượt `base_s2` `+0.0225` mAP50-95 và `+0.0137` Recall |

![So sánh đường cong huấn luyện 5 cấu hình trên seed 0](figures/s0_curves.png)

### Giải thích vì sao từng kỹ thuật thành công hoặc thất bại
- **`flipud=0.5` (Thành công rõ rệt):** Trên biểu đồ đường cong `figures/s0_curves.png`, `flipud_s0` (xanh lá) có `train/seg_loss` cao hơn nhẹ so với các cấu hình khác trong suốt quá trình học (dấu hiệu regularization tốt hơn vì dữ liệu đa dạng hơn), nhưng lại đạt **`val/seg_loss` thấp nhất** và tách hẳn lên trên ở `val Mask mAP50-95` từ epoch 25 đến 40. Do vết nứt bề mặt không có hướng trên–dưới cố định, phép lật dọc giúp mô hình học đặc trưng cục bộ của khe nứt tốt hơn mà không tốn thêm phút GPU (`26.64` vs `26.74` phút).
- **`wsd` (Cải thiện quá nhỏ, đánh đổi Recall):** Trong pha giữ LR cao phẳng `0.002000` (epoch 3–33), `val Mask mAP50-95` của `wsd_s0` (cam) dao động thấp hơn baseline; chỉ khi bước vào cooldown `1-sqrt` ở 7 epoch cuối (epoch 34–40) điểm mới bật lên `0.2325` (`+0.0016`), nhưng `Mask Recall` tụt từ `0.6595` xuống `0.6345` (`-0.0250`, đổi lấy `Precision = 0.7856`). Với bài toán ưu tiên không bỏ sót vết nứt, đánh đổi này không có lợi.
- **`cm15` (Thất bại — bác bỏ H3):** Tắt mosaic sớm ở epoch 26 làm `train/seg_loss` (tím) rơi xuống thấp rất sớm, nhưng `val/seg_loss` lại nhỉnh cao hơn và `val Mask mAP50-95` tụt xuống thấp nhất (`0.2248`, `-0.0061`). Điều này cho thấy 30 epoch có mosaic là cần thiết để tạo hiệu ứng regularization chống học thuộc bối cảnh bề mặt; tắt quá sớm làm giảm khả năng khái quát.
- **`hsv_v=0.6` (Thất bại — bác bỏ H4):** Vết nứt mảnh trên bê tông vốn có độ tương phản cường độ sáng rất nhỏ so với nền. Đẩy `hsv_v` lên `0.6` làm nhiều ảnh bị quá tối hoặc cháy sáng, xóa nhòa ranh giới khe nứt mảnh khiến mô hình tụt mạnh cả `Mask mAP50` (`0.6296`, `-0.0444`) lẫn `Recall` (`0.6243`, `-0.0352`).

## 5. So sánh công bằng

Dựa hoàn toàn trên kết quả `val` ở `seed=0`, chọn **`flipud`** (tốt nhất ở cả `Mask mAP50-95` và `Mask Recall`) để chạy ghép cặp trên **3 seed (`[0, 1, 2]`)** với baseline (`base`). Toàn bộ kết quả đối chiếu lưu tại `runs/compare_base_vs_flipud_val_*.json`.

Baseline: base
Cấu hình chốt: flipud

### Kết quả `tools/compare.py` trên `val` (3 seed ghép cặp — Bonus `≥ 3 seed`)

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric map50_95
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.2309  B 0.2441  B-A +0.0132
  seed 1:  A 0.2301  B 0.2479  B-A +0.0178
  seed 2:  A 0.2268  B 0.2493  B-A +0.0225
mean B-A +0.0178   [min, max] of 3 paired differences [+0.0132, +0.0225] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric recall
metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6595  B 0.6827  B-A +0.0232
  seed 1:  A 0.6667  B 0.6667  B-A +0.0000
  seed 2:  A 0.6690  B 0.6827  B-A +0.0137
mean B-A +0.0123   [min, max] of 3 paired differences [+0.0000, +0.0232] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=3: 0.250)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')

$ python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric map50
metric: map50 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6740  B 0.6901  B-A +0.0161
  seed 1:  A 0.6670  B 0.6685  B-A +0.0015
  seed 2:  A 0.6751  B 0.6829  B-A +0.0078
mean B-A +0.0085   [min, max] of 3 paired differences [+0.0015, +0.0161] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

![Biểu đồ cột so sánh val Mask mAP50-95 của toàn bộ 9 run](runs/val_bars.png)

- **Đánh giá độ tin cậy trung thực:** Với `n = 3` cặp seed (chưa đủ để tính 95% bootstrap CI; `sign-flip p` nhỏ nhất về mặt toán học là `2 / 2^3 = 0.250`), ta chỉ dùng khoảng `[min, max]` của 3 hiệu ghép cặp:
  - Trên **metric chính (`Mask mAP50-95`)**, `flipud` thắng trên **cả 3/3 cặp seed** với mức tăng nhất quán từ `+0.0132` đến `+0.0225` (trung bình **`+0.0178`**, tương đương tăng tương đối ~`+7.8%`), khoảng `[+0.0132, +0.0225]` **nằm hẳn phía trên 0** (tương tự `Mask mAP50` cũng thắng 3/3 seed với `[+0.0015, +0.0161]`). Tuy 3 seed chưa phải chứng minh thống kê tuyệt đối, tín hiệu cải thiện rất rõ ràng và ổn định về hướng.
  - Trên **metric phụ (`Mask Recall`)**, hiệu trung bình là `+0.0123` với khoảng `[+0.0000, +0.0232]` (`p = 0.500`). Vì cận dưới chạm `0` (ở `seed=1` hai bên hòa `0.6667`), **chưa đủ bằng chứng khẳng định chắc chắn `flipud` làm tăng Recall** (và cũng không kết luận "bằng nhau"), nhưng kết quả cho thấy `flipud` **không làm đánh đổi/tụt Recall** khi cải thiện `Mask mAP50-95`.

## 6. Ngưỡng

- **Quy tắc chọn trên `val` (`runs/flipud_s0/threshold.json`):** Vì người dùng ở Mục 1 (kỹ sư bảo trì) coi **bỏ sót vết nứt (FN) đắt hơn báo nhầm (FP)**, ta chọn quy tắc **`--rule recall --target 0.68`** bằng `tools/calibrate.py runs/flipud_s0 --rule recall --target 0.68` trên đường cong `val` của run chốt `flipud_s0` (chọn ngưỡng cao nhất vẫn giữ `Mask Recall >= 0.68` để tối ưu đồng thời độ chính xác báo động).
- **So sánh ngưỡng chọn vs mặc định thư viện trên `val`:**

| Chế độ ngưỡng | Confidence (`conf`) | Val Mask Precision | Val Mask Recall | Ghi chú |
|---|---:|---:|---:|---|
| **Ngưỡng chốt (`recall >= 0.68`)** | **`0.4104`** | **0.7172** | **0.6827** | Đạt mục tiêu `>= 0.68`, giảm báo nhầm đáng kể (`P +0.0715`) |
| Mặc định thư viện Ultralytics | `0.2503` | 0.6457 | 0.7229 | Bắt thêm `+0.0402` Recall nhưng nhiều cảnh báo giả hơn |

![Đường cong Precision, Recall và F1 theo ngưỡng trên tập val của flipud_s0](runs/flipud_s0/threshold.png)

- **Khuyến nghị cho người dùng ở Mục 1:** Trên đồ thị `threshold.png`, F1 đạt vùng phẳng tối ưu quanh `conf = 0.35–0.50`, và ngưỡng chốt **`0.4104`** nằm đúng vùng đỉnh F1 đồng thời đảm bảo `Recall >= 0.68` trên `val` — phù hợp cho quy trình kiểm tra định kỳ cần cân bằng giữa không bỏ sót và không quá tải kỹ sư rà soát. Nếu triển khai cho **kiểm định an toàn hạng mục trọng yếu** (chấp nhận soát thêm cảnh báo giả), kỹ sư có thể hạ ngưỡng xuống quanh `0.25` (hoặc `0.15–0.20` tùy ngân sách nhân lực) dựa trên đường cong `val` trước khi triển khai.

## 7. Test (một lần)

- Sau khi khóa hoàn toàn mô hình chốt (`flipud_s0`, chọn sẵn `s0` theo chuẩn không cherry-pick seed) và ngưỡng chốt trên `val` (`conf = 0.4104`), tiến hành đo trên tập **`test` độc lập (112 ảnh) đúng `1 lần`** duy nhất (`runs/TEST_LOG.txt` ghi đúng 1 dòng: `2026-12-04 08:40:31	flipud_s0	threshold=0.4104`).
- **Kết quả trên tập `test` (`runs/flipud_s0/eval_test.json`) đối chiếu với `val`:**

| Metric | Val (`flipud_s0`, 200 ảnh) | Test (`flipud_s0`, 112 ảnh, `conf = 0.4104`) | Chênh lệch (Test − Val) |
|---|---:|---:|---:|
| **Mask mAP50-95** *(chính)* | `0.2441` | **`0.2397`** | `-0.0044` |
| **Mask mAP50** | `0.6901` | **`0.6271`** | `-0.0630` |
| **Mask Precision** *(tại `conf = 0.4104`)* | `0.7172` | **`0.7438`** | `+0.0266` |
| **Mask Recall** *(tại `conf = 0.4104`)* | `0.6827` | **`0.5946`** | `-0.0881` |
| Box mAP50 / Box mAP50-95 | `0.8232` / `0.6352` | `0.7272` / `0.5577` | `-0.0960` / `-0.0775` |

- **Giải thích sự khác biệt giữa `test` và `val`:**
  - Chỉ số chính **`Mask mAP50-95`** trên `test` đạt **`0.2397`**, cực sát với `val` (`0.2441`, chỉ lệch `-0.0044`) — chứng tỏ cải tiến từ `flipud=0.5` tổng quát hóa thật sang dữ liệu chưa từng thấy (so với bài Day 18 trên cùng tập `test` này đạt `Mask mAP50-95 = 0.2127`, mô hình Day 20 tăng **`+0.0270`**).
  - Ngược lại, `Mask mAP50` giảm `-0.0630` và `Mask Recall` tại ngưỡng khóa `0.4104` tụt từ `0.6827` xuống `0.5946` (trong khi `Precision` lại tăng lên `0.7438`). Nguyên nhân là tập `test` nhỏ (112 ảnh, 148 polygon) nên phương sai cao, đồng thời chứa các ca vết nứt/bong tróc tương phản thấp có điểm tự tin nằm dưới ngưỡng khá chặt `0.4104`. Tuân thủ kỷ luật đo trung thực, **không chỉnh lại ngưỡng sau khi đã xem tập `test`**.

### Mở rộng (Bonus): Export ONNX, đo độ trễ (`ms/ảnh`) và kiểm tra chất lượng trên `val`

Mô hình chốt `flipud_s0/weights/best.pt` được export sang **ONNX** (`imgsz=640`) và đo lại **trên tập `val`** (`runs/flipud_s0/eval_val_onnx.json`, `figures/benchmark_export.json`) với cùng ngưỡng khóa `0.4104`. Độ trễ đo ở `batch=1`, tính trọn gói tiền xử lý + suy luận + hậu xử lý sau khi bỏ qua warm-up (15 lần trên GPU Tesla T4, trung bình 50 lần; 5 lần warm-up trên CPU, trung bình 20 lần):

| Định dạng | Dung lượng | Latency GPU T4 (ms/ảnh) | Latency CPU (ms/ảnh) | Val Mask mAP50-95 | Val Mask Recall @ `0.4104` |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 (`.pt`) | 6.04 MB | 12.51 ms | 91.92 ms | 0.2441 | 0.6827 |
| **ONNX (`.onnx`)** | 11.64 MB | **10.87 ms** (`-13.1%`) | **78.51 ms** (`-14.6%`) | **0.2461** (`+0.0020`) | 0.6747 (`-0.0080`) |

- **Nhận xét:** Export ONNX giúp tăng tốc suy luận **13.1% trên GPU** và **14.6% trên CPU** mà gần như không làm tụt chất lượng (`Mask mAP50-95` nhỉnh `+0.0020`, `Recall` lệch nhẹ `-0.0080` tại ngưỡng cố định `0.4104` do sai khác nhỏ khi nội suy hậu xử lý ONNX Runtime). Lưu ý về license: Ultralytics dùng giấy phép **AGPL-3.0**, phù hợp cho mục đích học thuật/lab nhưng cần kiểm tra điều khoản nếu tích hợp vào sản phẩm thương mại đóng.

## 8. Hạn chế và bước tiếp

- **Hạn chế của thí nghiệm hiện tại:**
  1. **Số lượng seed (`n = 3`) còn ít:** Dù `flipud` thắng cả 3/3 seed ở `Mask mAP50-95` (`p = 0.250`), vẫn chưa đủ số cặp (`>= 5`) để tính khoảng tin cậy 95% bootstrap CI và kiểm định p-value nhỏ hơn `0.05`.
  2. **Tập `val` nhỏ (200 ảnh) và đã được dùng để chọn kỹ thuật lẫn ngưỡng:** Khả năng lệch phân phối nhỏ giữa `val` và `test` đã thể hiện ở mức sụt `Mask Recall` tại ngưỡng cố định `0.4104` (`0.6827` → `0.5946`).
  3. **Hạn chế cố hữu của dữ liệu và kiến trúc:** Dataset `crack-seg` gần như không có ảnh nền sạch (`0` ảnh sạch ở `train/test`, `1` ảnh ở `val`) khiến mô hình dễ báo nhầm vệt ván khuôn/ron gạch (Lỗi 3); một số nhãn GT chỉ gán từng đoạn đứt quãng (Lỗi 2); prototype mask độ phân giải `160×160` của YOLO11-seg làm mask phình dày hơn khe nứt 1–2 px, giữ trần `Mask mAP50-95` quanh `0.24–0.25`.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn, ưu tiên làm gì trước?**
  1. **Với 500 ảnh có nhãn (ưu tiên cao nhất):** Thu thập 200–300 **ảnh nền sạch khó (hard negatives)** (tường có vệt chảy nước, mối nối ván khuôn, ron gạch, bóng đổ) chia đều vào `train/val/test`, kèm rà soát lại nhãn polygon đứt đoạn — trực tiếp xử lý Lỗi 2 & 3 và đo được tỷ lệ báo nhầm thực tế.
  2. **Với 20 giờ GPU:** Chạy mở rộng lên **`n = 5` seed ghép cặp** để có 95% bootstrap CI thật sự; thử **tăng độ phân giải `imgsz=800` hoặc `960`** (kiểm giả thuyết prototype mask `160×160` đang là nút thắt cổ chai của `Mask mAP50-95`) và thử kết hợp **`flipud=0.5` + `epochs=60` / kiến trúc semantic segmentation chuyên nét mảnh (SegFormer / UNet++)** trên cùng bộ chia sạch.

## 9. Cách chạy lại

- **Môi trường đã dùng:** Kaggle GPU **NVIDIA Tesla T4** (15 GB VRAM), `Linux-6.18.55+-x86_64`, `Python 3.13.16`, `PyTorch 2.11.0+cu130`, `Ultralytics 8.4.226`.
- **Mã và notebook tự viết/cập nhật trong fork:**
  - Notebook chạy trọn gói trên Kaggle (kèm đầy đủ output thực thi): [`notebooks/crack-segmentation-day-20.ipynb`](notebooks/crack-segmentation-day-20.ipynb)
  - Bộ công cụ đã mở rộng hỗ trợ tự động Segmentation (`metrics.seg` và `seg_loss`): [`tools/evaluate.py`](tools/evaluate.py), [`tools/plots.py`](tools/plots.py), [`tools/prepare_data.py`](tools/prepare_data.py).
- **Lệnh chạy lại đầy đủ từ repo sạch đến bảng Mục 4, so sánh Mục 5, ngưỡng Mục 6 và test Mục 7:**

```bash
# 0. Cài đặt thư viện
pip install -r requirements.txt

# 1. Chuẩn bị dữ liệu crack-seg sạch (giữ nguyên 3 split train/val/test, không resize)
python tools/prepare_data.py --source crack-seg --name crack-seg --keep-splits --max-side 0

# 2. Baseline (seed 0) + chẩn đoán đường cong & ảnh val
python tools/train.py --name base_s0 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 seed=0
python tools/evaluate.py runs/base_s0 --data data/crack-seg/data.yaml --device 0 --preview
python tools/plots.py runs/base_s0

# 3. Thử nghiệm 4 kỹ thuật (mỗi run đổi 1 yếu tố, cùng seed 0)
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 seed=0
python tools/evaluate.py runs/wsd_s0 --data data/crack-seg/data.yaml --device 0

python tools/train.py --name flipud_s0 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 flipud=0.5 seed=0
python tools/evaluate.py runs/flipud_s0 --data data/crack-seg/data.yaml --device 0

python tools/train.py --name cm15_s0 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 close_mosaic=15 seed=0
python tools/evaluate.py runs/cm15_s0 --data data/crack-seg/data.yaml --device 0

python tools/train.py --name hsv_s0 data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 hsv_v=0.6 seed=0
python tools/evaluate.py runs/hsv_s0 --data data/crack-seg/data.yaml --device 0

python tools/plots.py runs/base_s0 runs/wsd_s0 runs/flipud_s0 runs/cm15_s0 runs/hsv_s0 --out figures/s0_curves.png

# 4. Chứng minh công bằng: thêm seed 1 và seed 2 cho base và flipud
for S in 1 2; do
  python tools/train.py --name base_s${S} data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 seed=${S}
  python tools/evaluate.py runs/base_s${S} --data data/crack-seg/data.yaml --device 0
  python tools/train.py --name flipud_s${S} data=data/crack-seg/data.yaml model=yolo11n-seg.pt epochs=40 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 patience=20 cache=ram workers=4 device=0 flipud=0.5 seed=${S}
  python tools/evaluate.py runs/flipud_s${S} --data data/crack-seg/data.yaml --device 0
done

python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric recall
python tools/compare.py --a "runs/base_s*" --b "runs/flipud_s*" --metric map50
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/wsd_s0 runs/cm15_s0 runs/hsv_s0 runs/flipud_s0 runs/flipud_s1 runs/flipud_s2 --bars --out runs/val_bars.png

# 5. Chọn ngưỡng trên val và đánh giá test đúng 1 lần duy nhất
python tools/calibrate.py runs/flipud_s0 --rule recall --target 0.68
python tools/evaluate.py runs/flipud_s0 --data data/crack-seg/data.yaml --split test --final --reuse --device 0

# 6. Kiểm tra cấu trúc hồ sơ nộp
python verify.py
```
