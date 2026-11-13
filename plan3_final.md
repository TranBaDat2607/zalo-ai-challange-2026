# Plan 3 chốt: 14 model, mỗi model một GPU, soup 14 (13/11/2026)

Bản này thay mục 3-8 của `improvment_plan3.md` (DDP 8 model). Lý do đổi: bạn chọn cách 2 (13/11 ~14:30): mỗi GPU một
model, hết quota thì chuyển trạng thái sang tài khoản khác train tiếp. Smoke test 13/11 (`log.md`, smoke1/smoke2) đã
chạy đúng đường 1 GPU, resume trong phiên và resume sang phiên mới.

## 1. Tóm tắt

| | |
|---|---|
| Số model | **14** (7 cặp P1-P7, mỗi phiên Kaggle chạy 2 model, mỗi T4 một model) |
| GPU song song | **14 T4** trên acc2-acc8 (Thứ Bảy 07:05 → Chủ nhật 11:35), sau đó 2-6 GPU chạy nốt |
| Soup | **14 model** (bỏ model nào học < 90 % dữ liệu) |
| Mỗi model học | một lượt toàn bộ dữ liệu mới (21,0 M token) + 20 % mẫu thật ôn lại ≈ **26,3 M token**, ~31,7 h trên 1 T4 |
| Train xong | Chủ nhật ~23:20 GMT+7 (đệm ~6 h trước Thứ Hai 06:00) |
| Bằng chứng trước khi tiêu ~240 h | **bước thử fold 0 tối nay** (mục 3), luật cố định trước |

## 2. Cái đã chốt

**Dữ liệu (đóng băng sau buổi xem lại data với bạn):** `outputs/p3/final/*_full.jsonl`, `mix_report.json` 13/11 12:30.

| loại | T2a | T2b | T3 | T4 | T5 | T6 | T7 | T8 | T9 | tổng |
|---|---|---|---|---|---|---|---|---|---|---|
| mẫu | 1.078 | 2.076 | 487 | 113 | 395 | 2.051 | 2.948 | 736 | 1.708 | 11.592 |
| % token | 12,2 | 23,7 | 2,1 | 1,1 | 2,5 | 8,9 | 33,6 | 7,2 | 8,8 | 21,0 M Qwen token |

Mọi file qua gate G1-G7; `encode_check.py` 0 lỗi (31 mẫu > 3.700 token bị bỏ khi train). Sau khi đóng băng tôi ghi
sha256 từng file vào `log.md`; mọi phiên kiểm tra cùng một dấu vân tay (`fingerprint` trong `state.pt`), file khác là
resume từ chối chạy.

**Công thức mỗi model** (giống aux-full4, thêm luồng plan 3):
```
train --out {out}/<model> --transcripts auto:medium_train.json --noisy-only --tool-drop 0.5 --label-history
      --synth package --denoise --mask-names 0.3 --notes-aux package-v2
      --init-adapter auto:<bản xuất phát> --lr 1e-4 --extra <9 file full> --replay-share 0.2 --replay-side 0.15
      --seed <seed> --max-hours <giờ phiên> [--resume auto:<model>]
```
AdamW mới, warmup 3 %, cosine về 0 ở **cuối cả lượt** (không phải cuối phiên), lô 4 mẫu/bước, lưu trạng thái mỗi
100 bước và lúc hết giờ phiên.

**Bản xuất phát:** 4 bản aux-full4 (công thức 0012 trên toàn bộ train, public 68,71): `dangvudinh/lifemate-aux-full-a`
(`s2026`, `s2027`) và `-b` (`s2028`, `s2029`).

| cặp | GPU0 (bản xuất phát, seed) | GPU1 (bản xuất phát, seed) | tài khoản phiên 1-3 | chạy nốt |
|---|---|---|---|---|
| P1 | s2026, 3001 | s2027, 3002 | acc2 | acc8, 3,8 h |
| P2 | s2028, 3003 | s2029, 3004 | acc3 | acc9, 3,8 h |
| P3 | s2026, 3005 | s2027, 3006 | acc4 | acc9, 3,8 h |
| P4 | s2028, 3007 | s2029, 3008 | acc5 | main, 3,8 h |
| P5 | s2026, 3009 | s2027, 3010 | acc6 | main, 3,8 h |
| P6 | s2028, 3011 | s2029, 3012 | acc7 | main, 3,8 h |
| P7 | s2026, 3013 | s2028, 3014 | acc8 (phiên 1-2) | acc9, 8,8 h |

Mỗi bản xuất phát dùng cho 3-4 model; mỗi model một seed (thứ tự dữ liệu, dropout, mask tên) riêng.

## 3. Tối nay: bước thử trên fold 0 (bằng chứng trước khi tiêu ~240 h)

Dùng quota tuần này (mất lúc 07:00 sáng mai): acc7 10,1 h, acc8 12,0 h, acc9 11,8 h. Thu nhỏ đúng thiết kế cuối
tuần: mỗi tài khoản một nhánh; GPU0 = 0012 m1, GPU1 = 0012 m2, mỗi bản train 1 GPU trên **cùng một lát** ~2,0 M token
(khác thứ tự), soup m1+m2, chấm 386 mẫu fold 0 với đúng cài đặt của 0012 (`avg5_train.json`, budget 60 s,
`--denoise`). ~3,5 h mỗi phiên.

| nhánh | tài khoản | dữ liệu (bản fold 0, không mẫu nào từ 386 mẫu validation) |
|---|---|---|
| A | acc8 | lát ngẫu nhiên của hỗn hợp đầy đủ, giữ tỉ lệ các loại |
| A' | acc9 | như A nhưng **bỏ T7** (đo riêng tác dụng của T7; đổi 13/11 khi xem lại T7), cùng số token |
| B (đối chứng) | acc7 | chỉ ôn mẫu thật, cùng số bước, cùng lr (train thường, `--max-steps`) |

**Luật (cố định trước, so sánh ghép cặp trên 386 mẫu; 0012 = 71,57, nửa ngẫu nhiên 76,97, hỏi 44 lần):**
1. Nhánh tốt nhất trong A, A' đạt **cả năm**: ≥ 72,57 (0012 + 1,0); ≥ B + 0,5; nửa ngẫu nhiên ≥ 75,97; nửa 6 app
   giữ lại (184 mẫu) ≥ 64,63 (0012 65,63 − 1,0; thêm 13/11, trước khi chạy: dữ liệu mới không được đổi điểm mẫu
   thật lấy điểm app lạ); số lần hỏi trong 44 ± 10 → cuối tuần chạy đúng hỗn hợp của nhánh đó (A' bằng hoặc hơn A: bỏ T7, mỗi model ngắn lại ~6 h,
   lịch mục 4 co lại theo).
2. Không nhánh A/A' đạt, nhưng B ≥ 72,57 → lợi do train thêm, không do dữ liệu mới: cuối tuần chỉ ôn mẫu thật + T2a.
3. Không nhánh nào ≥ 72,57 → **không chạy cuối tuần**, nộp 0019 (public 69,72).

Bước thử cũng đo **tốc độ thật trên độ dài thật** của dữ liệu (token/giờ 1 T4). Nếu một lượt cuối tuần dự kiến
> 33 h mỗi model, tôi hạ `--replay-share` trước khi push Thứ Bảy cho vừa 32 h (tổng số bước cố định từ phiên 1, nên
phải chỉnh trước, không chỉnh giữa chừng).

## 4. Lịch cuối tuần (GMT+7)

| thời gian | việc | GPU |
|---|---|---|
| T7 07:05-18:45 | phiên 1: P1-P7 trên acc2-acc8 (11,6 h) | 14 |
| T7 ~19:00-20:20 | main: model P1-GPU0 sau phiên 1 (~36 % lượt) chạy public; bạn upload ~20:30 | – |
| T7 18:50 - CN 06:30 | phiên 2: cùng tài khoản (11,6 h) | 14 |
| CN 06:35-11:35 | phiên 3: P1-P6 dùng nốt 5,0 h trên tài khoản mình; P7 sang acc9 (8,8 h, đến ~15:25) | 14 |
| CN 11:40-15:30 | chạy nốt 3,8 h: P1 trên acc8, P4 trên main | 4 |
| CN 15:30-19:25 | P2 trên acc9, P5 trên main | 4 |
| CN 19:25-23:20 | P3 trên acc9, P6 trên main | 4 |
| CN 23:20 - T2 06:00 | **đệm ~6 h**: chạy lại phiên lỗi/QUEUED từ checkpoint gần nhất (acc9 còn ~11,8 h, main ~16 h) | – |
| T2 06:00-09:00 | tải 14 adapter (~3,4 GB), soup trên main, chạy public; bạn upload | – |
| T2 trước 16:00 | xuất model, build Docker (chờ bạn cho phép), kiểm tra offline, dừng mọi thí nghiệm | – |

Quota dùng: acc2-acc7 28,2 h mỗi tài khoản; acc8 27,0 h; acc9 16,4 h (+11,8 h dự phòng); main 11,4 h chạy nốt +
~2,6 h chấm public (+~16 h dự phòng). Mỗi tài khoản chỉ chạy một phiên một lúc.

## 5. Nối phiên và chuyển tài khoản

- **Cùng tài khoản:** phiên sau gắn output phiên trước (`--from-kernel`), `--resume auto:<model>` tìm `state.pt` của
  model đó (đã chạy trong smoke2).
- **Sang tài khoản khác (chạy nốt):** cách 1, nếu Kaggle cho: tài khoản nguồn chia sẻ notebook cho tài khoản đích,
  kernel đích gắn thẳng output đó (tối nay thử bằng smoke1 của acc3 chia sẻ cho acc9). Cách 2 (dự phòng, cần mạng
  nhanh ở nhà): tải `state.pt` + adapter (~1 GB mỗi cặp) về, upload thành dataset của tài khoản đích, `--resume` trỏ
  vào đó. Mỗi lần chuyển cần ~30 phút ở mạng nhanh; các mốc: CN 11:35, 15:25, 19:20.
- **Tự động:** `scripts/p3_chain.sh` (viết tối nay) chờ phiên k xong → push phiên k+1 gắn đúng tên kernel (kể cả
  `-r2`, `-r3` khi phải push lại vì QUEUED), theo bảng mục 2. Máy cần bật từ T7 07:00 đến CN ~23:30.

## 6. Luật giữa chừng và luật chọn model (cố định trước)

- **Giữa chừng:** public của P1-GPU0 sau phiên 1 < 68,71 − 1,0 = **67,71** → dừng cả 14 model, nộp 0019. (Điểm lúc
  ~36 % lượt, lr còn cao, sẽ thấp hơn điểm cuối; luật chỉ chặn trường hợp rõ ràng có hại.)
- **Model chưa xong lúc T2 06:00:** vào soup nếu checkpoint gần nhất đã học ≥ 90 % lượt; không thì bỏ.
- **Chọn model nộp:** bằng chứng chính là bước thử tối nay; public chỉ để chặn. Nộp soup nếu public ≥ 69,72 − 0,5 =
  **69,22**; không đạt → nộp 0019 (hoặc aux-full4 nếu 0019 không chạy được trong Docker).

## 7. Cần bạn làm

1. **Xem lại data với tôi lần cuối** (chiều nay), rồi tôi đóng băng và ghi sha256.
2. **Về nhà, mạng nhanh** (tối nay, trước ~19:00 để bước thử kịp xong trước 07:00):
   - upload bước thử: 0012 m1/m2 (~0,5 GB) + lát dữ liệu + code lên acc7, acc8, acc9 (~1,6 GB);
   - tải 4 bản aux-full4 từ acc2 (~1 GB), upload bản xuất phát + dữ liệu đầy đủ + code lên acc3-acc8 và main
     (~0,55 GB mỗi tài khoản; acc2 dùng thẳng output của mình), tổng ~4 GB, xong trước 07:00 T7.
3. **Chia sẻ notebook thử:** chia sẻ `chmchm1201/lifemate-smoke1` (acc3) cho acc9 để tôi thử cách 1 ở mục 5.
4. **Giữ máy bật** T7 07:00 → CN ~23:30, và có mặt ở các mốc chuyển tài khoản CN nếu cách 1 không dùng được.
5. **Upload public 3 lần:** T7 ~20:30, (nếu cần) CN, T2 ~09:00.
6. Câu hỏi còn treo với ban tổ chức: dùng **catalog** public (không dùng mẫu) để sinh T6 có được không. Không được →
   bỏ T6 trước khi đóng băng.

## 8. Rủi ro và xử lý

| rủi ro | xử lý |
|---|---|
| Bước thử không đạt luật 1 | luật 2 hoặc 3 (mục 3); không tranh cãi lại sau khi có kết quả |
| Tốc độ thật chậm hơn (dữ liệu dài hơn lát smoke) | đo trong bước thử; hạ replay trước T7 cho vừa 32 h |
| Phiên QUEUED / lỗi giữa chừng | `p3_chain.sh` push lại; resume từ checkpoint gần nhất (mất < 1 h); dùng dự phòng acc9/main |
| Chuyển tài khoản không gắn được output (cách 1) | cách 2: tải về, upload lên tài khoản đích (mạng nhanh) |
| Máy tắt qua đêm | phiên đang chạy không mất; phiên sau push tay khi máy lên lại |
| Một model không xong | soup 13 (luật ≥ 90 %), không hỏng cả kế hoạch |
| Model hỏi ít đi (dữ liệu mới hỏi 10,8 % vs train 14 %) | luật 1 chặn ở bước thử (số lần hỏi 44 ± 10) |

## 9. Không làm

DDP (giữ code, không dùng cuối tuần), thêm dữ liệu sau khi đóng băng, train lại từ đầu, speech mới, DPO, WSP, bỏ phiếu.
