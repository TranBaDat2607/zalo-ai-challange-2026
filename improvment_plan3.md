# LifeMate plan 3: thêm dữ liệu mới là cải tiến duy nhất (Thứ Năm 12/11 18:00 → Thứ Hai 16/11 16:00, GMT+7)

Plan này thay phần lịch thứ Bảy-Chủ nhật của `improvment_plan2.md` (các mục N, DN, C2, H không chạy nữa). Hai việc
đang chạy tối nay vẫn giữ và là đầu vào của plan này: sàng lọc bài tập số fold 0 (`datne11/lifemate-drills-fold0`,
kết quả ~00:30 Thứ Sáu) và bài tập theo lỗi fold 1-2 (`vhiminh/lifemate-drills-cv1`, `chngque/lifemate-drills-cv2`,
~03:30-04:30 Thứ Sáu).

## 1. Vì sao là dữ liệu, không phải train lâu hơn

- Quét loss của mọi lượt train (log.md, 12/11 17:00): trong epoch 1 loss trên mẫu mới vẫn còn giảm (.155 → .130);
  sang epoch 2 loss giảm nửa ngay lập tức rồi đứng yên = model nhớ lại câu đã gặp. Train thêm trên cùng ~1.545 mẫu
  thật chủ yếu là học thuộc.
- Một T4 train ~480 mẫu/giờ. 240 giờ quota (acc2-acc9) ≈ 200.000 lượt mẫu; một session 11 h hiện đã dùng hết
  ~5.000 lượt cho 2 epoch dữ liệu cũ. Muốn dùng quota có ích thì phải có mẫu mới.
- Model tốt nhất đã kiểm chứng (0012, 71,57 trên 386 mẫu validation) mất 28,4 điểm. Phân theo loại (first_error.py):

| Loại lỗi | Điểm mất | Dữ liệu nhắm vào |
|---|---|---|
| Sai tham số khi đọc (thiếu/thừa tham số 2,7; sai tên/chuỗi tìm 2,7; ngày giờ 0,8; khác) | 7,7 | T2, T4 |
| Sai tham số khi ghi (ngày giờ 1,8; nội dung tin 1,8; thiếu/thừa 1,5; số 1,0; id 1,0; khác) | 8,9 | T1, T2, T4, T7 |
| Gọi nhầm tool (đọc↔đọc 2,6; ghi↔ghi 1,0; đọc↔ghi 1,7) | 5,4 | T3 |
| Hỏi/làm/dừng sai (không gọi gì 1,3; làm thay vì hỏi 1,2; dừng sớm 1,0; gọi thừa 1,5; hỏi thay vì làm 0,7; bỏ sót 0,6) | 6,3 | T4, T5 |

  Phần lớn lỗi nằm ở các app model chưa thấy (cột batch C). Với chữ nghe đúng 100 %, model này vẫn chỉ đạt ~79:
  phần nghe mất ~9,6 điểm, phần agent mất ~20 điểm.

## 2. Các loại dữ liệu mới

Quy tắc chung cho mọi loại:
- Chỉ dùng mẫu và catalog của **train**, cộng **catalog** (không phải mẫu) của public cho T3/T6 như
  `scripts/make_synth.py` đang làm. Không đọc `public_test.jsonl`, audio public, hay bất kỳ file `*_environment/`.
- Mọi đáp án (tool calls) được chạy lại qua `zaic_tools` của split tương ứng: lệnh ghi phải chạy `ok`, tham số đúng
  schema. Claude viết code sinh dữ liệu (như bài tập số), không viết câu văn suy luận; câu do model ngoài viết chỉ
  từ Gemini (key của bạn).
- Mỗi loại có hai bản: **bản fold 0** (bỏ 386 mẫu validation khỏi nguồn, bỏ 6 app bị giữ lại khỏi T3, loại câu trùng
  chuỗi 8 từ với 386 mẫu) cho bước thử Thứ Sáu, và **bản toàn bộ dữ liệu** cho Thứ Bảy.

| Mã | Loại | Cách tạo | Ai làm | Số lượng (bản toàn bộ) |
|---|---|---|---|---|
| T1 | Số, giờ, ngày, tiền | Bộ sinh bài tập hiện có (`lifemate.drills`, tỉ lệ theo lỗi `error_mix.py`), hoặc dữ liệu số của bạn chuyển về đúng định dạng gói bài tập | Bạn + Claude | 3.000 gói (15.000 bài) |
| T2a | Biến thể nghe thật | Mỗi mẫu thật × 4 bản đọc out-of-fold khác (`medium10`, `b`, `s2027`, `s2028` trong `outputs/readings/`; train hiện chỉ dùng `medium`): lỗi nghe thật, đáp án giữ nguyên | Claude | 6.180 |
| T2b | Nhiễu nghe tổng hợp | Thay từ theo bảng nghe nhầm đo từ 5 bản đọc so với câu gốc (`view.py` đã có ngân hàng lỗi). Không làm hỏng từ nằm trong tham số chính xác, trừ khi dạng đúng có trong ngữ cảnh/danh bạ | Claude | 6.000 |
| T3 | Chọn đúng tool | (a) Câu thật của train: "tool đầu tiên là gì?" với danh sách app đã cài; (b) cặp tool dễ nhầm trong cùng app, trên 181 tool (147 train + 34 chỉ có ở public), câu sinh từ mẫu câu + mô tả tool. Đáp án = tên tool (+ tham số bắt buộc), dạng `[Bài tập: chỉ ghi tên tool]` | Claude | 2.000 gói |
| T4 | Hỏi lại khi thiếu | Mẫu thật có giá trị tham số bắt buộc xuất hiện nguyên văn trong câu → xoá cụm đó → đáp án `sys.ask_missing_info(tool, [tham số])`, giữ các lệnh đọc trước đó theo đúng quy ước train (72 % lần hỏi đến sau lệnh khác) | Claude | 1.500 |
| T5 | Ngoài phạm vi | Bỏ app cần dùng (và các app cùng nhóm: nhắn tin, thanh toán, đặt xe...) khỏi danh sách đã cài → đáp án `[]` | Claude | 600 |
| T6 | App chỉ có ở public | Mở rộng `make_synth.py` (564 hội thoại hiện có) thêm kịch bản và cách nói, 11 app / 34 tool | Claude | 2.000 |
| T7 | Diễn đạt lại | Gemini viết lại mỗi câu train 3 kiểu (Bắc/Trung/Nam); tự động loại câu mất giá trị tham số | Bạn (key Gemini) | ~4.500 |

Tổng ~40.000 mẫu khác nhau. Tỉ lệ T4/T5 thấp hơn tỉ lệ gốc trong train (hỏi lại 14 %, ngoài phạm vi 7,2 %) vì phần
dữ liệu thật phát lại đã giữ các tỉ lệ đó; không được đẩy model hỏi hoặc từ chối nhiều hơn (bài học WSP: model đang
hỏi ít, không phải hỏi nhiều).

### Gate dữ liệu (giống tinh thần D1-D8; không qua thì sửa dữ liệu, không bỏ qua)

| Gate | Kiểm tra | Ngưỡng |
|---|---|---|
| G1 đáp án chạy được | gọi lại qua `zaic_tools`: lệnh ghi `ok`, đúng schema, id hợp lệ | 100 % |
| G2 nhãn không đổi (T2) | tham số chính xác không bị nhiễu làm mất dạng đúng mà ngữ cảnh không có | 100 % |
| G3 quy ước (T4/T5) | đối chiếu với các ca thật cùng dạng trong train (khi nào hỏi, hỏi tham số nào, khi nào `[]`) | ≥ 90 % khớp |
| G4 cách nói | từ vựng ≥ 97 % là từ của train; nhé/nha/giùm/giúp... trong ±5 điểm; chữ số trước đơn vị ±10 điểm | như D4/D5 |
| G5 không rò rỉ | không trùng chuỗi 8 từ với 386 mẫu (bản fold 0); không tên app/tool trong câu nói | 0 |
| G6 trùng lặp | không trùng nguyên câu + đáp án | 0 |
| G7 cân bằng (T3) | mỗi tool ≥ 5 câu, không tool nào > 3 % | đạt |

## 3. Cách train: nối tiếp từ model đã kiểm chứng, nhiều chuỗi song song

- **Không train lại từ đầu.** Mỗi GPU tiếp tục một adapter có sẵn (`train --init-adapter`, LoRA r32 tải vào làm
  trọng số train được, AdamW mới, warmup 3 %, đỉnh lr 1e-4 = một nửa lúc đầu, cosine về 0 cuối chặng). Không cần gộp
  hay nén SVD giữa chừng: chuỗi i tiếp tục chính adapter của nó; soup chỉ tính ở cuối.
- **Một chặng = 3,0 h train** (~1.440 mẫu mỗi GPU), cố định cho cả bước thử và Thứ Bảy, để bằng chứng của bước thử
  áp dụng được.
- **Trộn trong mỗi chặng:** dữ liệu thật phát lại 30 % (+ notes 5 %), T2 25 %, T1 12 %, T3 8 %, T6 8 %, T4 5 %,
  T7 5 %, T5 2 %. Mỗi chuỗi lấy các lát khác nhau; trong một chuỗi không mẫu mới nào gặp hai lần. T6 ≤ 25 % như đã
  thống nhất.
- **Điểm xuất phát Thứ Bảy (S0) = aux-full4** (4 bản toàn bộ dữ liệu theo công thức 0012, `dangvudinh/lifemate-
  aux-full-a/-b`, public 68,71, đang là model Docker). Không dùng 0019 (view, public 69,72) vì view không được xác
  nhận trên validation (69,43 < 70,57) và bước thử Thứ Sáu đi từ 0012, cùng công thức với aux-full4.

Code cần thêm (Claude, CPU, có test):
1. `train.py`: `--init-adapter DIR`, `--stage-lr`, `--extra FILE:share,...` (trộn theo tỉ lệ bước), `--replay share`.
2. Bộ sinh T2a, T2b, T3, T4, T5, mở rộng T6; `scripts/data_gate.py` cho G1-G7.
3. Plan theo tài khoản (`scripts/plans/p3_*.json`), mỗi chặng gắn kernel chặng trước của **cùng tài khoản**
   (`--from-kernel`), nên không phải chuyển adapter giữa các tài khoản trong lúc chạy.
4. Test: mã hoá mẫu mới khớp `prompts.py`; tải adapter lên model nhỏ trên CPU; lịch lr; trộn đúng tỉ lệ.

## 4. Bước thử Thứ Sáu trên fold 0 (bằng chứng trước khi tiêu 240 h)

Dùng giờ quota sẽ mất lúc reset. Điểm xuất phát: 2 bản của 0012 (`outputs/aux-adapters-dl/m1`, `m2`, có sẵn trên
máy; upload bản fp16 ~244 MB lên mỗi tài khoản thử). Mỗi phiên: 2 GPU tiếp tục m1 và m2 3,0 h, rồi soup chấm 386 mẫu
với đúng cài đặt của 0012 (`avg5_train.json`, budget 60 s, `--denoise`, không lookup). ~3,7 h mỗi phiên.

| Nhánh | Tài khoản (giờ còn) | Dữ liệu chặng |
|---|---|---|
| A | acc6 (7,1 h) | trộn đầy đủ (bản fold 0) |
| A' | acc5 (5,0 h) | chỉ dữ liệu gốc từ mẫu thật + bài tập số: thật 30 % + T2 + T4 + T5 + T1 (bỏ T3, T6, T7 theo tỉ lệ) |
| B (đối chứng) | acc2 (6,1 h) | chỉ dữ liệu thật phát lại, cùng số bước, cùng lr |

B trả lời câu hỏi cũ "train thêm có lợi không" tách khỏi "dữ liệu mới có lợi không".

**Luật quyết định (cố định trước khi chạy; so sánh ghép cặp bootstrap trên 386 mẫu, 0012 = 71,57):**
1. Nhánh tốt nhất trong A, A' phải: ≥ 0012 + 1,0, **và** ≥ B + 0,5, **và** nửa ngẫu nhiên không thấp hơn 0012 quá
   1,0, **và** số lần hỏi không tăng quá 10. Đạt → Thứ Bảy dùng đúng hỗn hợp của nhánh đó.
2. Cả A và A' không đạt, nhưng B ≥ 0012 + 1,0 → lợi là do train thêm: Thứ Bảy chạy chặng chỉ với dữ liệu thật + T2a
   (biến thể nghe thật, vẫn là mẫu thật).
3. Không nhánh nào ≥ 0012 + 1,0 → không nối tiếp; nộp model hiện có (aux-full4 hoặc 0019 theo plan 2); Thứ Bảy chỉ
   chạy những gì luật 1-2 đã chứng minh, tức là không chạy gì lớn.

Nhiễu: hai soup cùng model khác nhau ±1,0 điểm (khoảng 95 %); giữa hai lần train còn lớn hơn. Ngưỡng +1,0 là ở mức
nhiễu, nên luật 1 đòi thêm điều kiện so với B.

Bài tập số (T1): nếu sàng lọc fold 0 đêm nay (00:30) là DROP thì T1 chỉ giữ 5 % và không tính điểm thưởng cho nó; nếu
KEEP thì giữ 12 %.

## 5. Thứ Bảy-Chủ nhật: chạy hàng loạt trên acc2-acc9 (240 h; main/tranbadat để dành)

- Mỗi tài khoản chạy **2 phiên song song × 2 GPU = 4 chuỗi**; 8 tài khoản = **32 chuỗi**. Chuỗi 1-2 của mỗi tài khoản
  xuất phát từ 2 trong 4 bản aux-full4, chuỗi 3-4 từ 2 bản còn lại, khác seed và khác lát dữ liệu.
- Mỗi phiên chặng ~3,4 h (3,0 h train + khởi động + lưu). 4 chặng × 2 phiên × 3,4 h = 27,2 h mỗi tài khoản; acc2 giữ
  thêm 1,2 h cho lượt chấm public giữa chừng.

| Thời gian (GMT+7) | Việc |
|---|---|
| Thứ Bảy 07:05-10:30 | Chặng 1, 32 chuỗi |
| 10:35-14:00 | Chặng 2 |
| 14:05-15:20 | acc2, slot thứ hai: soup 4 chuỗi của acc2 sau chặng 2 → chạy public; bạn upload ~15:30 (mỗi tài khoản tối đa 2 phiên, nên chuỗi 3-4 của acc2 lùi lại một slot: chặng 3 15:25-18:50, chặng 4 18:55-22:20) |
| 14:05-17:30 | Chặng 3 (chạy luôn; dừng nếu luật dưới không đạt) |
| 17:35-21:00 | Chặng 4 (chỉ khi luật đạt) |
| Chủ nhật 00:00-03:00 | Tải 32 adapter (fp16 ~122 MB mỗi cái ≈ 3,9 GB), upload lên main |
| 03:00-04:30 | main: soup 32 chuỗi → chạy public; bạn upload buổi sáng |
| 08:00-10:00 | Chọn model nộp; xuất model, build Docker trên main / máy |
| Thứ Hai trước 16:00 | Kiểm tra Docker offline, dừng mọi thí nghiệm |

**Luật cho chặng 3-4 (cố định trước):** soup acc2 sau chặng 2 phải đạt public ≥ aux-full4 (68,71) + 0,5. Không đạt →
dừng ở chặng 2. Giờ còn lại của các tài khoản dùng để chạy thêm chuỗi chặng 1 mới từ S0 (nhiều bản hơn, không sâu
hơn). Soup cuối gồm các adapter chặng 2.

**Luật chọn model nộp (cố định trước):** bằng chứng chính là validation (bước thử Thứ Sáu); public chỉ để chặn. Nộp
soup mới nếu public của nó ≥ 69,72 − 0,5 = 69,22. Không đạt → nộp 0019 (69,72), hoặc aux-full4 nếu 0019 không chạy
được trong Docker.

## 6. Lịch Thứ Năm tối → Thứ Sáu

| Giờ | Việc |
|---|---|
| Thứ Năm 18:00-24:00 | Claude: `train.py --init-adapter/--extra/--replay`, bộ sinh T2a, T2b, T4, T5, gate G1-G7, test CPU |
| Thứ Sáu 00:30 | Kết quả sàng lọc bài tập số fold 0 → quyết định tỉ lệ T1 |
| 04:00 | Kết quả fold 1-2 bài tập theo lỗi (ghi log) |
| 08:00-13:00 | Claude: T3, mở rộng T6, plan. Bạn: dữ liệu số (T1), T7 bằng Gemini |
| 13:00-14:00 | Đóng băng dữ liệu bản fold 0, chạy mọi gate |
| 14:00-15:00 | Upload code + 0012 fp16 lên acc2, acc5, acc6; push A, A', B |
| ~18:45 | Kết quả bước thử → áp luật mục 4 |
| 19:00-24:00 | Bản toàn bộ dữ liệu qua gate; tải 4 adapter aux-full4 từ acc2 (~1 GB) và upload fp16 lên 8 tài khoản (~2 GB, ~1 h); code + readings lên acc2-acc9; 64 plan chặng sẵn sàng; chạy thử script push tự động |
| Thứ Bảy 07:05 | Push tự động chặng 1 (lặp lại nếu QUEUED) |

## 7. Cần bạn làm / quyết

1. Đồng ý cho các lần chuyển file lớn: Thứ Sáu ~0,7 GB upload (bước thử) + ~1 GB tải + ~2 GB upload (S0);
   Chủ nhật ~3,9 GB tải + upload (soup cuối).
2. Dữ liệu số (T1) và câu diễn đạt lại bằng Gemini (T7), nếu muốn có T7.
3. Gửi ban tổ chức một câu hỏi ngắn: dùng **catalog** public (không dùng mẫu) để sinh dữ liệu cho app chưa có trong
   train có được không. Nếu không được → bỏ T6 và phần public của T3, và train lại sẽ không kịp, nên hỏi ngay Thứ Sáu.
4. Upload public hai lần: Thứ Bảy ~15:30 và Chủ nhật sáng.

## 8. Rủi ro và phương án dự phòng

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Dữ liệu tự sinh làm model trôi khỏi cách nói thật (như E2) | nửa ngẫu nhiên giảm ở bước thử | luật 1 bắt được; A' là nhánh không có câu tự viết |
| Model hỏi/từ chối nhiều hơn | số lần hỏi +10 ở bước thử | luật 1 chặn; giảm T4/T5 |
| Gate không qua kịp 14:00 | — | đẩy push muộn nhất 02:00 Thứ Bảy (phiên 3,7 h kết thúc trước 07:00) |
| Phiên bị QUEUED | — | `retry_push.sh`, push tự động lặp |
| Một tài khoản lỗi giữa chừng | chặng không ra adapter | soup cuối bỏ chuỗi đó; các chuỗi khác không phụ thuộc |
| Upload chậm Chủ nhật | > 3 h | soup cuối chỉ lấy 16 chuỗi (1,9 GB) |
| Ban tổ chức nói không với catalog public | — | bỏ T6/T3-public khỏi chặng chưa chạy; chọn model nộp không có chúng nếu còn kịp |

## 9. Không làm trong plan này

Train lại từ đầu, thay kiến trúc, speech mới (H), notes Gemini mới cho 386 mẫu (N/DN), DPO/cặp, chỉnh trọng số (WSP),
bỏ phiếu, beam. Mỗi thứ đã có kết quả DROP hoặc không đủ giờ.
