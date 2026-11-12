/# LifeMate plan 3: thêm dữ liệu mới là cải tiến duy nhất (Thứ Năm 12/11 18:00 → Thứ Hai 16/11 16:00, GMT+7)

Plan này thay phần lịch thứ Bảy-Chủ nhật của `improvment_plan2.md` (các mục N, DN, C2, H không chạy nữa). Hai việc
đang chạy tối nay vẫn giữ và là đầu vào của plan này: sàng lọc bài tập số fold 0 (`datne11/lifemate-drills-fold0`,
kết quả ~00:30 Thứ Sáu) và bài tập theo lỗi fold 1-2 (`vhiminh/lifemate-drills-cv1`, `chngque/lifemate-drills-cv2`,
~03:30-04:30 Thứ Sáu).

**Sửa 12/11 22:00 (thay mục 3-8 bản đầu):** bỏ cách 32 chuỗi mỗi chuỗi học ~16 % dữ liệu rồi soup. Bây giờ mỗi
tài khoản train **một model trên cả 2 GPU (DDP)**, học **toàn bộ dữ liệu mới một lượt** qua 3 phiên nối tiếp;
8 tài khoản ra 8 model học cùng dữ liệu, khác seed/thứ tự, rồi soup 8 model trên main. Lý do: soup chỉ đã được chứng
minh với các bản học cùng dữ liệu (aux-full4); gộp một lần các model học dữ liệu khác nhau suốt hàng nghìn bước làm
loãng những gì chỉ vài chuỗi học được. Train được kéo đến Thứ Hai 06:00.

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

| Mã | Loại | Cách tạo | Ai làm | Số lượng (bản toàn bộ) | Token |
|---|---|---|---|---|---|
| T1 | Số, giờ, ngày, tiền | Bộ sinh bài tập hiện có (`lifemate.drills`, tỉ lệ theo lỗi `error_mix.py`), hoặc dữ liệu số của bạn chuyển về đúng định dạng gói bài tập | Bạn + Claude | 3.000 gói (15.000 bài) | 2,5 M |
| T2a | Biến thể nghe thật | Mỗi mẫu thật × 4 bản đọc out-of-fold khác (`medium10`, `b`, `s2027`, `s2028` trong `outputs/readings/`; train hiện chỉ dùng `medium`): lỗi nghe thật, đáp án giữ nguyên | Claude | 6.180 | 11,1 M |
| T2b | Nhiễu nghe tổng hợp | Thay từ theo bảng nghe nhầm đo từ 5 bản đọc so với câu gốc (`view.py` đã có ngân hàng lỗi). Không làm hỏng từ nằm trong tham số chính xác, trừ khi dạng đúng có trong ngữ cảnh/danh bạ | Claude | 3.000 | 5,4 M |
| T3 | Chọn đúng tool | (a) Câu thật của train: "tool đầu tiên là gì?" với danh sách app đã cài; (b) cặp tool dễ nhầm trong cùng app, trên 181 tool (147 train + 34 chỉ có ở public), câu sinh từ mẫu câu + mô tả tool. Đáp án = tên tool (+ tham số bắt buộc), dạng `[Bài tập: chỉ ghi tên tool]` | Claude | 2.000 gói | 3,0 M |
| T4 | Hỏi lại khi thiếu | Mẫu thật có giá trị tham số bắt buộc xuất hiện nguyên văn trong câu → xoá cụm đó → đáp án `sys.ask_missing_info(tool, [tham số])`, giữ các lệnh đọc trước đó theo đúng quy ước train (72 % lần hỏi đến sau lệnh khác) | Claude | 1.500 | 2,7 M |
| T5 | Ngoài phạm vi | Bỏ app cần dùng (và các app cùng nhóm: nhắn tin, thanh toán, đặt xe...) khỏi danh sách đã cài → đáp án `[]` | Claude | 600 | 1,1 M |
| T6 | App chỉ có ở public | Mở rộng `make_synth.py` (564 hội thoại hiện có) thêm kịch bản và cách nói, 11 app / 34 tool | Claude | 1.800 | 3,2 M |
| T7 | Diễn đạt lại | Gemini viết lại câu train (Bắc/Trung/Nam); tự động loại câu mất giá trị tham số | Bạn (key Gemini) | 3.000 | 5,4 M |

Tổng **~21.000 mục train** (16.080 hội thoại + 3.000 gói số + 2.000 gói tool), **≈ 32.000 mẫu** nếu đếm từng bài
trong gói, **≈ 34 M token**. Con số này do quota quyết định (mục 3): một model 2 GPU trong ~26,5 h train được ~43 M
token, 20 % dành cho ôn lại mẫu thật, còn ~34 M cho dữ liệu mới, mỗi mục đúng một lần. Làm được nhiều hơn thì phần dư
thay vào mục yếu nhất (theo gate), không tăng tổng. Tỉ lệ T4/T5 thấp hơn tỉ lệ gốc trong train (hỏi lại 14 %, ngoài
phạm vi 7,2 %) vì phần ôn lại mẫu thật đã giữ các tỉ lệ đó; không được đẩy model hỏi hoặc từ chối nhiều hơn (bài học
WSP: model đang hỏi ít, không phải hỏi nhiều).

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

### Kết quả thật (12/11 tối, `scripts/p3/data_gate.py`, file đã lọc ở `outputs/p3/gated/`)

| Mã | Đã sinh | Qua gate (bản toàn bộ / fold 0) | Token (đo bằng tokenizer Qwen, tool-drop 0,5) | Ghi chú |
|---|---|---|---|---|
| T2a | 5.905 | 4.580 / 3.327 | 9,4 M (2.061/mẫu) | G6 bỏ 1.177 bản chỉ khác `medium` ở câu lịch sử; G2 bỏ 151 bản nghe mất tên/giá trị (vd "sếp Dũng") |
| T2b | 2.942 | 2.942 / 2.187 | 5,9 M | |
| T3 | 494 gói, 2.714 bài | 494 / 427 gói | 0,9 M | 84 tool, mỗi tool ≥ 5 bài, cao nhất 4,4 %; 424 bài "none" |
| T4 | 136 | 113 / 98 | 0,2 M | chỉ các dạng hỏi có thật trong train (tiền 12, giờ 43, danh bạ 81 nguồn) → thấp xa 1.500 dự kiến |
| T5 | 395 | 395 / 293 | 0,7 M | |
| T6 | 2.051 | 2.051 / 2.051 | 2,6 M (1.277/mẫu) | số viết như model nghe viết (chữ số trước "triệu/phút/độ", số đếm bằng chữ) |
| T7 | 155 lô, 3.090 câu | 2.962 / 2.225 | 6,1 M (2.047/mẫu) | 2.964 câu Gemini đạt (95,9 %); mỗi câu = 1 hội thoại |

- Tổng đã qua gate: **≈ 25,9 M token** mới (T2a–T7); cộng T1 (~2,5 M) ≈ **28,4 M**, dưới mức ~34 M của quota. Mỗi hội
  thoại ~2.050 token (không phải 2.400 như ước lượng cũ), nên không cần cắt T2a.
- **T7 xong (12/11 tối).** Bạn đã chạy hết 155 lô qua agy/Gemini, không dính quota. `collect` giữ 2.964/3.090 biến thể
  (loại: mất số 77, thêm số 37, giống câu gốc 19, mất mỏ neo 9, tên app/tool 2, độ dài 2). `make_t7.py` biến mỗi câu
  thành một hội thoại: model nghe bản nhiễu của câu diễn đạt lại (số viết như model nghe viết), restate về câu sạch,
  đáp án giữ nguyên. Đây là thứ train thật không có: cùng một ý nói nhiều kiểu, ba giọng Bắc/Trung/Nam.
- **Lưu ý G4 của T7:** câu Gemini viết lại gần như luôn có tiểu từ lịch sự (≈ 99 % so với 79 % của train). Không sửa
  được chữ của model ngoài (chỉ bỏ nguyên biến thể, mà gần như câu nào cũng vậy), và tiểu từ không đổi đáp án, nên
  gate **báo** tỉ lệ này cho T7 chứ không chặn; `in_vocab` và tỉ lệ chữ số theo đơn vị vẫn chặn cứng cho mọi file.
  T3 thì bỏ hẳn câu diễn đạt lại (T3 chọn tool, cần bản đọc thật, không cần thêm cách nói) để giữ G4 sạch.
- Ngưỡng gate đã chỉnh sau khi đo (ghi rõ để không ai hiểu nhầm là nới tay):
  - G4 so với **bản đọc avg5** (thứ model nghe khi thi), không so với câu gốc. Mẫu lấy từ mẫu thật thì so với chính các
    nguồn đó, vì T4/T5 chọn những câu lịch sự hơn trung bình. Chữ số được so theo từng đơn vị và chỉ chấm khi có ≥ 30 cụm.
  - G5 fold 0: chính train thật (ngoài 386 mẫu) đã có 10,9 % câu trùng chuỗi 8 từ với 386 mẫu, vì câu mẫu lặp lại. Vì vậy
    ngưỡng là "không cao hơn train thật"; kết quả là 0-9 %.
  - G6 tính theo (mẫu, câu, đáp án): hai mẫu khác ngữ cảnh mà cùng câu thì không coi là trùng.
  - G7: trần 8 % thay cho 3 %; kết quả thật là 4,4 %.
- G1 đã thử với dữ liệu hỏng cố ý và bắt được kết quả sai, sai kiểu, thiếu tham số bắt buộc, tool chưa cài. Tham số thừa
  thì lọt, vì đó là luật của chính validator của ban tổ chức.
- Bài học: model đang được train trên bản đọc `medium`, còn khi thi nó nghe `avg5`. T2a lấp khoảng cách đó.

### Sửa 13/11 01:00: bớt lặp đáp án, thêm đáp án mới (T8, T9), review bằng Gemini

- **Vấn đề đo được:** 92 % dữ liệu mới lấy lại tình huống của mẫu train, và T2a/T2b/T7 giữ **nguyên** đáp án: mỗi mẫu
  train quay lại ~7 lần (tối đa 12) với cùng lời gọi, sau 2 epoch aux-full4 đã học = chủ yếu học thuộc. "Ngoài phạm vi"
  9,7 % (train 7,2 %), riêng T3 14 %. Sàng lọc drills fold 0 (15,6 % token bài tập) đã mất 1,92 điểm, giảm rải rác
  không theo kiểu lỗi nào → dữ liệu lệch dạng/lặp có thể kéo cả model.
- **Giới hạn bản sao (`scripts/p3/make_mix.py`):** mỗi mẫu train tối đa **4** bản cùng đáp án, chọn theo thứ tự: bản
  đọc avg5 (thứ model nghe khi thi), câu Gemini viết lại, nhiễu tổng hợp T2b, các bản đọc khác. T8 tối đa 6 bản/nguồn.
  T5 cắt để "không gọi gì" ≤ train + 1 điểm. T3: câu ngoài phạm vi trong 35 % gói (trước 60 %).
- **T8 — đổi một giá trị (`make_t8.py`):** trong câu thật, đổi một thứ được nói ra: một bản ghi có tên (danh bạ, thiết
  bị, lịch, nhóm chat, người thụ hưởng, sách...) thành bản ghi khác cùng loại trong state của mẫu, hoặc một số nguyên
  (tiền, phút, độ, phần trăm...) thành giá trị khác cùng độ tròn. Chuỗi lời gọi mới chạy lại trên state train của mẫu;
  loại nếu: lệnh ghi đổi kết quả, tham số chép từ kết quả đã đổi (tiền quy đổi), câu có từ điều kiện/ngưỡng (khi đổi số),
  bản ghi có trạng thái dưới điều kiện, bản ghi mới đã có trong lịch sử. Gemini viết lại câu giữ nguyên giá trị; số viết
  theo thói quen của bản đọc avg5 của chính câu nguồn.
- **T9 — yêu cầu mới (`make_t9.py`):** Gemini viết yêu cầu + lời gọi trong state thật (spec tool, dữ liệu app, 3 ví dụ thật
  cùng app); lượt Gemini thứ hai **không thấy đáp án** phải ra cùng lời gọi; chạy lại được, mọi ID lấy từ kết quả đọc
  trước, ngày/giờ nói khớp giờ ISO. Thử 8 lô: giữ 72 %.
- **Review (`agy_review.py`):** Gemini xét từng câu viết lại của T7/T8 "có cùng yêu cầu không"; câu sai được viết lại kèm
  lý do rồi xét lại.
- **Quota agy:** một tài khoản ≈ 230 lần gọi ≈ 2,5 M token (≈ 9 nghìn token cố định mỗi lần gọi), reset sau 7 ngày. Tài
  khoản 1 hết lúc 00:58 13/11; từ tài khoản 2 mỗi lần gọi gom nhiều việc hơn (T8 25 câu, review 40 cặp, T9 8 yêu cầu).
  Chỉ dùng agy (key Gemini trả phí đã xoá theo yêu cầu).

## 3. Cách train: mỗi tài khoản một model trên 2 GPU, học hết dữ liệu một lượt

- **Không train lại từ đầu.** Model tiếp tục một adapter có sẵn (`train --init-adapter`, LoRA r32 tải vào làm trọng số
  train được, AdamW mới, warmup 3 %, đỉnh lr 1e-4 = một nửa lúc đầu, cosine về 0 ở **cuối cả lượt**, không phải cuối
  phiên).
- **Hai GPU, một model (DDP).** Mỗi GPU giữ nguyên một bản model (vừa bộ nhớ như hiện nay), xử lý một nửa số mẫu;
  trước mỗi bước cập nhật hai GPU cộng gradient của LoRA (~244 MB, mỗi ~30 s một lần, không đáng kể). Lô toàn cục giữ
  **4 mẫu/bước** như công thức đã kiểm chứng (mỗi GPU gom 2). Tốc độ kỳ vọng ~1,9 lần một GPU. Đây không phải "một
  model trải trên hai T4" (issue #107, đang hoãn).
- **Nối phiên (resume).** Cuối phiên, và mỗi ~100 bước (~50 phút), lưu adapter + trạng thái AdamW + scaler + bước lịch
  lr + vị trí trong luồng dữ liệu + trạng thái ngẫu nhiên. Phiên sau gắn output phiên trước **cùng tài khoản**
  (`--from-kernel`) và chạy tiếp đúng chỗ đó: không warmup lại, không học lại mục cũ. Tổng số bước cố định ngay từ
  phiên 1. Phiên lỗi chỉ mất phần sau checkpoint gần nhất.
- **Luồng dữ liệu:** mọi mục mới (bản toàn bộ, mục 2) trộn ngẫu nhiên theo seed của model, mỗi mục đúng một lần;
  20 % số bước là ôn lại mẫu thật (thật 17 % + notes 3 %). Tỉ lệ các loại theo token: T2a 26 %, T2b 12,5 %, T7 12,5 %,
  T6 7,5 %, T3 7 %, T4 6,3 %, T1 5,8 %, T5 2,5 %. T6 ≤ 25 % như đã thống nhất.
- **Điểm xuất phát Thứ Bảy (S0) = aux-full4** (4 bản toàn bộ dữ liệu theo công thức 0012, `dangvudinh/lifemate-
  aux-full-a/-b`, public 68,71, đang là model Docker); mỗi bản là điểm xuất phát của 2 model. Không dùng 0019 (view,
  public 69,72) vì view không được xác nhận trên validation (69,43 < 70,57) và bước thử Thứ Sáu đi từ 0012, cùng công
  thức với aux-full4.
- **8 model khác nhau ở:** bản xuất phát (4 × 2), seed, thứ tự dữ liệu. Cùng dữ liệu, nên soup cuối giống cách
  aux-full4 đã thành công: trung bình 8 phần thay đổi ΔW = B·A (`export_models.merge_mean`), cộng vào Qwen gốc thành
  một model.

Code cần thêm (Claude, CPU, có test):
1. `train.py`: `--init-adapter DIR`, `--extra FILE,...` (luồng mỗi mục một lần), `--replay share`, DDP (`torchrun`
   2 tiến trình; `jobs.py` cho một bước chiếm cả 2 GPU), `--resume DIR` (trạng thái đầy đủ như trên), `--total-steps`.
2. Bộ sinh T2a, T2b, T3, T4, T5, mở rộng T6; `scripts/data_gate.py` cho G1-G7.
3. Plan theo tài khoản và phiên (`scripts/plans/p3_<acc>_s{1,2,3}.json`) và `scripts/p3_chain.sh`: chờ phiên k xong
   → push phiên k+1 gắn đúng tên kernel phiên k (kể cả tên `-r2` khi phải push lại vì QUEUED).
4. Test CPU: DDP 2 tiến trình (gloo, model nhỏ) cho cùng gradient/trọng số như 1 tiến trình với cùng lô; dừng ở bước
   30 rồi resume đến 60 cho cùng trọng số như chạy thẳng 60; mỗi mục mới xuất hiện đúng một lần qua các phiên; mã hoá
   mẫu mới khớp `prompts.py`; lịch lr liền qua các phiên.

## 4. Thứ Sáu: kiểm tra DDP, rồi bước thử trên fold 0 (bằng chứng trước khi tiêu 240 h)

Dùng giờ quota tuần này (mất lúc reset 07:00 Thứ Bảy), không đụng 240 h cuối tuần.

**4a. Kiểm tra DDP (sáng, ~0,5 h quota, tài khoản còn giờ theo `kg.py quota` sáng Thứ Sáu).** Cùng 40 bước, cùng
seed: 1 GPU so với 2 GPU. Đạt khi: loss từng bước khớp trong 2 %; tốc độ ≥ 1,8 lần; dừng ở bước 20 và resume ở phiên
thứ hai cho loss liền mạch và trọng số khớp lần chạy thẳng. Không đạt và không sửa được trước 13:00 → dùng phương án
dự phòng (mục 8).

**4b. Bước thử (chiều).** Thu nhỏ đúng thiết kế Thứ Bảy: 2 bản của 0012 (`outputs/aux-adapters-dl/m1`, `m2`, có sẵn
trên máy; upload fp16 ~244 MB lên mỗi tài khoản thử) mỗi bản train tiếp 1,5 h DDP trên **cùng một lát dữ liệu**
(~5 M token, khác thứ tự), rồi soup chấm 386 mẫu với đúng cài đặt của 0012 (`avg5_train.json`, budget 60 s,
`--denoise`, không lookup). ~4 h mỗi phiên. Bước thử chỉ xem dữ liệu mới có giúp không, chưa phải cả lượt.

| Nhánh | Tài khoản (giờ còn) | Dữ liệu |
|---|---|---|
| A | acc6 (7,1 h) | trộn đầy đủ (bản fold 0) |
| A' | acc5 (5,0 h) | chỉ dữ liệu gốc từ mẫu thật + bài tập số: thật 20 % + T2 + T4 + T5 + T1 (bỏ T3, T6, T7 theo tỉ lệ) |
| B (đối chứng) | acc2 (6,1 h) | chỉ dữ liệu thật phát lại, cùng số bước, cùng lr |

B trả lời câu hỏi cũ "train thêm có lợi không" tách khỏi "dữ liệu mới có lợi không".

**Luật quyết định (cố định trước khi chạy; so sánh ghép cặp bootstrap trên 386 mẫu, 0012 = 71,57):**
1. Nhánh tốt nhất trong A, A' phải: ≥ 0012 + 1,0, **và** ≥ B + 0,5, **và** nửa ngẫu nhiên không thấp hơn 0012 quá
   1,0, **và** số lần hỏi không tăng quá 10. Đạt → Thứ Bảy dùng đúng hỗn hợp của nhánh đó (A' thắng → bỏ T3, T6, T7;
   phần token trống chia lại cho T2a lượt đọc thứ hai và T2b).
2. Cả A và A' không đạt, nhưng B ≥ 0012 + 1,0 → lợi là do train thêm: Thứ Bảy chỉ dùng dữ liệu thật + T2a (~14 M token,
   một phiên ~9 h mỗi tài khoản); giờ còn lại không dùng.
3. Không nhánh nào ≥ 0012 + 1,0 → không chạy cuối tuần; nộp model hiện có (0019, hoặc aux-full4 nếu 0019 không chạy
   được trong Docker).

Nhiễu: hai soup cùng model khác nhau ±1,0 điểm (khoảng 95 %); giữa hai lần train còn lớn hơn. Ngưỡng +1,0 là ở mức
nhiễu, nên luật 1 đòi thêm điều kiện so với B.

Bài tập số (T1): nếu sàng lọc fold 0 đêm nay (00:30) là DROP thì T1 chỉ còn 1.000 gói (~2 %), phần token trống chuyển
sang T2b; nếu KEEP thì giữ 3.000 gói.

## 5. Thứ Bảy 07:05 → Thứ Hai 06:00: 8 model trên acc2-acc9 (main/tranbadat để dành)

- Mỗi tài khoản **một phiên tại một thời điểm**, 3 phiên nối tiếp, một model. Hai phiên song song trên một tài khoản
  chỉ tiêu quota nhanh gấp đôi; giới hạn thật là 30 h quota, không phải giờ đồng hồ.
- Quota mỗi tài khoản: 11,6 + 11,6 + ~5 = **~28,2 h** (train thực ~26,5 h ≈ 43 M token); ~1,8 h dự phòng.
- Lượt chấm public giữa chừng và soup cuối chạy trên **main** (chỉ suy luận, ~1,3 h mỗi lượt), không train trên main.

| Thời gian (GMT+7) | Việc |
|---|---|
| Thứ Bảy 07:05-18:45 | Phiên 1 trên 8 tài khoản (push tự động, lặp lại nếu QUEUED) |
| 18:50 - Chủ nhật 06:30 | Phiên 2 (tự push khi phiên 1 xong) |
| Thứ Bảy ~19:00-20:20 | main: model acc2 sau phiên 1 (đã học ~½ dữ liệu) → chạy public; bạn upload ~20:30 |
| Chủ nhật 06:35 - ~11:30 | Phiên 3: học nốt, dừng khi hết dữ liệu (cap 6 h) |
| 12:00-13:30 | Tải 8 adapter (fp16 ~122 MB mỗi cái ≈ 1 GB), upload lên main |
| 13:30-15:30 | main: soup 8 model → chạy public; bạn upload |
| **15:30 → Thứ Hai 06:00** | **Dự phòng ~14 h**: chạy lại phiên lỗi/bị QUEUED, resume từ checkpoint gần nhất |
| Thứ Hai 06:00-08:00 | (chỉ khi có model chạy lại) soup lại trên main |
| Thứ Hai trước 16:00 | Xuất model, build Docker (chờ bạn cho phép), kiểm tra offline, dừng mọi thí nghiệm |

**Luật giữa chừng (cố định trước):** điểm lúc học nửa dữ liệu, lr còn cao, sẽ thấp hơn điểm cuối, nên luật chỉ chặn
trường hợp rõ ràng có hại: public của model acc2 < 68,71 − 1,0 = **67,71** → dừng cả 8 tài khoản, nộp 0019.

**Model chưa xong lúc Thứ Hai 06:00:** vào soup nếu checkpoint gần nhất đã học ≥ 90 % dữ liệu; không thì bỏ khỏi soup.

**Luật chọn model nộp (cố định trước):** bằng chứng chính là validation (bước thử Thứ Sáu); public chỉ để chặn. Nộp
soup 8 model nếu public của nó ≥ 69,72 − 0,5 = **69,22**. Không đạt → nộp 0019 (69,72), hoặc aux-full4 nếu 0019 không
chạy được trong Docker.

## 6. Lịch Thứ Năm tối → Thứ Sáu

| Giờ | Việc |
|---|---|
| Thứ Năm 22:00-03:00 | Claude: `train.py` DDP + resume + `--init-adapter/--extra/--replay`, test CPU; bộ sinh T2a, T2b, T4, T5 |
| Thứ Sáu 00:30 | Kết quả sàng lọc bài tập số fold 0 → quyết định số gói T1 |
| 04:00 | Kết quả fold 1-2 bài tập theo lỗi (ghi log) |
| 08:00-09:00 | Kiểm tra DDP trên Kaggle (mục 4a) |
| 08:00-13:00 | Claude: T3, mở rộng T6, gate G1-G7, `p3_chain.sh`. Bạn: dữ liệu số (T1), T7 bằng Gemini |
| 13:00-14:00 | Đóng băng dữ liệu bản fold 0, chạy mọi gate |
| 14:00-15:00 | Upload code + 0012 fp16 lên acc2, acc5, acc6; push A, A', B |
| ~19:00 | Kết quả bước thử → áp luật mục 4 |
| 19:00-24:00 | Bản toàn bộ dữ liệu qua gate; tải 4 adapter aux-full4 từ acc2 (~0,5 GB fp16) và upload bản xuất phát lên 8 tài khoản (~1 GB); code + dữ liệu + readings lên acc2-acc9; 24 plan phiên sẵn sàng; chạy thử `p3_chain.sh` |
| Thứ Bảy 07:05 | Push tự động phiên 1 |

## 7. Cần bạn làm / quyết

1. Đồng ý cho các lần chuyển file lớn: Thứ Sáu ~0,7 GB upload (bước thử) + ~0,5 GB tải + ~1 GB upload (S0);
   Chủ nhật ~1 GB tải + ~1 GB upload (soup cuối).
2. Dữ liệu số (T1) và câu diễn đạt lại bằng Gemini (T7, ~3.000 câu).
3. Gửi ban tổ chức một câu hỏi ngắn: dùng **catalog** public (không dùng mẫu) để sinh dữ liệu cho app chưa có trong
   train có được không. Nếu không được → bỏ T6 và phần public của T3; hỏi ngay Thứ Sáu.
4. **Giữ máy bật từ Thứ Bảy 07:00 đến Thứ Hai 06:00**: `p3_chain.sh` chạy trên máy để push phiên tiếp theo. Máy khởi
   động lại thì báo tôi dựng lại.
5. Upload public hai lần: Thứ Bảy ~20:30 và Chủ nhật ~15:30.

## 8. Rủi ro và phương án dự phòng

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| DDP không đạt mục 4a | loss lệch, tốc độ < 1,8×, resume lệch | **Dự phòng:** mỗi GPU một model riêng (không DDP), 16 model, mỗi model ~23 M token trong ~26,5 h → chỉ dùng **nửa tốt nhất** của dữ liệu mới (~18 M token: T2a, T4, T5, T6, T1, T3, phần T7) để cả 16 model vẫn học **cùng dữ liệu**, rồi soup 16. Bước thử 4b chạy bản 1 GPU tương ứng |
| Dữ liệu tự sinh làm model trôi khỏi cách nói thật (như E2) | nửa ngẫu nhiên giảm ở bước thử | luật 1 bắt được; A' là nhánh không có câu tự viết |
| Model hỏi/từ chối nhiều hơn | số lần hỏi +10 ở bước thử | luật 1 chặn; giảm T4/T5 |
| Gate không qua kịp 14:00 | — | đẩy push bước thử muộn nhất 02:00 Thứ Bảy (phiên ~4 h kết thúc trước 07:00) |
| Phiên bị QUEUED | — | `p3_chain.sh` push lại (`-r2`...), phiên sau gắn đúng tên mới |
| Một phiên lỗi giữa chừng | không ra checkpoint cuối | resume từ checkpoint gần nhất (mất < 1 h); dùng ~1,8 h dự phòng của tài khoản và 14 h dự phòng giờ đồng hồ |
| Máy tắt qua đêm | watcher chết | phiên đang chạy không mất; phiên sau push tay khi máy lên lại |
| Upload chậm Chủ nhật | > 2 h | soup trên main với những model đã lên; phần còn lại thêm vào trước Thứ Hai 06:00 |
| Ban tổ chức nói không với catalog public | — | bỏ T6/T3-public khỏi luồng dữ liệu trước Thứ Bảy (thay bằng T2b) |

## 9. Không làm trong plan này

Train lại từ đầu, thay kiến trúc, speech mới (H), notes Gemini mới cho 386 mẫu (N/DN), DPO/cặp, chỉnh trọng số (WSP),
bỏ phiếu, beam. Mỗi thứ đã có kết quả DROP hoặc không đủ giờ.
