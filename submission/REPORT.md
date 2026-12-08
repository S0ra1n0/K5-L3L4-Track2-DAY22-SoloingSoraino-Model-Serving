# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: SoloingSoraino (1 người: Nguyễn Lê Đăng Khoa - 2A202603847) · Máy: Intel Core i7-11800H (8 lõi / 16 luồng), RAM 31,7 GB, NVIDIA RTX 3070 Laptop 8 GB VRAM (driver 610.60), Windows 11 · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, bản build sẵn `win-cuda-12.4-x64`), llama-server / llama-bench / llama-perplexity, backend CUDA
Model: Qwen3-8B (GGUF chính thức `Qwen/Qwen3-8B-GGUF`: Q4_K_M 5,0 GB và Q8_0 8,7 GB, kiểm sha256) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server với Qwen3-8B-Q4_K_M, -np 2, prompt đặt khối system + tool cố định ở đầu để tái dùng prefix cache. Ở SLO TTFT p95 ≤ 2 s, knee của -np 2 là 0.5 req/s (-np 1: 0.25; -np 4: không có vì tràn VRAM). Q4_K_M qua gate; Q8_0 bị loại vì không vừa 8 GB VRAM nên chậm ~28 lần ở decode

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-8B-Q4_K_M` | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.5 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức (attention chuẩn GQA): `bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × 2 byte (f16)`.

| Config | layers | kv_heads | head_dim | B/token (f16) | MiB @ `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448,0 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448,0 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576,0 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576,0 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640,0 |

Đối chiếu với llama-server (`-v`, dòng `llama_kv_cache: size = …`, bỏ lượt thử "fit" 0,00 MiB), cùng `-c 4096`:

| Model | KV type | Tính (MiB) | Server báo (MiB) | Lệch % |
|---|---|---|---|---|
| Qwen3-8B-Q4_K_M | f16 | 576,00 | 576,00 | 0,00 |
| Qwen3-8B-Q4_K_M | q8_0 (`-fa on`) | 306,00 | 306,00 | 0,00 |
| Qwen3-8B-Q4_K_M | q4_0 (`-fa on`) | 162,00 | 162,00 | 0,00 |

Nguồn: `results/kv.json` (`server_checks`), log `results/logs/kv-*.log` (dòng `llama_kv_cache: size = 576.00 MiB (4096 cells, 36 layers, 1/1 seqs), K (f16): 288.00 MiB, V (f16): 288.00 MiB`). Cả 37/37 layer nằm trên GPU (CUDA0); bước fit của llama.cpp dự kiến dùng 5.139 MiB / 7.128 MiB VRAM trống.

__Tất cả đều không lệch:__ Qwen3 là GQA chuẩn, không sliding window / không layer tuyến tính → công thức áp nguyên; model hybrid (Qwen3.5/4) hoặc MLA (DeepSeek) thì hàm từ chối. q8_0 không đúng 1 byte/phần tử vì mỗi block 32 giá trị có thêm 1 scale f16 (34 byte / 32 giá trị).

## 2 · Thứ tự prompt

**Dự đoán (viết TRƯỚC khi chạy):** B chậm hơn A khoảng gần 50 lần. Server có thử reuse (log: trying to reuse chunks) nhưng vòng lặp chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt: token giây đã đổi chặn mọi khớp phía sau. (17:15 8/12/2026)
```
A: [khối cố định ~2.990 token] [giờ + câu hỏi ~40 token]
B: [giờ] [khối cố định] [câu hỏi]
```
- A: giờ nằm cuối nên prompt_n chỉ khoảng 40.
- B: khớp khoảng 14 token đầu (giờ), mọi token sau phải tính lại

Kết quả, 20 lượt mỗi biến thể, `-np 1`, prompt ≈ 3.032 token:

| Biến thể | TTFT trung vị (ms) | cache_n trung vị | prompt_n trung vị |
|---|---|---|---|
| A · reuse 0 | **52** (min 45 · max 63) | 2.990 | 42 |
| B · reuse 0 | **2501** (min 1788 · max 2784) | 14 | 3.018 |
| B · reuse 256 | **3497** (min 2617 · max 4123) | 14 | 3.018 |

Thí nghiệm tuỳ chọn `--trim-demo` (prompt mới *bỏ* đoạn ghi chú ở đầu thay vì đổi một token):

| reuse | Request | TTFT (ms) | prompt_n | cache_n |
|---|---|---|---|---|
| 0 | cũ: có ghi chú ở đầu | 3173 | 3.052 | 0 |
| 0 | mới: bỏ ghi chú | 2521 | 3.000 | 3 |
| 256 | cũ: có ghi chú ở đầu | 2147 | 3.052 | 0 |
| 256 | mới: bỏ ghi chú | 158 | 1 | 3.002 |

Nguồn: `results/prompt_order.json`, Qwen3-8B-Q4_K_M, `-np 1`, 20 lượt mỗi biến thể. Tốc độ prefill suy ra từ `prompt_n ÷ prompt_ms` (lượt 2–4): B·reuse 0 ≈ 1.580–1.620 token/s, B·reuse 256 ≈ 1.080–1.170 token/s.

B chậm hơn A khoảng 48 lần (2501 / 52), dự đoán "gần 50 lần" nên đúng. Dự đoán reuse không cứu được B cũng đúng do B·reuse 256 vẫn có `cache_n = 14` và phải tính lại 3.018 token. Trim-demo cho thấy reuse chỉ có tác dụng khi prompt bỏ bớt một đoạn: reuse 256 đưa TTFT từ 2521 ms xuống 158 ms (cache_n 3 → 3.002). Prefix cache chỉ dùng lại phần đầu khớp nguyên văn: B đổi dòng giờ ngay sau ~14 token đầu nên mọi token phía sau phải tính lại; vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên token giờ đã đổi chặn mọi khớp phía sau.

__Kết luận:__ Nên để khối cố định ở đầu, các phần thường xuyên thay đổi nên để ở sau (giờ, câu hỏi).

__Giới hạn:__ B·reuse 256 còn chậm hơn B·reuse 0 khoảng 1 giây. Tốc độ prefill suy ra từ log là khoảng 1.100 token/s, so với khoảng 1.600 token/s ở B·reuse 0. Nguyên nhân __chưa xác định__.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0.1 · trùng token đầu ≥ 87 % · tụt điểm tiếng Việt ≤ 7 điểm % so với bản lớn nhất. Lý do: "Đổi độ chính xác lấy tốc độ, tiếng Việt lệch max 2 câu".

| Bản | GiB | tg128 t/s (± sd, n lần) | pp512 t/s (± sd) | mean KLD | top-1 % | PPL ratio | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M | 4.68 | 70.8 ± 0.7 (n=5) | 2446 ± 29 | 0.0131 | 90.2 | 1.012 | 24 | QUA |
| Qwen3-8B-Q8_0 (base, tham chiếu) | 8.11 | 2.5 ± 0.1 (n=5) | 113 ± 1 | 0.0000 | 99.95 | 1.000 | 23 | QUA (tự so với chính nó) |

Base logits: GV chưa gửi `Qwen3-8B-base.kld` nên tự tính từ **Q8_0** (`--base-model models/Qwen3-8B-Q8_0.gguf`, 8 chunk × 512 token) → KLD đo độ lệch của Q4_K_M so với Q8_0, không phải so với bản 16 bit; dòng Q8_0 so với chính nó nên KLD ≈ 0 là hiển nhiên. Cửa 3: Q4_K_M được 24/30 so với 23/30 của Q8_0 (tụt −3,3 điểm, tức hơn 1 câu). Nguồn: `results/quant.json`, `results/logs/quant-run.txt`, `results/logs/kld-*.log`.

Thiết bị: llama-bench báo cả hai chạy trên RTX 3070 Laptop GPU (8 GB). Log của bản build này không in số layer lên GPU. Q4_K_M (4,68 GiB) vừa VRAM; Q8_0 (8,11 GiB) lớn hơn VRAM nên không thể nằm trọn trên GPU → tg chỉ 2,5 t/s (chậm ~28 lần) và pp 113 t/s, nhiều khả năng do tràn sang bộ nhớ dùng chung/CPU. Lúc đo còn ~2 GB VRAM bị app nền giữ (Opera GX, Discord, Steam).

Trên máy này Q4_K_M nhanh hơn Q8_0 ở cả decode (tg 70,8 so với 2,5 t/s) lẫn prefill (pp 2446 so với 113 t/s). Phần chênh lớn như vậy không chỉ do quant: Q8_0 (8,11 GiB) không vừa 8 GB VRAM nên một phần chạy ngoài GPU. Nếu cả hai cùng nằm trọn trên GPU, quant chủ yếu tăng tốc decode (bị giới hạn bởi băng thông bộ nhớ, đọc ít byte hơn), còn prefill bị giới hạn bởi tính toán nên ít hưởng lợi. Q4_K_M qua cả cửa 1 (KLD 0,013 ≤ 0,1; top-1 90,2 % ≥ 87 %) và cửa 3 (24/30, không tụt so với 23/30 của Q8_0). Cửa 2 chưa đo.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO (ghi trước khi đo): TTFT p95 ≤ 2 s, ITL ≤ 100 ms. **Dự đoán (viết TRƯỚC khi chạy):** `-np 2` thắng, cho knee cao nhất khoảng ~3,5 req/s (17:40 8/12/2026).

Tải open-loop Poisson, 20 request mỗi mức, cùng seed (22) cho mọi mức, warm-up mọi slot, prefix chung, `--n-predict 32` + `ignore_eos`, `-c = 4096 × -np`, model Qwen3-8B-Q4_K_M. Rate tự đặt `0.25 0.5 0.75 1 1.5 2 3 4` req/s; script bỏ các mức cao hơn khi p95 TTFT > 2,5 × SLO.

| -np | Các mức rate (req/s) | p95 TTFT theo rate (s) | Knee (req/s) | ITL p50 (ms) | Goodput max (req/s) |
|---|---|---|---|---|---|
| 1 | 0.25 · 0.5 · 0.75 · 1 | 1.79 · 2.84 · 4.20 · 6.58 | **0.25** | 36–42 | 0.37 (ở 0.5) |
| 2 | 0.25 · 0.5 · 0.75 · 1 · 1.5 · 2 | 0.38 · 1.43 · 2.14 · 1.78 · 4.27 · 7.92 (hàng chờ dài ra) | **0.5** | 30–46 | 0.91 (ở 1.0) |
| 4 | 0.25 | 5.80 | không có (vỡ SLO ngay mức thấp nhất) | 229 | 0.00 |

Một request chạy một mình: `-np 1` 1,34 s · `-np 2` 1,47 s · `-np 4` 14,56 s (TTFT 2,29 s). Nguồn: `results/sweep.json`, `results/sweep.svg`, `results/logs/sweep-run.txt`.

Ghi chú đo: lần sweep đầu tiên bị bỏ vì app desktop giữ ~3,9 GB VRAM (prefill tụt còn ~91 token/s, một request mất 17 s); lần này chạy lại sau khi tắt các app đó. Với `-np 4`, `-c 16384` cần thêm 2.304 MiB KV, cộng model ~5,1 GB vượt VRAM trống (~6,3 GB), nhiều khả năng tràn sang bộ nhớ dùng chung (log server không in dòng xác nhận) → ITL tăng từ ~36 ms lên 229 ms, nên `-np 4` chỉ có 1 mức rate (`verify.py` báo FAIL "< 4 mức rate" cho `-np 4`).

So với dự đoán: đúng là `-np 2` thắng nhưng sai ở độ lớn (thực tế là 0.5 so với ~3,5 đã dự đoán). Giá của việc thêm slot: từ 1 lên 2 slot, ở cùng rate 1.0, ITL p50 tăng nhẹ từ 38 lên ~43 ms, nhưng goodput tăng gấp ~2.5 lần (0.37 → 0.91). Lên 4 slot thì vỡ hẳn vì hết VRAM. Răng cưa ở 0.75 và 1.0 là nhiễu của 20 request. `-np 4` bị loại vì VRAM 8 GB, ngoài ra `-np 8` cũng chưa từng được đo do hết VRAM.

![Knee](../results/sweep.svg)

## Giới hạn

- Lần sweep đầu bị bỏ vì app desktop giữ VRAM.
- `-np 4` chỉ đo được 1 mức rate.
- Mỗi mức chỉ có 20 request, nên p95 dễ nhiễu (chính là răng cưa ở 0.75 và 1.0).
- Base KLD là Q8_0 vì GV chưa gửi file `.kld`, nên KLD đo độ lệch so với Q8_0, không phải so với bản 16 bit.

## Ghi chú dùng AI

- __AI:__ Setup, chạy lệnh đo, sửa bug, format các file và hướng dẫn Human
- __Human:__ Đọc hiểu, điền dự đoán trước khi cho AI chạy lệnh đo, điền các report, double check AI's work, commit 
