# phasereplay-lab

Mô hình đồ chơi exact (mọi xác suất/kỳ vọng là `Fraction`, thư viện
chuẩn thuần) về **truy hồi replay theo pha thực thi** cho mô hình
vision-language-action: khi chuyên biệt hoá một policy bằng replay,
mẫu được replay phải khớp với việc robot *đang làm*, không chỉ khớp
với thứ nó *nhìn thấy*. Lab đếm toàn bộ kết quả truy hồi trên các
pool hữu hạn và hỏi: khóa theo pha thắng cosine ở đâu, thua ở đâu,
và chỉ số "tỉ lệ láng giềng hợp pha" nói được gì về thành công?

Lấy cảm hứng từ abstract của *Alignment-Keyed Replay: Retrieving by
Execution Phase to Specialize Vision-Language-Action Models*
(arXiv:2612.36454, nộp 22/12/2026): 34% trong 5 láng giềng cosine
gần nhất thuộc pha không tương thích; khóa theo pha tăng tỉ lệ hợp
pha thêm 16 điểm và thành công miền đích thêm 6,4 điểm phần trăm với
12 demo đích, đổi lại giảm 0,9 điểm ở miền cũ. Lab này **không tái
lập** encoder, dữ liệu LIBERO hay thực nghiệm của tác giả. Mọi mô
hình dưới đây do lab tự định nghĩa tường minh để đếm được toàn bộ.

## Mô hình

- Pool ứng viên là đa tập hữu hạn các mẫu có kiểu: **CR** (hợp pha +
  đúng đối tượng), **ALIAS** (sai pha + đúng đối tượng, ví dụ rút lui
  so với tiếp cận — nhìn giống hệt), **CI** (hợp pha + sai đối tượng),
  **II** (sai pha + sai đối tượng, chất độn trơ). Mỗi kiểu có điểm
  tương đồng thị giác, cờ hợp pha và tiện ích huấn luyện có dấu
  (CR `+1`, ALIAS `−1`, CI `−3/2`, II `0` trong pool chuẩn).
- Xếp hạng theo điểm hữu tỉ; hoà điểm phá ngẫu nhiên đều — phân phối
  top-k là siêu bội đa biến exact. Các khóa so sánh: cosine (chỉ thị
  giác), trọng số `visual + λ·phase_match`, khóa pha nhiễu (recall
  `q`, khớp giả `r`, nhị thức exact), khóa thời gian trôi (elapsed),
  lịch sử gộp (pooled, không thứ tự) và cửa sổ có thứ tự.
- Thành công thích ứng đo bằng tiện ích kỳ vọng của tập replay và
  bằng bỏ phiếu đa số có trọng số hại `h` (mẫu hợp pha `+1`, sai pha
  `−h`). Ngân sách demo đích, sức chứa buffer cố định, độ mịn pha
  `P` và dịch chuyển appearance đều quét exact.

## Phát hiện chính

1. **34% láng giềng sai pha là một tỉ lệ pool, không phải một hằng
   số của cosine.** Khi mẫu hợp pha và mẫu alias hoà điểm thị giác,
   tỉ lệ sai pha trong top-5 đúng bằng phần alias trong nhóm hoà:
   alias 5/10/20/40 so với 20 mẫu hợp pha cho 20,00/33,33/50,00/
   66,67% sai pha. Con số 34% của abstract tương ứng pool mà alias
   chiếm khoảng một phần ba nhóm hoà. Tăng `k` không đổi tỉ lệ này
   (đồng nhất thức) nhưng cứu bỏ phiếu đa số: cùng pool alias=10,
   thành công đa số 66,67% ở `k=1` → 80,88% ở `k=5` → 97,49% ở
   `k=15`. Báo cáo tỉ lệ láng giềng mà không báo `k` là thiếu một
   nửa câu chuyện.
2. **λ có vách đá dưới và đỉnh ở giữa — hợp pha đơn điệu, tiện ích
   thì không.** Trong pool chuẩn (CR nhìn kém alias `3/4` so `1` do
   dịch appearance), `λ ≤ 1/8` không làm gì cả (hợp pha 0%, tiện ích
   `−5`): khóa pha yếu hơn khoảng cách thị giác thì vô hình. Tiện
   ích đỉnh tại `λ = 3/8` (`+1,00`, hợp pha chỉ 60%) rồi giảm khi
   `λ` lớn kéo mẫu CI (đúng pha, sai đối tượng) vào thay alias:
   `λ = 5/8` hợp pha 100% nhưng tiện ích `0,00`. Tối ưu tỉ lệ hợp
   pha và tối ưu tiện ích là hai bài toán khác nhau; λ tối ưu nằm
   trong khoảng mở giữa hai khoảng cách điểm, không ở cực trị.
3. **Độ chính xác của khóa pha quan trọng hơn độ phủ.** Khóa nhiễu
   `λ = 3/8`: recall `q = 1/2` không khớp giả vẫn giữ hợp pha
   40,00%, trong khi recall hoàn hảo `q = 1` nhưng khớp giả
   `r = 1/2` sụp còn 23,59% (tiện ích `−2,64`). Khớp giả đưa alias
   lên đầu hàng đợi; bỏ sót chỉ để mẫu tốt ở lại pool. Encoder pha
   nên được huấn luyện/đánh giá theo precision tại pha truy vấn,
   không chỉ accuracy trung bình.
4. **Khóa elapsed-time chỉ là khóa pha khi mọi quỹ đạo cùng tốc
   độ.** Census mọi frame truy vấn: không warp tốc độ, 82,35% mẫu
   khớp elapsed là hợp pha; warp `(8,12,16)` còn 59,78%, warp
   `(6,12,24)` còn đúng 50,00%, `(4,12,36)` còn 47,50% — tệ hơn
   tung đồng xu có điều kiện. Nới dung sai elapsed mua recall bằng
   precision (tol `0 → 1/4`: recall 19,44% → 87,04%, hợp pha
   65,62% → 47,00%). Pha là hàm của tiến độ, không phải của đồng
   hồ; baseline elapsed trong abstract thua vì lý do cấu trúc này.
5. **Lịch sử gộp mù hướng theo đồng nhất thức; cửa sổ có thứ tự
   trả giá bằng độ cũ.** Khóa pooled (chỉ đa tập/trung bình cửa sổ)
   không phân biệt được cửa sổ với bản đảo ngược thời gian của nó:
   ở cửa sổ 8, 93,75% cửa sổ nhị phân có bản đảo khác mà cùng khóa
   pooled — tiếp cận và rút lui là một. Cửa sổ có thứ tự đọc được
   hướng (độ chính xác 50,00% ở 1 frame → 92,94% ở 8 frame, nhiễu
   lật `1/4`; chỉ 71,02% khi nhiễu `2/5`), nhưng ngay sau chuyển
   pha 3 bước, cửa sổ 8 chứa 62,50% frame của pha cũ. Độ dài cửa sổ
   tối ưu bị kẹp giữa nhiễu hướng và độ cũ tại biên pha.
6. **Ít demo là nơi khóa pha đáng giá nhất — và buffer cố định
   biến nó thành bảo hiểm cho miền cũ.** Với hoà thị giác, 3 demo
   đích: cosine hợp pha 23,08%/đa số 3,50% so khóa pha 60,00%/
   100%; 12 demo: 54,55%/59,40% so 100%/100%; 40 demo cosine tự
   bắt kịp 80,00%/95,17%. Trong buffer 30 slot, đạt 90% thành công
   miền đích cần 22 slot khi mỗi mẫu đích phủ `1/10` (miền cũ còn
   56,95%) nhưng chỉ 11 slot khi phủ `1/5` (miền cũ giữ 86,49%):
   mẫu replay *đúng pha* là mẫu hiệu quả hơn, nên khóa pha mua
   thành công miền đích mà không phải bán miền cũ — cơ chế đứng sau
   cặp số `+6,4 / −0,9` của abstract.
7. **Pha càng mịn, cosine càng mù và khóa càng nhiễu — có điểm
   gãy.** Appearance lặp mỗi hai pha: hợp pha của cosine đúng
   `2/P` (100/50/25/12,50% ở `P = 2/4/8/16`, đồng nhất thức).
   Nhưng khóa pha nhiễu với recall giảm theo `P` (`1, 3/4, 1/2,
   1/4`) cho tiện ích `+5,00/+3,51/+0,96/−1,82`: ở `P = 16` khóa
   pha vẫn thắng cosine về hợp pha (31,84% so 12,50%) mà tiện ích
   đã âm. Chia pha mịn hơn khả năng phân biệt của encoder là tự
   làm hại.
8. **Dịch appearance là vách đá theo λ, và +16 điểm hợp pha không
   có giá cố định.** Khi mọi mẫu CR bị dịch (điểm thị giác `1 →
   1/2`), cosine hợp pha 0% và `λ = 1/4` vẫn 0% — λ phải vượt
   khoảng dịch mới có tác dụng (`λ = 1/2`: 50,00%). Ở phía thành
   công, tỉ lệ hợp pha `f` hoà vốn tại `h/(1+h)` (50% ở hại
   `h = 1`, 66,67% ở `h = 2`, 75% ở `h = 3`); +16 điểm từ
   `f = 1/2` mua `50,00% → 78,01%` thành công đa số ở `h = 1`
   nhưng chỉ `18,75% → 44,78%` ở `h = 2` và vẫn dưới hoà vốn.
   Láng giềng trùng lặp (cùng quỹ đạo) làm phẳng đường cong: ở
   `f = 7/10`, 5 láng giềng độc lập cho 83,69%, một khối trùng 5
   cho đúng 70,00% — và dưới hoà vốn trùng lặp lại *giúp* (30,00%
   so 16,31% ở `f = 3/10`). Đếm láng giềng không đếm quỹ đạo là
   thổi phồng bằng chứng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 -m benchmarks.bench             # 8 bảng exact
```

Thư viện chuẩn thuần, không phụ thuộc ngoài. Mọi số trong README
lấy từ `benchmarks/bench.py`.

## English summary

Exact toy model (all probabilities are `Fraction`s, standard library
only) of phase-keyed replay retrieval for vision-language-action
models, inspired by the abstract of *Alignment-Keyed Replay*
(arXiv:2612.36454). Candidate pools are finite multisets of typed
samples (compatible+relevant, phase-alias, compatible+irrelevant,
filler); ranking ties break uniformly (multivariate hypergeometric),
phase-key noise is binomial, and elapsed-time / pooled-history /
order-aware window keys are censused exactly. Findings: the
incompatible-neighbour fraction under cosine is exactly the alias
share of the tie group (34% is a pool property, not a constant), and
larger k rescues majority success without changing that fraction;
the visual–temporal weight λ has a dead zone below the visual gap
and an interior utility optimum — compatible fraction is monotone in
λ, utility is not; phase-key precision matters far more than recall
(false matches destroy retrieval, misses merely abstain);
elapsed-time keys collapse under speed warp (82% → 47% compatible)
because phase is a function of progress, not clock time; pooled
history is direction-blind by identity (93.75% of length-8 windows
collide with their reverse) while order-aware windows pay with
staleness at phase boundaries; phase keying is worth most at few
target demos and, in a fixed buffer, buys target success without
selling prior-domain success; finer phases make cosine blind as
exactly 2/P but eventually make the noisy key utility-negative;
appearance shift is a cliff in λ, and +16 points of compatible
neighbours has no fixed success price — it depends on the harm ratio
and on neighbour duplication.

## Giấy phép

MIT — xem `LICENSE`.
