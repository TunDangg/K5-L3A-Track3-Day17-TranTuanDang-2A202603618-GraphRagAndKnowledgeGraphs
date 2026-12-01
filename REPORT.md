# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Trần Tuấn Đăng · **MSSV:** 2A202603618
**Provider / model:** index (wiki + graph) dựng bằng `LLM_PROVIDER=openai` → Gemini `gemini-3.5-flash-lite` cho cả hai tầng (free tier chỉ cho 20 request/ngày với `gemini-3.5-flash`), giá 0,30 / 2,50 USD per 1M token. Lúc hỏi + benchmark (6 hệ thống và judge): `LLM_PROVIDER=claude-cli`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`; chạy bằng gói claude.ai, token là **ước lượng** (`approx_tokens`), cost quy đổi theo giá API Anthropic (Sonnet 2 / 10, Haiku 0,10 / 0,50). Cả 6 hệ thống dùng cùng generator và judge nên so sánh vẫn công bằng; chi phí index và chi phí lúc hỏi dùng hai bảng giá khác nhau (mục 7.3).

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Mọi hệ thống trong benchmark đều gọi chung `kb.llm.chat()` (thông qua `flat_rag.generate()`), dùng cùng provider, cùng model sinh câu trả lời (`MODEL_STRONG`), cùng `max_tokens` và cùng hàm chấm điểm (`benchmark.judge()`). Điểm khác biệt duy nhất giữa 6 hệ thống là phần `context` đưa vào generator.
   - Khi chạy đa luồng bằng `llm.imap()`, mỗi worker thread khởi tạo một bộ đếm `Usage` độc lập qua `threading.local()` (`reset_usage()`). Khi worker hoàn tất, khối `finally` gọi `_merge()` dưới khóa `threading.Lock()` (`_lock`) để cộng dồn `calls`, `input_tokens`, `output_tokens` và `seconds` về đối tượng `usage()` của thread cha, giúp đo chi phí từng câu chính xác mà không bị tranh chấp luồng.

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Mỗi tệp Markdown trong `data/raw/` gồm phần front-matter chứa các trường metadata: `slug`, `title`, `section`, `prev`, `next`, `links`, `symbols`, kèm phần thân `markdown`.
   - `next` và `links` được dùng ở **Part 3** (`kb/agentic_rag.py` trong `tool_follow_links()` để agent lần theo các trang liên kết lân cận) và **Part 5** (`kb/graph_build.py` trong `deterministic_layer()` để dựng cạnh `NEXT` và `LINKS_TO`).
   - `symbols` được dùng ở **Part 5** (`deterministic_layer()` để tạo node `Symbol`, cạnh `Page -MENTIONS-> Symbol`, và tách tiền tố tạo `Symbol -MEMBER_OF-> Object`).

3. **Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua?**
   - Phân bố: `single_hop` 13, `multi_hop` 4, `cross_component` 3, `aggregation` 2, `unanswerable` 2, `conflict` 1.
   - **Dự đoán trước benchmark:** Flat RAG chỉ truy xuất top-$k$ chunk một lượt duy nhất nên sẽ đạt điểm cao ở `single_hop`, nhưng dễ thua ở `multi_hop` và `cross_component` (thông tin rải trên 2–3 trang, thiếu 1 trang là mất ý), `aggregation` (top-6 chunk không bao quát hết các mục liệt kê toàn cục), và `conflict` (hai trang mâu thuẫn nhau khó cùng lọt top-$k$ hoặc dễ bị generator chọn bừa một phía).

## 1. Khám phá corpus

110 trang / 11 section (timeline-js 24, timeline-react 21, examples 13, features 12, installing 10, basics 8, best-practices 7, integrations 6, about 5, graph-nexus 3, site 1), ~444K ký tự (~111K token) · dài nhất `timeline-js-api` (41.246 ký tự), ngắn nhất `examples-teammessages` (105) · 17 cặp gần trùng (Jaccard shingle 5 từ ≥ 0,5), 16 cặp khác section, tất cả `timeline-js-*` ↔ `timeline-react-*` (cao nhất 0,98) · 266 symbol, top: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8) · `graph-nexus-api` có 37 link vào; 24 trang không có link ra.

**Nhận xét:**
Corpus có 3 đặc điểm gây khó khăn cho truy xuất mức chunk: (1) **trùng lặp chéo thư viện** với 16 cặp trang gần như y hệt giữa `timeline-js` và `timeline-react` (Jaccard tới 0,98), dễ chiếm mất slot trong top-$k$ khi hỏi về Timeline; (2) **độ dài phân hóa cực mạnh** (từ 105 ký tự đến > 41.000 ký tự ở các trang API reference), khiến cắt kích thước cố định làm loãng ngữ cảnh hoặc cắt ngang định nghĩa hàm; và (3) **thông tin phân tán kèm mâu thuẫn** (2–3 trang gold cho câu đa bước và có trang khẳng định trái ngược nhau về thư viện phụ thuộc).

## 2. Chunking, BM25, flat RAG

`fixed` 499 chunk (1.200 ký tự, overlap 200) · `heading` 808 chunk (trung vị 386 ký tự) · BM25, top-6 chunk.

| Câu hỏi | `fixed` top-6 | `heading` top-6 |
|---|---|---|
| q01 single_hop | 1/1 | 1/1 |
| q09 cross_component | 1/2 | 1/2 |
| q11 conflict | 2/3 | 3/3 |
| q14 cross_component | 2/2 | 2/2 |
| q18 multi_hop | 1/2 | 1/2 |
| q23 multi_hop | 3/3 | 3/3 |
| **23 câu có gold** | recall@6 0,92 · recall@3 0,88 | recall@6 0,93 · recall@3 0,90 |

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
- **Breadcrumb giữ ngữ cảnh cho section ngắn:** Nhiều mục con trong tài liệu rất ngắn (ví dụ mục *Dependencies* của trang `features-pdf-export` chỉ viết *"None. The PDF writer is built into Nexus..."*). Nếu đứng rời rạc, chunk này không chứa từ khóa *"PDF export"* nên BM25 bỏ sót; khi gắn tiền tố `"PDF Export > Dependencies"`, BM25 khớp trực tiếp cả tên tính năng lẫn mục con, giúp `heading` đạt **3/3** trang gold ở `q11` (so với `2/3` của `fixed`, đồng thời nâng recall@3 từ 0,88 lên 0,90).
- **Tokenizer tách `camelCase` và dấu chấm:** `tokenize("GraphNexus.webGLSupport()")` sinh ra đồng thời tên đầy đủ (`graphnexus.webglsupport`), từng thành phần (`graphnexus`, `webglsupport`) và các từ tách nhỏ (`graph`, `nexus`, `web`, `gl`, `support`). Nhờ vậy, câu hỏi viết bằng ngôn ngữ tự nhiên (*"WebGL support"*) vẫn khớp chính xác với tên hàm SDK trong tài liệu và ngược lại.

## 3. Agentic loop

Mọi câu bắt đầu bằng `search(question)`; `+n` = số mục evidence mới.

| Câu | Bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 single_hop | 1 | `answer()` | judge chọn `answer` (2 lời gọi) |
| q14 cross_component | 2 | `open_page(timeline-js-migration)` +1 → `answer()` | judge chọn `answer` (3 lời gọi) |
| q24 unanswerable | 4 | `search` +1 → `search` +3 → `search` +3 → `follow_links(installing-installing-graph-nexus)` +1 | hết `max_steps=4`, `sufficient=False` → từ chối, judge 1 (5 lời gọi) |

Trong 12 câu đã trace, 9 câu dừng ngay bước 1; q25 cũng dùng hết 4 bước. Điều kiện "kẹt" không xuất hiện với Claude; ở lần thử trước với Gemini, q24 dừng ở bước 2 vì `search` lần hai thêm +0 mục.

So với flat: flat 1,0 lời gọi / câu, ~1.126 token vào / 122 ra, 0,0035 USD/câu; agentic 2,3 lời gọi / câu, ~2.287 / 171 token, 0,0032 USD/câu; cùng accuracy 94%.

**Phân tích:**
- **Vì sao gấp đôi token nhưng cost/câu lại thấp hơn?** `judge()` chạy trên tầng `MODEL_FAST` (`claude-haiku-5-5`, giá $0,10/$0,50 per 1M token — rẻ hơn **20 lần** so với `MODEL_STRONG` `claude-sonnet-5-5` giá $2/$10). Đồng thời, `agentic` khởi đầu bằng `tool_search(..., k=4)` thay vì `k=6` như `flat`, và 9/12 câu dừng ngay bước 1 nên bước sinh câu trả lời cuối trên `MODEL_STRONG` nhận ngữ cảnh gọn hơn, bù lại chi phí các lượt `judge` rẻ tiền.
- **Hiệu quả & khi nào đáng dùng:** Trên bộ 25 câu này, `agentic` không tăng accuracy so với `flat` (cùng 94%) vì BM25 + heading chunking vốn đã đạt 93% recall@6 ngay lượt đầu. Tuy nhiên, `agentic` cung cấp tín hiệu **từ chối có kiểm soát** (`sufficient=False` ở `q24`, `q25` sau khi rà soát hết 4 bước) và đáng dùng trên các corpus lớn/nhiễu hơn mà lượt tìm đầu tiên hay bỏ sót trang hoặc khi câu hỏi diễn đạt lệch từ khóa tài liệu.

## 4. Compiled wiki

22 trang chủ đề, 16 trang near-duplicate bị gộp (`timeline-react-*` → `timeline-js-*`), 16 dòng `CONFLICT:`. Chi phí index: 22 lời gọi compile, 43.381 / 24.108 token, 0,0733 USD.

Dòng về PDF (`dependencies-security.md`): *"CONFLICT: Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security] vs The PDF writer built into Graph Nexus requires no extra dependencies, installs, imports, or script tags [graph-nexus-features-pdf-export]."* Trang gốc: `features-pdf-export` (mục *Dependencies*): *"None. The PDF writer is built into Nexus…"*; `about-security`: *"…requires importing PDFKit and optionally SVG-to-PDFKit…"*; `integrations-third-party-libraries`: *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*

- **Kết luận đối chiếu:** Đây là **mâu thuẫn có thật** được cài sẵn trong tài liệu: `features-pdf-export` khẳng định bộ xuất PDF tích hợp sẵn và không cần thư viện ngoài, trong khi **2 trang** (`about-security` và `integrations-third-party-libraries`) đều khẳng định xuất PDF bắt buộc dùng `PDFKit` (và tùy chọn `SVG-to-PDFKit`). Dòng `CONFLICT:` trong `dependencies-security.md` đối chiếu đúng 2 nguồn chính (`about-security` vs `features-pdf-export`) nhưng chưa liệt kê kèm nguồn thứ 3 (`integrations-third-party-libraries`).
- Đánh giá toàn bộ 16 dòng `CONFLICT:` trong `data/wiki/_lint.md`:
  - **6/16 dòng (37,5%) là mâu thuẫn có thật** (xoay quanh 4 điểm bất nhất giữa các trang): (1) xuất PDF không cần thư viện ngoài vs cần `PDFKit` (`dependencies-security`); (2) Leaflet đóng gói sẵn trong package vs phải tự nạp `<script>` bên ngoài (`map-mode`); (3) chế độ render mặc định là `'auto'` vs `'webgl'` (3 dòng lặp lại ở `getting-started` và `rendering-performance`); và (4) mã nguồn phân phối bị obfuscate (`about-security`) vs phát hành ES-module đọc được (`timeline-js-obfuscation-requirements`).
  - **10/16 dòng (62,5%) là false positive**, chủ yếu do model đối chiếu thông tin khác đối tượng hoặc khác mức độ chi tiết: ví dụ so cách bundle nội bộ SDK (`esbuild`) với cách bundle ứng dụng người dùng (`Webpack`/`Rollup`); so phiên bản TypeScript tối thiểu với phiên bản Node.js; so mô tả tóm tắt `GraphNexus.info()` với chữ ký hàm đầy đủ; thậm chí ở `getting-started`, model ghi dòng `CONFLICT:` cho hai câu giống hệt nhau rồi tự chú thích *"Both sources actually agree here"*.

## 5. Knowledge graph

**656 node, 2.384 cạnh** — deterministic 1.242 · derived 811 · llm 331.

| Lớp | Node | Cạnh |
|---|---|---|
| deterministic | Symbol 266, Page 110, Section 11, Object 11 | MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95 |
| llm | Option 89, Feature 63, Method 28, Value 27, Library 26, Component 11, Event 9, Mode 5 | CONFIGURED_BY 129, PART_OF 86, REQUIRES 62, DEFAULT_IS 32, ALTERNATIVE_TO 10, INCOMPATIBLE_WITH 8, REPLACED_BY 3, IGNORES 1 |
| derived | – | MENTIONED_IN 471, RELATED 340 |

Triple bị loại (339 thô, giữ 331): sai ontology **7 (2,1%)**, sai evidence **1 (0,3%)**.

- **3 triple hữu ích nhất (từ mẫu trên):**
  1. `Timeline (Component) -[PART_OF]-> Graph Nexus (Library)` (`[timeline-js-docs]`): xác định rõ quan hệ phân cấp thành phần giữa Timeline và Graph Nexus, hỗ trợ trực tiếp cho các câu `cross_component` (như `q14`).
  2. `extents (Option) -[DEFAULT_IS]-> view (Value)` (`[features-pdf-export]`): lưu trữ chính xác giá trị mặc định của tham số cấu hình SDK để trả lời nhanh các câu hỏi tham số mà không cần đọc cả đoạn văn dài.
  3. `PDF export (Feature) -[REQUIRES]-> extra dependencies (Library)` (`[installing-…-with-rollup]`): kết nối trực tiếp tính năng xuất PDF với yêu cầu thư viện ngoài từ trang cài đặt, bổ sung bằng chứng chéo trang cho câu `conflict` `q11`.
- **1 triple sai lọt qua bộ lọc, và vì sao lọt:**
  - Triple #2: `range (Event) -[REQUIRES]-> timeline.getInRangeItems (Method)` với evidence `"timeline.on('range', …) … getInRangeItems"` (`[timeline-js-graph-nexus-integration]`).
  - **Lý do sai và lý do lọt:** Trong trang tài liệu, `timeline.on('range', ...)` chỉ là đoạn code ví dụ minh họa cách lắng nghe sự kiện `range` rồi gọi `getInRangeItems()` bên trong handler — bản thân sự kiện `range` hoàn toàn **không** yêu cầu `getInRangeItems` làm điều kiện tiên quyết (`REQUIRES`). Triple này lọt lưới vì `REQUIRES` hợp lệ trong `RELATIONS` và hàm `evidence_ok()` chỉ kiểm tra mức trùng khớp từ vựng (≥ 70% từ xuất hiện trong trang) chứ không kiểm tra quan hệ logic của đoạn code trích dẫn.

## 6. GraphRAG

q11 seeds: `ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus` + 3 trang BM25. Flat top-6 có 3/3 gold.

| GraphRAG q11 | Subgraph | Trang trong subgraph (gold) | Ngữ cảnh |
|---|---|---|---|
| Có hub cut-off (40) | 138 node, 329 cạnh | 54 (3/3) | 6 trang = flat top-6 (3/3), ~2.337 token |
| Bỏ hub cut-off | 229 node, 554 cạnh | 92 (3/3) | cùng 6 trang, ~2.325 token |

- **q11: trang nào lọt vào subgraph? So với top-6 của flat:**
  - Khi có hub cut-off (40), BFS 2-hop mở rộng ra **138 node và 329 cạnh**, bao phủ **54/110 trang** (chứa đủ **3/3** trang gold). Nhờ bước xếp hạng trang kết hợp điểm BM25 và số fact chạm tới trang, `textualize()` lọc ra đúng **6 trang** giống hệt `flat` top-6 (`about-security`, `third-party-libraries`, `basics-architecture`, `graph-nexus`, `features-pdf-export`, `features-chart-export`), kèm thêm các triple quan hệ có trích dẫn (~2.337 token).
- **Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời):**
  - Khi bỏ hub cut-off, subgraph phình to thêm **+66% số node** (138 → 229 node) và **+68% số cạnh** (329 → 554 cạnh), lan qua 15 node hub và kéo **92/110 trang** (84% toàn bộ corpus) vào subgraph.
  - Tuy nhiên, ngữ cảnh cuối cùng (~2.325 token) và 6 trang được chọn cho `q11` **không thay đổi** nên chất lượng câu trả lời giữ nguyên. Lý do là bộ lọc ở `textualize()` (`MAX_FACTS = 40` xếp hạng theo `_edge_score` và `MAX_PAGES = 6` có điểm BM25 nâng đỡ) đã "cứu" kết quả bằng cách loại bỏ các nhánh hub không trùng từ khóa câu hỏi. Dù vậy, việc giữ `HUB_DEGREE = 40` vẫn rất cần thiết cho những câu hỏi không có trang seed BM25 mạnh (khi đó đồ thị mở rộng qua hub sẽ làm tràn `MAX_FACTS` bằng các cạnh tổng quát), đồng thời các seed quá chung chung như `ent:library` hay `ent:nexus` cũng làm tăng độ nhiễu của bước khởi tạo.

## 7. Benchmark

25 câu · generator = judge = `claude-sonnet-5-5` · 0 lỗi.

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 10% | 0% | 7.27 | 1.0 | 47 / 218 | 0.0023 | 0 |
| flat | 94% | 93% | 11.49 | 1.0 | 1126 / 122 | 0.0035 | 0 |
| agentic | 94% | 92% | 10.40 | 2.3 | 2287 / 171 | 0.0032 | 0 |
| wiki | 72% | 99% | 4.02 | 1.0 | 2085 / 126 | 0.0054 | 0 |
| graph | 90% | 93% | 4.09 | 1.0 | 2470 / 124 | 0.0062 | 0 |
| hybrid | 88% | 93% | 4.38 | 1.0 | 2480 / 125 | 0.0062 | 0 |

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 75% | 75% | 100% | 100% | 75% |
| conflict (n=1) | 0% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 0% | 100% | 100% | 50% | 83% | 83% |
| multi_hop (n=4) | 12% | 88% | 88% | 88% | 88% | 88% |
| single_hop (n=13) | 4% | 100% | 100% | 62% | 92% | 92% |
| unanswerable (n=2) | 75% | 100% | 100% | 100% | 100% | 100% |
| nhóm khó (n=8) | 6% | 88% | 88% | 75% | 81% | 81% |

Bootstrap 95% CI hiệu accuracy so với flat (1000 lần, ghép cặp theo câu): closed_book −84% [−94%, −72%] · agentic +0% [0, 0] · wiki −22% [−38%, −6%] · graph −4% [−12%, +4%] · hybrid −6% [−14%, +0%]. Bonus "graph thắng": nhóm khó graph/hybrid 81% < flat 88% → không đạt.

1. **Hệ thống thắng ở từng loại câu, và vì sao:**
   - **`single_hop` (n=13) & `cross_component` (n=3):** `flat` và `agentic` dẫn đầu tuyệt đối (**100%**). Với tài liệu SDK giàu tên hàm đặc thù, BM25 trên `heading_chunks` tìm trúng ngay các đoạn văn bản nguyên gốc. Ngược lại, `wiki` tụt xuống 62% và 50% (0 điểm ở `q04`, `q09`, `q15`, `q22`) vì quá trình nén thành tóm tắt chủ đề làm rơi mất các chi tiết API cụ thể; `graph` đạt 92% và 83% (0,5 điểm ở `q13`, `q14`, `q19`) do `textualize()` chỉ gắn **1 chunk đại diện mỗi trang**, bỏ lỡ đoạn văn thứ hai nằm trên cùng trang đó.
   - **`aggregation` (n=2):** `wiki` và `graph` cùng thắng ở **100%** (so với `flat` 75%, điển hình ở `q07` đạt 1,0 vs 0,5). Các trang chủ đề đã tổng hợp sẵn và đồ thị 2-hop gom được đầy đủ các mục rải rác trên nhiều trang hơn là giới hạn top-6 chunk của `flat`.
   - **`conflict` (n=1, `q11`):** Chỉ `wiki` đạt **100%** (1,0 vs 0,5 của mọi hệ thống còn lại). Nhờ bước `compile_topic` chủ động đối chiếu chéo và ghi rõ mục `CONFLICT:`, generator nêu được cả hai luồng thông tin mâu thuẫn (`features-pdf-export` vs `about-security`), trong khi `flat` và `graph` chỉ đưa các mảnh trích dẫn rời rạc nên generator chọn một phía và bị judge trừ nửa điểm.
   - **`multi_hop` (n=4) & `unanswerable` (n=2):** Các hệ thống có retrieval hòa nhau ở **88%** (cùng thiếu ý chu kỳ phát hành năm một lần ở `q18`) và **100%** (trong khi `closed_book` chỉ đạt 75% do bịa câu trả lời).

2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - **Không.** Gold-page recall chỉ đo xem *trang nguồn* có được nhắc tới hay không, chứ không phản ánh *chi tiết trả lời* có còn nguyên vẹn trong ngữ cảnh hay không.
   - Trường hợp điển hình nhất là **`wiki`**: đạt recall cao nhất toàn bảng (**99%**) vì mỗi bài viết chủ đề gắn trích dẫn `[slug]` của rất nhiều trang nguồn, nhưng accuracy lại thấp nhất trong nhóm có retrieval (**72%**). Ở các câu như `q04`, `q15`, `q22`, chi tiết API cụ thể đã bị lược bỏ trong bước tóm tắt `page_notes` (giới hạn 10 fact/trang) nên dù `slug` trang gold xuất hiện trong ngữ cảnh, generator vẫn không có dữ liệu để trả lời đúng. Tương tự, `graph` có recall ngang `flat` (93%) nhưng accuracy thấp hơn 4% vì mỗi trang được chọn chỉ kèm 1 chunk duy nhất.

3. **Điểm hoà vốn của wiki / graph (cách tính và kết quả):**

| index | chi phí index (giá Gemini) | quy đổi giá Sonnet 2/10 | cost/câu | so với flat 0,00347/câu |
|---|---|---|---|---|
| wiki | 0,0733 USD | 0,3278 USD | 0,00543 | +0,00196/câu → không hoà vốn |
| graph | 0,1033 USD | 0,5128 USD | 0,00618 | +0,00271/câu → không hoà vốn |
| hybrid | (index graph) | 0,5128 USD | 0,00621 | +0,00274/câu → không hoà vốn |

   - **Cách tính & giải thích:** Công thức điểm hòa vốn là $\text{Số câu hòa vốn} = \frac{\text{Chi phí index}}{\text{Cost/câu (flat)} - \text{Cost/câu (hệ thống)}}$. Trong thực nghiệm này, `wiki` (~2.085 token vào/câu) và `graph` (~2.470 token vào/câu) đều đẩy lượng ngữ cảnh lớn hơn gần gấp đôi vào generator đắt tiền (`MODEL_STRONG`) so với `flat` (~1.126 token vào/câu). Vì chi phí vận hành mỗi câu của `wiki` và `graph` đều **cao hơn** `flat`, mẫu số mang giá trị âm — nghĩa là cả hai hệ thống **không bao giờ hòa vốn thuần túy về chi phí token** (chỉ đáng đầu tư khi giá trị của độ chính xác trên các câu `aggregation`/`conflict` lớn hơn phần chênh lệch chi phí truy vấn).
   - **Lưu ý quy đổi:** Chi phí index ban đầu được tính theo biểu giá `gemini-3.5-flash-lite` ($0,30 / $2,50 per 1M token), còn chi phí truy vấn quy đổi theo giá Anthropic Sonnet ($2 / $10 per 1M token) với lượng token ước lượng qua `approx_tokens` (`len // 4`) của `claude-cli`.

4. **Kiểm tra tay 5 câu:** đồng ý với judge **4/5**.

| # | câu / hệ thống | judge | bạn chấm | đồng ý? |
|---|---|---|---|---|
| 1 | q18 multi_hop / flat | 0,5 | 0,5 | Có (nêu đủ future major release + ≥ 6 tháng notice, nhưng thiếu ý phát hành ~1 năm/lần) |
| 2 | q23 multi_hop / wiki | 1,0 | 0,5 | Không (trả lời rào đón sai rằng tài liệu không nhắc tới circular combos và bịa mâu thuẫn giữa 2 trang) |
| 3 | q09 cross_component / hybrid | 1,0 | 1,0 | Có (nêu đủ 3 ý: đóng combo khi sang map mode, mở lại khi về network mode, không mở được trong map mode) |
| 4 | q03 single_hop / hybrid | 1,0 | 1,0 | Có (nêu chính xác mặc định là `organic` và giải thích đây là layout `force-directed`) |
| 5 | q23 multi_hop / graph | 1,0 | 1,0 | Có (nêu đủ lý do chỉ xét top-level items và mặc định `'lens'` cho circular combos) |

   - **Thiên lệch có thể có khi judge cùng model với generator:** Khi dùng cùng `claude-sonnet-5-5` vừa sinh câu trả lời vừa chấm điểm, có hiện tượng **thiên lệch tự ưu ái / chấm lỏng tay (self-preference / leniency bias)** với chính văn phong của mình. Điển hình ở câu #2 (`q23 / wiki`), generator tự diễn giải sai thành *"tài liệu có mâu thuẫn và không nhắc tới circular combos"*, nhưng judge vẫn cho trọn `1,0` và bỏ qua phần rào đón sai này (dù theo rubric, câu trả lời đúng kèm nhận định phụ sai chỉ nên đạt `0,5`).

**Giới hạn của kết quả:**
Cỡ mẫu đánh giá còn nhỏ (**25 câu**, đặc biệt nhóm `conflict` chỉ có $n=1$ và `aggregation` có $n=2$ nên khoảng tin cậy 95% khá rộng) và mới thực hiện **1 lần chạy** duy nhất. Ngoài ra, bộ đo dùng chung một model cho cả generator và judge (`claude-sonnet-5-5`), số lượng token qua `claude-cli` chỉ là ước lượng theo số ký tự (`approx_tokens`), và chi phí index với chi phí truy vấn đang quy đổi trên hai bảng giá API khác nhau (Gemini vs Anthropic).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (dùng `heading_chunks` + BM25/hybrid retrieval)** làm kiến trúc mặc định, và chỉ bổ sung **`agentic` (với judge model rẻ)** hoặc chạy kiểm tra kiểu **`wiki` lint** định kỳ cho đội ngũ viết tài liệu vì trên số liệu thực nghiệm, `flat` đạt độ chính xác cao nhất (**94%**), chi phí mỗi câu thấp (**0,0035 USD/câu**), không tốn chi phí dựng lại index mỗi khi SDK cập nhật phiên bản, và vượt trội rõ rệt ở các câu hỏi tra cứu API/đa thành phần chiếm đa số thực tế; trong khi `graph` và `wiki` tốn chi phí index lẫn token truy vấn cao hơn (~0,0054–0,0062 USD/câu) nhưng không cải thiện độ chính xác tổng thể (72%–90%)."*
