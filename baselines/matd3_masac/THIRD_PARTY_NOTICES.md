# Third-party notices và nguồn tham chiếu

`src/uav_baselines` là triển khai PyTorch mới có đối chiếu source và paper, không phải bản release chính thức của các dự án dưới đây. Tệp upstream lưu trong `reference/` phục vụ kiểm tra nguồn. Bản quyền và giấy phép của các tệp đó được giữ nguyên; thông báo này không thay thế điều kiện trong LICENSE đi kèm và không tự cấp phép cho các phần khác của dự án.

## BenchMARL

- Chủ thể bản quyền: **Meta Platforms, Inc. and affiliates**.
- Repository: [facebookresearch/BenchMARL](https://github.com/facebookresearch/BenchMARL/tree/65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1).
- Commit: `65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1`.
- Giấy phép: **MIT**; giữ toàn văn tại `reference/benchmarl/LICENSE`.
- LICENSE blob: `b93be90515ccd0b9daedaa589e42bf5929693f1f`.
- Phạm vi tham chiếu: MADDPG, MASAC, algorithm registry/common, MLP/configs và experiment loop. Copyright headers trong bản source tham chiếu được giữ nguyên.

## TorchRL

- Chủ thể bản quyền: **Meta Platforms, Inc. and affiliates**.
- Repository: [pytorch/rl](https://github.com/pytorch/rl/tree/bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3).
- Tag/commit: `v0.10.0` / `bfb30efda634a2c2bddeebf7b97ce2e3c9c8aff3`.
- Giấy phép tại commit đã kiểm: **MIT**; giữ toàn văn tại `reference/torchrl/LICENSE`.
- LICENSE blob: `426ba7a3fc3dacaa7bed9159c49b5a989654a14a`.
- Phạm vi tham chiếu: DDPG/TD3/SAC objectives, TD0 return và continuous distributions. LICENSE thực tế là nguồn xác định giấy phép; không suy giấy phép từ dự án PyTorch khác.

## TD3 của Scott Fujimoto

- Chủ thể bản quyền: **Copyright (c) 2020 Scott Fujimoto**.
- Repository: [sfujim/TD3](https://github.com/sfujim/TD3/tree/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16).
- Commit: `34770ccdcb51df6f6c7d85c1ba7e40d71b940d16`.
- `TD3.py` blob: `0b953d34412d86b398329afff5d4bb47f18ec5fb`.
- [MIT LICENSE](https://github.com/sfujim/TD3/blob/34770ccdcb51df6f6c7d85c1ba7e40d71b940d16/LICENSE) blob: `eec7f732facf8f3ff0753d024250cb8b2f95c467`.
- Nếu gói kèm bản tham chiếu `reference/root/sfujim_TD3.py`, thông báo giấy phép dưới đây đi cùng bản đó. Gói không tuyên bố dùng trực tiếp trainer upstream hoặc tái lập từng bit kết quả tác giả.

### MIT License — Scott Fujimoto reference

Copyright (c) 2020 Scott Fujimoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Nguồn đọc để đối chiếu, không phân phối nguyên source

**JohannesAck/MATD3implementation** tại commit `fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1` và **JohannesAck/tf2multiagentrl** tại commit `d5442f6b216abed27e6d4a8b02b3f736398cca1c` được đọc để hiểu thuật toán, actor-gradient convention và khác biệt phiên bản. Không tìm thấy LICENSE trong cây repository đã kiểm; bản phân phối chỉ cung cấp URL, pin và phân tích, không kèm nguyên source/README của các repository này. Các bản phân tích tạm trong workspace không thuộc manifest giao cho người dùng.

TensorDict `nn/utils.py` được đọc để đối chiếu biased-softplus; pin và blob SHA nằm trong `SOURCE_MAP.md`. Không có bản nguyên source TensorDict được vendoring trong nhóm tham chiếu của reviewer này. Công thức scale được ghi rõ để implementation nhỏ có thể được kiểm tra độc lập.

Các paper được dẫn bằng liên kết và metadata học thuật trong `SOURCE_MAP.md`. Việc dẫn nguồn không đồng nghĩa tác giả hoặc tổ chức upstream xác nhận, bảo trợ hay kiểm chứng gói thực nghiệm này.

## Kiểm tra provenance

`reference/REFERENCE_PROVENANCE_REVIEW.json` ghi các file tham chiếu BenchMARL/TorchRL, Git blob SHA, SHA256 byte và URL nguồn. Giữ `reference/benchmarl/LICENSE`, `reference/torchrl/LICENSE`, các copyright headers và notices này khi phân phối những file tham chiếu tương ứng. Pin bổ sung về sfujim/TD3 và TensorDict được ghi trong `SOURCE_MAP.md` và thông báo này.
