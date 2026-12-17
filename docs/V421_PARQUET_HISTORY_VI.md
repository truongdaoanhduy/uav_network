# Đọc lịch sử Parquet có cột đổi kiểu giữa các shard

Mỗi shard giữ cột phân tích có kiểu tự nhiên. Một cột có thể là số ở shard
trước và chuỗi ở shard sau; Arrow không thể luôn ghép trực tiếp mọi schema.
Không ép chuỗi giống số thành số hoặc làm tròn số nguyên lớn để né lỗi.

Reader phân tích `iter_parquet_json_records` đọc riêng cột cố định
`__raw_json_v421` theo batch, giữ thứ tự tệp do caller cung cấp. Kết quả là
các JSON object gốc: kiểu giá trị, list, null, nested object và khóa có dấu
chấm đều giữ nguyên. Reader không ghép các cột scalar khác nhau về kiểu.

```python
import json
from pathlib import Path
from baselines_clean.parquet_view_v421 import iter_parquet_json_records

folder = Path('/path/run/training_diagnostics.jsonl.shards')
index = json.loads((folder / 'index.json').read_text())
files = [folder / entry['parquet_file'] for entry in index['shards']]
for record in iter_parquet_json_records(files, batch_size=4096):
    print(record)
```

Dùng index do archiver của mình tạo; khi đọc archive bên ngoài cần xác minh
manifest và checksum trước. Reader này không thay công cụ restore HF hoặc
kiểm tra tính toàn vẹn. Các shard cũ không giữ canonical JSON bị từ chối rõ
ràng; không dựng dữ liệu đã mất từ các cột flatten. HF chỉ lưu Zstd/index/
manifest, còn Parquet là view phân tích cục bộ tùy chọn.

Kiểm thử dùng shard thật số/chuỗi/số nguyên 2^80, batch một dòng, list và
khóa lồng nhau. Cách gọi Arrow trực tiếp vẫn có giới hạn schema của nó;
không tuyên bố thay đổi hành vi thư viện bên ngoài.
