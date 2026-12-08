"""Smoke test: Milvus Lite gRPC server with two dense vector fields + BM25 text field."""

import sys
import time

import numpy as np
from pymilvus import DataType, Function, FunctionType, MilvusClient

uri = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:19531"
c = MilvusClient(uri=uri)
name = "smoke"
if c.has_collection(name):
    c.drop_collection(name)
s = c.create_schema(auto_id=False, enable_dynamic_field=False)
s.add_field("id", DataType.INT64, is_primary=True)
s.add_field("case_id", DataType.VARCHAR, max_length=64)
s.add_field("full", DataType.FLOAT_VECTOR, dim=8)
s.add_field("upper", DataType.FLOAT_VECTOR, dim=8)
s.add_field("text", DataType.VARCHAR, max_length=4096, enable_analyzer=True)
s.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
s.add_function(
    Function(name="bm25", function_type=FunctionType.BM25, input_field_names=["text"], output_field_names=["sparse"])
)
ip = c.prepare_index_params()
ip.add_index("full", index_type="FLAT", metric_type="COSINE")
ip.add_index("upper", index_type="FLAT", metric_type="COSINE")
ip.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
c.create_collection(name, schema=s, index_params=ip)
rng = np.random.default_rng(0)
texts = ["man in blue shirt black jeans", "woman red saree gold bangle", "helmet rider black jacket"]
c.insert(
    name,
    [
        {"id": i, "case_id": "c1", "full": rng.normal(size=8).tolist(), "upper": rng.normal(size=8).tolist(), "text": t}
        for i, t in enumerate(texts)
    ],
)
t = time.perf_counter()
r = c.search(
    name,
    data=[rng.normal(size=8).tolist()],
    anns_field="full",
    limit=3,
    filter="case_id == 'c1'",
    output_fields=["text"],
    search_params={"metric_type": "COSINE"},
)
print("dense", [(h["id"], round(h["distance"], 3)) for h in r[0]])
r = c.search(
    name,
    data=["blue shirt"],
    anns_field="sparse",
    limit=3,
    output_fields=["text"],
    search_params={"metric_type": "BM25"},
)
print("bm25", [(h["id"], round(h["distance"], 3), h["entity"]["text"]) for h in r[0]])
c.upsert(name, [{"id": 1, "case_id": "c1", "full": [1.0] * 8, "upper": [1.0] * 8, "text": "updated blue kurta"}])
c.delete(name, ids=[2])
print("count", c.query(name, filter="id >= 0", output_fields=["count(*)"]))
print(f"ok {time.perf_counter() - t:.3f}s")
