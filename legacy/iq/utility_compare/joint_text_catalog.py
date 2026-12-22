"""Grounded normalized view of source-backed textual records for the learner."""
from __future__ import annotations
import hashlib,json
from .text_ingestion import extract_record,normalize_records


class GroundedTextCatalog:
    def __init__(self,records,schema):
        self.extractions=[extract_record(r["item_id"],r["text"],schema) for r in records]
        normalized=normalize_records(self.extractions,schema)
        self.X=normalized["matrix"];self.X_numeric=self.X
        self.n,self.d=self.X.shape;self.names=normalized["attribute_names"]
        self.attribute_names=self.names;self.item_ids=normalized["item_ids"]
        self.schema=normalized["normalization"];self.seed=0
        payload={"records":records,"schema":schema,"parser":normalized["parser_revision"]}
        self.identity_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        self.metadata={"text_track":"grounded_supported_natural_facts","source_sha256":self.identity_sha256,
            "category_assumption":normalized["category_assumption"],"missing_value_policy":normalized["missing_value_policy"]}

    def read_paragraph(self,index):
        # Context retrieval reads explicit normalized facts derived from the
        # validated extraction. Original quotes and units remain in extractions.
        return "Normalized facts derived from validated source evidence: "+"; ".join(
            f"{name}={float(value)!r}" for name,value in zip(self.names,self.X[int(index)]))

    def row_values(self,index):return self.X[int(index)].copy()

