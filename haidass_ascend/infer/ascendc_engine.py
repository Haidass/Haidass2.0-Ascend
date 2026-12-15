from .aclgraph_engine import Engine as _AclGraphEngine
from .aclgraph_engine import chat_ids, decode_sequences, pad, sample_nucleus


class Engine(_AclGraphEngine):
    def __init__(self, path, **kwargs):
        kwargs["qkv_backend"] = "ascendc"
        kwargs["ngram_backend"] = "ascendc"
        kwargs.setdefault("attention", "eager")
        super().__init__(path, **kwargs)


__all__ = ["Engine", "chat_ids", "decode_sequences", "pad", "sample_nucleus"]
