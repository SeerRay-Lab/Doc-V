from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from transformers.utils.import_utils import is_flash_attn_2_available
import torch
from abc import ABC, abstractmethod
from typing import Dict, Type

class Retriever(ABC):

    @abstractmethod
    def encode_queries(self, queries: list):
        pass

    @abstractmethod
    def encode_images(self, images: list):
        pass

    @abstractmethod
    def compute_score(self, query_embeddings, image_embeddings):
        pass

MULTIMODAL_RETRIEVER_REGISTRY: Dict[str, Type[Retriever]] = {}

def register_retriever(name: str):
    def decorator(cls):
        MULTIMODAL_RETRIEVER_REGISTRY[name.lower()] = cls
        return cls
    return decorator

@register_retriever("colqwen")
class Colqwen_Retriever:
    def __init__(self, model_name_or_path: str, device: str = "cuda:0"):
        self.model = ColQwen2_5.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
        ).eval()
        self.processor = ColQwen2_5_Processor.from_pretrained(model_name_or_path)

    def encode_queries(self, queries: list):
        batch_queries = self.processor.process_queries(queries).to(self.model.device)

        with torch.no_grad():
            query_embeddings = self.model(**batch_queries)

        return query_embeddings

    def encode_images(self, images: list, batch_size: int = 64):

        image_embeddings = []
        batch_images = self.processor.process_images(images).to(self.model.device)

        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = {k: v[i: i+batch_size].to(self.model.device) for k, v in batch_images.items()}
                batch_emb = self.model(**batch)
                image_embeddings.append(batch_emb.cpu())

        image_embeddings = torch.cat(image_embeddings, dim=0)

        return image_embeddings

    def compute_score(self, query_embeddings, image_embeddings):
        return self.processor.score_multi_vector(query_embeddings, image_embeddings)


def build_retriever(
    model_name_or_path: str,
    device: str = "cuda:0",
    **kwargs
) -> Retriever:
    name = model_name_or_path.lower()

    for key, retriever_cls in MULTIMODAL_RETRIEVER_REGISTRY.items():
        if key in name:
            return retriever_cls(
                model_name_or_path=model_name_or_path,
                device=device,
                **kwargs
            )

    raise ValueError(
        f"Unknown retriever type for model_name_or_path: {model_name_or_path}. "
        f"Available retrievers: {list(MULTIMODAL_RETRIEVER_REGISTRY.keys())}"
    )
