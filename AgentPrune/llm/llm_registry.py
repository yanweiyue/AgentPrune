from typing import Optional
from class_registry import ClassRegistry

from AgentPrune.llm.llm import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from AgentPrune.llm.localhfchat import LocalHFChat
from sentence_transformers import SentenceTransformer

class LLMRegistry:
    registry = ClassRegistry()
    _model_cache = {}

    @classmethod
    def register(cls, *args, **kwargs):
        return cls.registry.register(*args, **kwargs)
    
    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, model_name: Optional[str] = None) -> LLM:
        if model_name is None or model_name=="":
            model_name = "gpt-4o"

        if model_name == 'mock':
            model = cls.registry.get(model_name)
        elif '/' not in model_name: # any version of GPTChat like "gpt-4o"
            return cls.registry.get('GPTChat', model_name)
        
        # ---- Local HF models ----
        if model_name not in cls._model_cache:
            print(f"[LLMRegistry] loading HF backbone once: {model_name}")

            repo, device_id = model_name.split(':')
            device = f"cuda:{device_id}"

            model = AutoModelForCausalLM.from_pretrained(
                repo,
                device_map=device,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            )
            tokenizer = AutoTokenizer.from_pretrained(repo)

            sentence_model = SentenceTransformer('all-mpnet-base-v2', device=device)

            cls._model_cache[model_name] = (model, tokenizer, sentence_model, device)

        model, tokenizer, sentence_model, device = cls._model_cache[model_name]
        return LocalHFChat(model, tokenizer, sentence_model, device)