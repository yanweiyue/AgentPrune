from typing import Union, List, Literal, Any, Dict
from abc import ABC
from datasets import load_dataset
import numpy as np

class MMLUDataset(ABC):
    SPLIT_SIZES = {
        "dev": 500,
        "val": 300,
        "test": 200,
    }

    def __init__(
        self,
        split: Union[Literal["dev"], Literal["val"], Literal["test"]],
        seed: int = 42,
    ) -> None:

        assert split in self.SPLIT_SIZES, f"Invalid split: {split}"
        self._split = split

        # ---- Load full test set from HF ----
        full_ds = load_dataset(
            "TIGER-Lab/MMLU-Pro",
            split="test"
        )

        # ---- Global shuffle + subsample 1000 ----
        full_ds = (
            full_ds
            .shuffle(seed=seed)
            .select(range(1000))
        )

        # ---- Deterministic split ----
        dev_end = 500
        val_end = 500 + 300

        if split == "dev":
            self._dataset = full_ds.select(range(0, dev_end))
        elif split == "val":
            self._dataset = full_ds.select(range(dev_end, val_end))
        else:  # test
            self._dataset = full_ds.select(range(val_end, val_end + 200))

        print(
            f"MMLU-Pro split={split}, "
            f"num_samples={len(self._dataset)}"
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @staticmethod
    def get_domain() -> str:
        return "mmlu_pro"

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._dataset[index]

    # ------------------------------------------------------------------
    # Formatting (matches original MMLUDataset)
    # ------------------------------------------------------------------

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, Any]:
        options_list = record["options"]

        options_str = ""
        for j, opt in enumerate(options_list):
            label = chr(ord("A") + j)
            options_str += f"\nOption {label}: {opt}"

        demo_question = (
            f"{record['question']}"
            f"{options_str}\n"
        )

        return {"task": demo_question}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        idx = record["answer_index"]
        return chr(ord("A") + idx)

    def postprocess_answer(self, answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            answer = answer[0] if len(answer) > 0 else ""

        if not isinstance(answer, str):
            raise Exception("Expected string")

        answer = answer.strip()

        # handle "answer is X"
        pos = answer.lower().find("answer is")
        if pos != -1:
            answer = answer[pos + len("answer is"):].strip()

        # return first valid option letter
        for ch in answer:
            if ch.upper() >= "A" and ch.upper() <= "Z":
                return ch.upper()

        return answer[:1].upper()
