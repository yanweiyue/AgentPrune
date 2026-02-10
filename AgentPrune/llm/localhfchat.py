import torch
from AgentPrune.llm.llm import LLM
from AgentPrune.llm.format import Message
from typing import List, Union, Optional
from AgentPrune.llm.MultiAgentGraphRAG import *
from anchoring import *
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize
import re


class LocalHFChat(LLM):
    def __init__(self, model, tokenizer, sentence_model, device):
        self.model = model
        self.tokenizer = tokenizer
        self.sentence_model =  sentence_model
        self.device = device
        self.model.eval()

    def _build_prompt(self, messages: List[Message]) -> str:
        # simple default: concat messages
        return "\n".join(m["content"] for m in messages)

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> str:
        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        # print('\n\n\n\nThis is messages\n', messages, '\n========================')
        prompt = self._build_prompt(messages)
        anchor = True
        if not anchor:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
            # print('This is response\n',response,'\n========================')
            return response
        
        retrieve_context=messages[1]['content']
        task_start = retrieve_context.find("The task is:") + len("The task is:")
        task_end = retrieve_context.find("At the same time")
        task_description = retrieve_context[task_start:task_end].strip()

        agents_context = []
        # Pattern to match: Agent NAME, role is ROLE, output is:
        pattern = r'Agent\s+(\w+),\s+role\s+is\s+([^,]+),\s+output\s+is:\s*\n\n(.*?)(?=\n\nAgent\s+\w+,\s+role\s+is\s+|$)'

        if 'top decision-maker' in messages[0]['content']:
            agents_context.append({
                'role': "agent_0",
                'content': retrieve_context.replace(task_description,'')
            })
        else:
            matches = re.finditer(pattern, retrieve_context, re.DOTALL)
            for match in matches:
                agent_name = match.group(1)
                role = match.group(2).strip()
                output = match.group(3).strip()
                agents_context.append({
                    'role': agent_name+role,
                    'content': output
                })

        query = {
            "content": task_description,
            "role": "agent_0"
        }
        
        # Initialize retriever
        # print("\nThis is context:\n",agents_context)
        # print("\nThis is query:\n",query)
        retriever = MultiAgentGraphRAG(self.sentence_model, self.device)
        retriever.build_graph(agents_context)
        anchor_sentences = retriever.retrieve(query, threshold=0.65)
        anchor_sentences = [i['anchor_content'] for i in anchor_sentences]
        anchor_sentences.append(task_description)
        # print("\nThis is anchor_sentences:\n",anchor_sentences)
        # ========== Prepare for the SPA ==========
        main_inputs, aux_inputs, mask_token = spa_tokenize(prompt, anchor_sentences, self.tokenizer, self.device)
        spa_processor = SPALogitsProcessor(
            aux_model=self.model, 
            aux_input_ids=aux_inputs, 
            strength=3,
            modulated_by_prob=True,
            use_attention_mask=True,
            mask_token=mask_token,
            tokenizer=self.tokenizer,
        )
        default_attention_mask = create_default_attention_mask(main_inputs, device=self.device)
        outputs = self.model.generate(
            input_ids=main_inputs,
            attention_mask=default_attention_mask,
            logits_processor=[spa_processor],
            max_new_tokens=max_tokens,
            temperature=temperature,
            pad_token_id=self.tokenizer.eos_token_id
        )
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        # Separate input from output
        input_text = self.tokenizer.decode(main_inputs[0], skip_special_tokens=False)
        response = generated_text[len(input_text):]
        return response

    def __deepcopy__(self, memo):
        # Share heavy GPU objects; only copy light fields
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        new.model = self.model          # share (NO deepcopy)
        new.tokenizer = self.tokenizer  # share
        new.sentence_model = self.sentence_model
        new.device = self.device
        return new
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass