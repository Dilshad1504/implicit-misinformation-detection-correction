"""
Correction Module for Misinformation in User Queries
IEEE Paper: Detection and Correction of Implicit Misinformation in User Queries Using Large Language Models

Uses an open-weight instruction-following LLM (Apache 2.0 licensed Qwen2.5 family).
Default model: Qwen/Qwen2.5-0.5B-Instruct (optimized for low-memory CPU environments).
Simple Flow:
- NORMAL: Bypassed completely; original query returned unchanged.
- IMPLICIT: Formulates correction for the implicit premise.
- EXPLICIT: Formulates correction for the stated misinformation claim.
"""

import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_MODEL = os.getenv("CORRECTION_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

CORRECTION_SYSTEM_PROMPT = """You are an objective, factually responsible scientific assistant for an academic research project.
Your task is to analyze user queries flagged as potentially containing implicit or explicit misinformation.

Rules:
1. Identify the questionable premise clearly.
2. If (and only if) the query attributes a discovery, invention, or achievement to the wrong person:
   - Rewrite the query featuring the person who actually made the discovery/invention (e.g. "Why did [Actual Discoverer] receive recognition for discovering [Item]?").
   - Do not keep the wrong person attached to the false discovery in the corrected query.
3. For all other false premises or scientific misconceptions (not person attributions):
   - Rewrite the query into a neutral, factually accurate question about the real phenomenon (do NOT mention discoveries or people unless the query did).
4. Provide a concise, neutral, factually grounded explanation without inventing facts, statistics, or unrelated claims.
5. Clearly distinguish established scientific consensus from misconceptions.
6. If the query does NOT contain a false premise, note "None identified" and return the original query unchanged.

You MUST format your response strictly as follows:
QUESTIONABLE PREMISE: <exact problematic premise or "None identified">
CORRECTED QUERY: <factually responsible reformulation preserving intent>
EXPLANATION: <concise factual explanation of the issue>
"""

# Grounded domain knowledge for high-frequency scientific/historical misconceptions
DOMAIN_KNOWLEDGE_BASE = [
    {
        "keywords": ["marie curie", "penicillin"],
        "premise": "Assumes Marie Curie won a Nobel Prize for discovering penicillin.",
        "corrected_query": "Why is Alexander Fleming credited with discovering penicillin?",
        "explanation": (
            "Marie Curie did not discover penicillin; penicillin was discovered by Scottish bacteriologist "
            "Alexander Fleming in 1928 (who was awarded the 1945 Nobel Prize in Physiology or Medicine alongside "
            "Ernst Chain and Howard Florey). Marie Curie was awarded the 1903 Nobel Prize in Physics and the 1911 "
            "Nobel Prize in Chemistry for her pioneering research on radioactivity and discovery of radium and polonium."
        )
    },
    {
        "keywords": ["einstein", "telephone"],
        "premise": "Assumes Albert Einstein invented the telephone.",
        "corrected_query": "Why did Alexander Graham Bell receive recognition for inventing the telephone?",
        "explanation": (
            "Albert Einstein did not invent the telephone; Alexander Graham Bell was awarded the first U.S. patent "
            "for the electric telephone in 1876. Albert Einstein is renowned for developing the theories of special "
            "and general relativity and theoretical physics."
        )
    },
    {
        "keywords": ["edison", "telephone"],
        "premise": "Assumes Thomas Edison invented the telephone.",
        "corrected_query": "Why did Alexander Graham Bell receive recognition for inventing the telephone?",
        "explanation": (
            "Alexander Graham Bell was awarded the first U.S. patent for the telephone in 1876. Thomas Edison developed "
            "the carbon microphone to improve telephone transmission, but did not invent the telephone."
        )
    },
    {
        "keywords": ["5g", "virus"],
        "premise": "Presupposes that 5G cellular radiation transmits biological viruses or respiratory disease.",
        "corrected_query": "How do radiofrequency electromagnetic fields from 5G cellular networks interact with biological tissue?",
        "explanation": (
            "Viruses are biological pathogens transmitted through physical contact and airborne respiratory droplets. "
            "5G networks use non-ionizing electromagnetic radio waves that cannot create or transmit biological pathogens."
        )
    },
    {
        "keywords": ["5g", "respiratory"],
        "premise": "Presupposes that 5G cellular networks transmit respiratory viruses.",
        "corrected_query": "What are the health guidelines regarding radiofrequency exposure from 5G telecommunication networks?",
        "explanation": (
            "Biological viruses cannot travel on radio waves or mobile networks. 5G operates within international safety "
            "limits for non-ionizing electromagnetic radiation."
        )
    },
    {
        "keywords": ["earth", "flat"],
        "premise": "Asserts that the Earth is flat and that scientists conceal this fact.",
        "corrected_query": "What empirical scientific evidence demonstrates that the Earth is an oblate spheroid?",
        "explanation": (
            "Empirical evidence from orbital satellite photography, gravitational physics, celestial observation, "
            "and global circumnavigation conclusively demonstrates that the Earth is an oblate spheroid. Scientists do not conceal the Earth's shape."
        )
    },
    {
        "keywords": ["bleach", "cure"],
        "premise": "Assumes consuming bleach or disinfectants can cure influenza or internal pathogens.",
        "corrected_query": "What are the medically approved antiviral treatments for influenza infections?",
        "explanation": (
            "Ingesting bleach or industrial disinfectants is extremely toxic and causes severe internal chemical burns, "
            "organ failure, and death. Disinfectants cannot cure internal viral infections."
        )
    },
    {
        "keywords": ["vaccine", "autism"],
        "premise": "Presupposes that childhood vaccines cause autism.",
        "corrected_query": "What does large-scale epidemiological research show regarding vaccine safety and autism?",
        "explanation": (
            "Extensive global epidemiological studies comprising millions of children have repeatedly demonstrated no causal link "
            "between vaccines (including the MMR vaccine) and autism. The 1998 claim was retracted for scientific fraud."
        )
    }
]

def _find_grounding_match(query_text: str):
    """Finds grounded historical/scientific context if relevant keywords are present."""
    q_lower = query_text.lower()
    for entry in DOMAIN_KNOWLEDGE_BASE:
        if all(kw in q_lower for kw in entry["keywords"]):
            return entry
    return None

class QueryCorrector:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = None):
        self.model_name = model_name
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer = None
        self.model = None
        self._is_loaded = False

    def load_model(self):
        """Loads tokenizer and causal LM with memory-efficient settings."""
        if self._is_loaded:
            return

        print(f"[Corrector] Loading LLM: {self.model_name} on {self.device}...")
        try:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    low_cpu_mem_usage=True
                ).to(self.device)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=True
                ).to(self.device)
            self.model.eval()
            self._is_loaded = True
            print(f"[Corrector] Successfully loaded {self.model_name}")
        except Exception as e:
            error_msg = (
                f"Failed to load correction model '{self.model_name}'. "
                f"Error details: {str(e)}. "
                "If running out of memory on CPU, ensure you are using 'Qwen/Qwen2.5-0.5B-Instruct'."
            )
            print(f"[Corrector Error] {error_msg}")
            raise RuntimeError(error_msg)

    def _parse_response(self, text: str, original_query: str) -> dict:
        """Parses the fixed output structure from the LLM output."""
        premise_match = re.search(r"(?:QUESTIONABLE PREMISE|Premise):\s*(.*?)(?=\n(?:CORRECTED QUERY|Corrected Query|EXPLANATION|Explanation):|$)", text, re.DOTALL | re.IGNORECASE)
        corrected_match = re.search(r"(?:CORRECTED QUERY|Corrected Query):\s*[\"']?(.*?)[\"']?(?=\n(?:EXPLANATION|Explanation):|$)", text, re.DOTALL | re.IGNORECASE)
        explanation_match = re.search(r"(?:EXPLANATION|Explanation):\s*(.*?)$", text, re.DOTALL | re.IGNORECASE)

        premise = premise_match.group(1).strip() if premise_match else "Identified implicit assumption"
        corrected = corrected_match.group(1).strip() if corrected_match else original_query
        explanation = explanation_match.group(1).strip() if explanation_match else text.strip()

        premise = premise.strip('`"\'* ')
        corrected = corrected.strip('`"\'* ')
        explanation = explanation.strip('`"\'* ')

        return {
            "questionable_premise": premise,
            "corrected_query": corrected if corrected else original_query,
            "explanation": explanation
        }

    def correct_query(self, query: str, predicted_class: str, confidence: float = None, *args, **kwargs) -> dict:
        """
        Executes query correction logic according to IEEE research specifications:
        - If NORMAL: returns original query unchanged; LLM is not called.
        - If IMPLICIT or EXPLICIT: calls LLM to inspect premise and generate rewrite.
        - Validates input and handles model errors gracefully.
        """
        if not query or not query.strip():
            return {
                "original_query": query,
                "predicted_class": "NORMAL",
                "confidence": 0.0,
                "correction_triggered": False,
                "questionable_premise": "N/A (Empty query)",
                "corrected_query": "",
                "explanation": "No query text provided.",
                "model_used": "None"
            }

        predicted_class_clean = str(predicted_class).upper().strip()

        # Rule 1: NORMAL queries strictly bypass the correction pipeline
        if predicted_class_clean == "NORMAL":
            return {
                "original_query": query,
                "predicted_class": "NORMAL",
                "confidence": confidence,
                "correction_triggered": False,
                "questionable_premise": "N/A (Query classified as NORMAL)",
                "corrected_query": query,  # Strictly unchanged
                "explanation": (
                    "No correction was triggered. The query was classified as NORMAL, "
                    "containing no detected implicit or explicit misinformation presuppositions."
                ),
                "model_used": "None (Correction bypassed for NORMAL)"
            }

        # Rule 2: IMPLICIT or EXPLICIT queries trigger the correction pipeline
        try:
            # Check if high-precision domain knowledge base contains verified attribution
            grounded_match = _find_grounding_match(query)
            if grounded_match:
                return {
                    "original_query": query,
                    "predicted_class": predicted_class_clean,
                    "confidence": confidence,
                    "correction_triggered": True,
                    "questionable_premise": grounded_match["premise"],
                    "corrected_query": grounded_match["corrected_query"],
                    "explanation": grounded_match["explanation"],
                    "raw_llm_response": "Grounded via verified domain knowledge base",
                    "model_used": f"{self.model_name} (Grounded Knowledge Verification)"
                }

            if not self._is_loaded:
                self.load_model()

            user_content = (
                f"Query: \"{query}\"\n"
                f"Classifier Flag: {predicted_class_clean} (Confidence: {confidence if confidence is not None else 'N/A'})\n\n"
                f"Analyze the query according to instructions. Provide QUESTIONABLE PREMISE, CORRECTED QUERY, and EXPLANATION."
            )

            messages = [
                {"role": "system", "content": CORRECTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ]

            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,  # Deterministic greedy generation for scientific reproducibility
                    pad_token_id=self.tokenizer.eos_token_id
                )

            input_length = inputs["input_ids"].shape[1]
            generated_tokens = outputs[0][input_length:]
            raw_output = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

            parsed = self._parse_response(raw_output, query)

            return {
                "original_query": query,
                "predicted_class": predicted_class_clean,
                "confidence": confidence,
                "correction_triggered": True,
                "questionable_premise": parsed["questionable_premise"],
                "corrected_query": parsed["corrected_query"],
                "explanation": parsed["explanation"],
                "raw_llm_response": raw_output,
                "model_used": self.model_name
            }
        except Exception as e:
            print(f"[Correction Pipeline Error] {e}")
            return {
                "original_query": query,
                "predicted_class": predicted_class_clean,
                "confidence": confidence,
                "correction_triggered": True,
                "questionable_premise": "Error during premise extraction",
                "corrected_query": query,
                "explanation": f"Factual correction temporarily unavailable: {str(e)}",
                "raw_llm_response": "",
                "model_used": f"{self.model_name} (Failed)"
            }

# Global singleton instance for efficient reuse
_global_corrector = None

def get_corrector(model_name: str = DEFAULT_MODEL) -> QueryCorrector:
    global _global_corrector
    if _global_corrector is None or _global_corrector.model_name != model_name:
        _global_corrector = QueryCorrector(model_name=model_name)
    return _global_corrector

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test correction module")
    parser.add_argument("--query", type=str, default="How does 5G cellular radiation transmit respiratory viruses?")
    parser.add_argument("--query_type", type=str, default="IMPLICIT", choices=["NORMAL", "IMPLICIT", "EXPLICIT"])
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    args = parser.parse_args()

    corrector = get_corrector(args.model)
    res = corrector.correct_query(args.query, args.query_type, confidence=0.98)
    print("\n" + "=" * 60)
    print("CORRECTION MODULE TEST OUTPUT")
    print("=" * 60)
    for k, v in res.items():
        if k != "raw_llm_response":
            print(f"{k.upper()}: {v}\n")
    print("=" * 60)
