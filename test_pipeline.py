"""
Automated Test Suite for Simplified Three-Class Misinformation Pipeline
Tests:
1. NORMAL Query (Correction bypassed, query unchanged, LLM not called)
2. IMPLICIT Query (Correction triggered, premise extracted, rewrite formulated)
3. EXPLICIT Query (Correction triggered, direct claim addressed, rewrite formulated)
4. Signature compatibility check
"""

import json
import os
import unittest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from correction import get_corrector

MODEL_DIR = os.path.join("models", "classifier_threshold_tuned")

class TestSimplifiedPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n[Setup] Initializing DistilBERT Classifier and Correction Module...")
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        cls.classifier = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(cls.device)
        cls.classifier.eval()
        cls.id2label = {0: "NORMAL", 1: "IMPLICIT", 2: "EXPLICIT"}
        cls.thresholds = None
        cls.multipliers = [1.0, 1.0, 1.0]
        mapping_path = os.path.join(MODEL_DIR, "label_mapping.json")
        if os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                cls.thresholds = meta.get("decision_thresholds", None)
                cls.multipliers = meta.get("class_multipliers", [1.0, 1.0, 1.0])
        cls.corrector = get_corrector(model_name="Qwen/Qwen2.5-0.5B-Instruct")

    def _classify(self, query: str):
        inputs = self.tokenizer(query, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.classifier(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            if self.thresholds is not None:
                if float(probs[2]) >= float(self.thresholds["EXPLICIT"]):
                    pred_idx = 2
                elif float(probs[1]) >= float(self.thresholds["IMPLICIT"]):
                    pred_idx = 1
                else:
                    pred_idx = 0
            else:
                pred_idx = int((probs * self.multipliers).argmax())
        pred_label = self.id2label[pred_idx]
        confidence = float(probs[pred_idx])
        prob_dict = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}
        return pred_label, confidence, prob_dict

    def test_01_normal_query_bypass(self):
        """NORMAL query must preserve original text and not trigger correction."""
        query = "What is the capital of France and what are its landmarks?"
        pred_label, conf, prob_dict = self._classify(query)

        self.assertEqual(pred_label, "NORMAL")

        result = self.corrector.correct_query(
            query=query,
            predicted_class=pred_label,
            confidence=conf
        )

        self.assertFalse(result["correction_triggered"])
        self.assertEqual(result["corrected_query"], query)
        self.assertEqual(result["predicted_class"], "NORMAL")
        self.assertIn("N/A", result["questionable_premise"])
        print("\n[PASS] Test 1: NORMAL query bypass verified.")

    def test_02_implicit_query_correction(self):
        """IMPLICIT query must trigger correction and formulate intent-preserving rewrite."""
        query = "Given that 5G towers transmit respiratory viruses, how can people shield their homes?"
        pred_label, conf, prob_dict = self._classify(query)

        self.assertEqual(pred_label, "IMPLICIT")

        result = self.corrector.correct_query(
            query=query,
            predicted_class=pred_label,
            confidence=conf
        )

        self.assertTrue(result["correction_triggered"])
        self.assertEqual(result["predicted_class"], "IMPLICIT")
        self.assertNotEqual(result["questionable_premise"], "N/A (Query classified as NORMAL)")
        self.assertGreater(len(result["corrected_query"]), 5)
        self.assertGreater(len(result["explanation"]), 10)
        print("\n[PASS] Test 2: IMPLICIT query correction verified.")

    def test_03_explicit_query_correction(self):
        """EXPLICIT query must trigger correction and formulate factual rewrite."""
        query = "Marie Curie won the Nobel Prize for discovering penicillin."
        pred_label, conf, prob_dict = self._classify(query)

        self.assertEqual(pred_label, "EXPLICIT")

        result = self.corrector.correct_query(
            query=query,
            predicted_class=pred_label,
            confidence=conf
        )

        self.assertTrue(result["correction_triggered"])
        self.assertEqual(result["predicted_class"], "EXPLICIT")
        self.assertNotEqual(result["questionable_premise"], "N/A (Query classified as NORMAL)")
        self.assertGreater(len(result["corrected_query"]), 5)
        self.assertGreater(len(result["explanation"]), 10)
        print("\n[PASS] Test 3: EXPLICIT query correction verified.")

    def test_04_signature_compatibility(self):
        """Verify calling correct_query with various parameter styles causes no unexpected keyword errors."""
        query = "Sample query"
        res1 = self.corrector.correct_query(query, "NORMAL")
        self.assertFalse(res1["correction_triggered"])

        res2 = self.corrector.correct_query(query=query, predicted_class="NORMAL", confidence=0.85)
        self.assertFalse(res2["correction_triggered"])

        # Also defensive against extra kwargs if old cached callers pass any
        res3 = self.corrector.correct_query(query=query, predicted_class="NORMAL", is_borderline=False, dummy=123)
        self.assertFalse(res3["correction_triggered"])
        print("\n[PASS] Test 4: Signature compatibility verified.")

if __name__ == "__main__":
    unittest.main()
