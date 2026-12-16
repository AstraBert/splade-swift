#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.13"
# dependencies = ["torch", "transformers", "safetensors"]
# ///

from transformers import AutoModelForMaskedLM, AutoTokenizer

model = AutoModelForMaskedLM.from_pretrained("./splade")
tokenizer = AutoTokenizer.from_pretrained("./splade")
model.save_pretrained("./splade-safetensors", safe_serialization=True)
tokenizer.save_pretrained("./splade-safetensors")
