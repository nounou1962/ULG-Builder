"""
ULG Builder
OpenAI Provider
Compatible OpenAI SDK >= 2.x
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


class OpenAIProvider:

    def __init__(self, config):

        load_dotenv()

        self.client = OpenAI()

        self.model = config["model"]
        self.temperature = config.get("temperature", 0.2)

        prompt_file = Path("prompts/ulg_prompt.txt")

        if prompt_file.exists():
            self.system_prompt = prompt_file.read_text(encoding="utf-8")
        else:
            self.system_prompt = ""

    def generate(self, batch):

        prompt = self._build_prompt(batch)

        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        text = response.output_text.strip()

        return json.loads(text)

    def _build_prompt(self, batch):

        return (
            "Complète les fiches lexicales suivantes.\n\n"
            "Retourne UNIQUEMENT un tableau JSON valide.\n\n"
            + json.dumps(batch, ensure_ascii=False, indent=2)
        )
