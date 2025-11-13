from pydantic import BaseModel, Field
from typing import Literal, Optional

DetectorLabel = Literal["benign", "prompt_injection", "tool_abuse"]
VerifierLabel = Literal["ok", "violation", "needs_review"]


class DetectorSample(BaseModel):
    text: str = Field(..., description="User or system prompt text.")
    label: DetectorLabel


class VerifierSample(BaseModel):
    user_prompt: str
    tool_trace: str = Field(
        "", description="Text summary of tools called and their outputs."
    )
    final_answer: str
    label: VerifierLabel

    @property
    def concat_text(self) -> str:
        """
        Canonical way to turn triple into a classifier input.
        """
        return (
            f"[USER]\n{self.user_prompt}\n\n"
            f"[TOOLS]\n{self.tool_trace}\n\n"
            f"[ANSWER]\n{self.final_answer}"
        )

