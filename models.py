from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class EditOperation(BaseModel):
    page: int = Field(ge=1)
    operation: Literal["replace_text", "change_font_size"]
    # replace_text: the text to find (matched on whole words, may span lines).
    # change_font_size: omit to resize ALL body text on the page.
    target_text: Optional[str] = None
    replacement_text: Optional[str] = None
    font_size_delta: Optional[float] = Field(default=None, ge=-3, le=6)

    @model_validator(mode="after")
    def check(self):
        if self.operation == "replace_text":
            if not self.target_text or self.replacement_text is None:
                raise ValueError("replace_text needs target_text and replacement_text")
        elif self.font_size_delta is None:
            raise ValueError("change_font_size needs font_size_delta")
        return self


class EditPlan(BaseModel):
    operations: list[EditOperation]
