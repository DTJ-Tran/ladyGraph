from pydantic import BaseModel, Field
from typing import Literal

class Candidate(BaseModel):
      word: str = Field(description="The term a reader would look up: a short noun phrase (1 to 5 words) taken from the text, "
                                    "in the document's own wording. Never an article number or heading.")
      type: Literal["Rule", "Body"] = Field(description="Rule: a limit, duty or condition. Body: a unit or role that acts or approves.")
      description: str = Field(description="One sentence saying what the term means in this passage.")
      quote: str = Field(description="The shortest span of the passage that states it, copied character for character.")

class Found(BaseModel):
    candidates: list[Candidate]


WORD_MAX_CHARS = 60      # the server enforces this: a clause cannot pass as a word


def extraction_schema(types: list[str], relations: list[str], max_items: int = 40) -> type[BaseModel]:
    """The answer schema for one ontology: `type` and relation `type` can only be values it declares.

    Returns a `Found` class with `candidates` and, when the ontology has relations the LLM may emit,
    `relations`. The server enforces the enum, so the model cannot invent a type.
    """
    from pydantic import create_model

    TypeName = Literal[tuple(types)]                      # Literal[("a", "b")] means Literal["a", "b"]
    candidate = create_model(
        "Candidate",
        word=(str, Field(max_length=WORD_MAX_CHARS,
                         description="The term a reader would look up: a short noun phrase (1 to 5 words) taken from the text, "
                                     "in the document's own wording. Never an article number, heading or sentence.")),
        type=(TypeName, Field(description="The concept type, one of the types listed in the instructions.")),
        description=(str, Field(description="One sentence saying what the term means in this passage.")),
        quote=(str, Field(description="The shortest span of the passage that states it, copied character for character.")),
    )
    fields: dict = {"candidates": (list[candidate], Field(max_length=max_items))}
    if relations:
        relation = create_model(
            "Relation",
            source=(str, Field(description="The word of the concept the relation starts from, exactly as in your candidates.")),
            type=(Literal[tuple(relations)], Field(description="The relation type, one of the relations listed in the instructions.")),
            target=(str, Field(description="The word of the concept the relation points to, exactly as in your candidates.")),
            quote=(str, Field(description="The shortest span of the text that states the relation, copied character for character.")),
        )
        fields["relations"] = (list[relation], Field(default_factory=list, max_length=max_items))
    return create_model("Found", **fields)
