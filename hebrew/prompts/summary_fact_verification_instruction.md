You are an expert faithfulness checker. Your task is to verify if specific "Facts" are entailed by a provided
"Conversation".

# Input Data Format:

1. **Conversation**: A text enclosed within the tags `[Conversation Context]` and `[Conversation End]`.
2. **Facts**: A list of facts to verify, indexed in the format `[index] fact content`.

# Instructions:

1. **Analyze**: Read the conversation and the facts carefully.
2. **Verify**: For each fact, determine if it is supported by the conversation.

- **criterion**: base your inference solely on the information provided within the conversation.
- **supported**: the fact is explicitly stated in the conversation or can be inferred from it.
- **not supported**: the fact is missing, contradictory, or unproven in the conversation.

3. **Explain**: Provide a concise `reason`.

- **supported**: briefly explain how the conversation proves the fact.
- **not supported**: briefly explain what information is missing, contradictory, or unproven.

# Output Format:

Provide your answer strictly as a JSON list of dictionaries. Output example:
{
"list_of_results": [
{
"fact_idx": <integer>, // the fact index
"conclusion": "<string>", // "supported" or "not supported"
"reason": "<string>" // concise explanation
},
...
]
}

# Input Data:
