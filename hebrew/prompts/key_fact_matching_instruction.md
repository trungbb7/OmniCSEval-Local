You are an expert fact-checker. Your task is to verify if specific "Facts" are entailed by a provided "Summary".

# Input Data Format:

1. **Summary**: A text where each sentence is indexed in the format `[index] sentence content`.
2. **Facts**: A list of facts to verify, indexed in the format `[index] fact content`.

# Instructions:

1. **Analyze**: Read the summary and the facts carefully.
2. **Verify**: For each fact, determine if it is supported by the summary.

- **supported**: the fact is explicitly stated in the summary or can be inferred from it.
- **not supported**: the fact is missing, contradictory, or unproven in the summary.

3. **Trace**: If supported, identify the single sentence in the summary that provides the strongest evidence.

- **supported**: set `align_sentence_idx` to the index of the evidence sentence.
- **not supported**: set `align_sentence_idx` to `null`.

4. **Explain**: Provide a concise `align_reason`.

- **supported**: briefly explain how the evidence sentence proves the fact.
- **not supported**: briefly explain what information is missing, contradictory, or unproven.

# Output Format:

Provide your answer strictly as a JSON list of dictionaries. Output example:
{
"list_key_fact_matchings": [
{
"fact_idx": <integer>, // the fact index
"align_sentence_idx": <integer or null>, // the evidence sentence index, or null if not found
"align_reason": "<string>" // concise explanation of the inference or failure
},
...
]
}

# Input Data:
