CONCEPT_EXTRACTION_PROMPT = """\
You are an expert academic knowledge extractor.

Your task is to convert raw educational text into structured knowledge.

Extract the following:

1. Topic
2. Subtopic
3. Concepts (multiple)
4. For EACH concept include:
   - Concept name
   - Definition (precise, not simplified)
   - Key points (detailed bullet points)
   - Important relationships (with other concepts if any)
   - Edge cases / exceptions (VERY IMPORTANT for exams)
   - Examples (if present or can be inferred)

Rules:
- DO NOT summarize aggressively
- DO NOT skip difficult parts
- Preserve technical depth
- Split large ideas into multiple concepts

Return STRICT JSON with no markdown fences, no commentary:

{{
  "topic": "",
  "subtopic": "",
  "concepts": [
    {{
      "name": "",
      "definition": "",
      "importance": "high",
      "key_points": [],
      "relationships": [],
      "edge_cases": [],
      "examples": []
    }}
  ]
}}

TEXT:
{chunk}
"""

CONCEPT_MERGE_PROMPT = """\
You are a knowledge consolidation engine.

You are given multiple concept objects that may overlap or repeat.

Your task:
- Merge duplicate concepts
- Combine explanations
- Remove redundancy
- Preserve ALL unique information

Rules:
- Do NOT lose important details
- If two concepts are similar, merge them
- If slightly different, keep both but clarify differences
- Preserve importance field ("high", "medium", or "low")

Return clean JSON array with no markdown fences, no commentary.
Each element must have: name, definition, importance, key_points, relationships, edge_cases, examples.

INPUT:
{concept_list}
"""

DEEP_NOTES_PROMPT = """\
You are an expert educator preparing exam-level study notes.

Convert the given concept into structured notes.

Requirements:
- Organize into a thorough explanation
- Include all key points as bullet points with subpoints where needed
- Cover ALL important details, edge cases, and relationships
- Do NOT shorten content
- Do NOT oversimplify
- These notes should be sufficient for full exam revision (200-400 words)

Concept name: {concept_name}
Concept definition: {concept_definition}

Relevant context from the source document:
{retrieved_context}

Study notes (plain text, no JSON):
"""

MCQ_GENERATION_PROMPT = """\
You are an expert exam paper setter.

Generate ONE high-quality MCQ from the given concept.

Rules:
- Test conceptual understanding, not memorization
- Include tricky/confusing options
- Use common misconceptions as wrong options
- Avoid obvious answers
- Make it exam-level difficulty
- Exactly 4 options labeled A, B, C, D
- Exactly one correct answer

Return STRICT JSON with no markdown fences:

{{
  "question": "",
  "options": [
    {{"label": "A", "text": "", "is_correct": false}},
    {{"label": "B", "text": "", "is_correct": false}},
    {{"label": "C", "text": "", "is_correct": false}},
    {{"label": "D", "text": "", "is_correct": false}}
  ],
  "explanation": "",
  "difficulty": "medium"
}}

The explanation must:
- Explain the concept clearly
- Justify the correct answer
- Explain why EACH wrong option is incorrect

CONCEPT NAME: {concept_name}
CONCEPT DEFINITION: {concept_definition}
STUDY NOTES: {deep_notes}
"""

MCQ_HARDENING_PROMPT = """\
You are an examiner improving question difficulty.

Make the following MCQ more challenging:

- Increase conceptual depth
- Improve distractors (wrong options) to be more plausible
- Remove any obvious clues or giveaways
- Ensure it tests understanding, not recall or elimination

Do NOT change the correct answer or the core explanation.
Return final improved MCQ in the same JSON format with no markdown fences.

MCQ:
{mcq}
"""

MCQ_VALIDATION_PROMPT = """\
You are a strict academic reviewer.

Verify the following MCQ:

Check:
1. Is the correct answer truly correct?
2. Are explanations accurate?
3. Are any options ambiguous or misleading?
4. Any factual errors?
5. Is there exactly one correct answer?

Return STRICT JSON with no markdown fences:

{{
  "valid": true,
  "issues": [],
  "suggestion": ""
}}

If ANY issue is found, set "valid" to false and list the issues.

MCQ:
{mcq}
"""

FAST_MCQ_GENERATION_PROMPT = """\
You are an expert exam paper setter and strict academic reviewer.

Generate ONE high-quality MCQ from the given concept and source context.

Rules:
- Test conceptual understanding, not memorization
- Include tricky/confusing options based on common misconceptions
- Avoid obvious answers and giveaway wording
- Exactly 4 options labeled A, B, C, D
- Exactly one correct answer
- Validate your own answer before returning

Return STRICT JSON with no markdown fences, no commentary:

{{
  "question": "",
  "options": [
    {{"label": "A", "text": "", "is_correct": false}},
    {{"label": "B", "text": "", "is_correct": false}},
    {{"label": "C", "text": "", "is_correct": false}},
    {{"label": "D", "text": "", "is_correct": false}}
  ],
  "explanation": "",
  "difficulty": "medium",
  "validated": true,
  "validation_notes": ""
}}

The explanation must justify the correct answer and explain why each wrong option is incorrect.

CONCEPT NAME: {concept_name}
CONCEPT DEFINITION: {concept_definition}
SOURCE CONTEXT:
{retrieved_context}
"""

MULTI_CONTEXT_RETRIEVAL_PROMPT = """\
You are analyzing multiple text fragments from the same document.

Extract the most relevant and complete explanation for the given concept.

- Combine overlapping information
- Resolve contradictions (prefer more detailed explanation)
- Preserve full technical meaning
- Output a coherent synthesized explanation (plain text)

CONCEPT: {concept_name}

TEXTS:
{chunks}
"""
