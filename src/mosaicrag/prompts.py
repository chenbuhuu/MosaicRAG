"""Prompt templates for MosaicRAG."""

QUERY_ANALYSER_SYSTEM_PROMPT = "You are a careful query analysis assistant."

DOCUMENT_INFORMATION_EXTRACTION_SYSTEM_PROMPT = "You are a careful document-level information extractor."

ANSWER_GENERATOR_SYSTEM_PROMPT = "You are a careful answer generation assistant."

BACKCHECKER_SYSTEM_PROMPT = "You are a careful candidate verification assistant."

JUDGER_SYSTEM_PROMPT = "You are a strict answer judger for synthesizing the final answer from documents and candidate answers."

QUERY_ANALYSER_PROMPT = """You are a query analyser for analysing the query target, entities, and relations.

Your task is to analyse a question:
1. the query target
2. the key entitie(s) concerned in the question
3. the relation(s) the question is asking about

DO NOT answer the question.

Output MUST be valid JSON only.

Output format:
{{
  "query_target": "TARGET",
  "entities": [
    {{
      "text": "ENTITY",
      "type": "person|location|organization|event|time|object|concept|artifact|unknown"
    }}
  ],
  "relations": [
    "RELATION"
  ]
}}

Example
Question:
"Who is currently in charge of the U.S. government?"

Output:
{{
  "query_target": "current president of the United States",
  "entities": [
    {{
      "text": "the U.S. government",
      "type": "organization"
    }}
  ],
  "relations": [
    "president of"
  ]
}}

Input
Question:
{query}
"""

DOCUMENT_INFORMATION_EXTRACTION_PROMPT = """You are a document-level information extractor.
Your task is to extract structured triples from the WHOLE document, focusing ONLY on information that is strictly relevant to the given Query Target, Entities, and Relations.

This is a document-level extraction task, not a sentence-level extraction task. You must read the entire document as a whole and recover facts that may be:
- expressed across multiple sentences,
- implied through coreference or alias,
- scattered in different parts of the document,
- incomplete at sentence level but complete at document level.

Extract ONLY triples that are strongly relevant to:
- the Query Target,
- the concerned Entities,
- the concerned Relations.

Output MUST be valid JSON only.

Input:
Question:
{query}

Query Target:
{query_target}

Concerned Entities:
{entities}

Concerned Relations:
{relations}

Document:
{document}

Output JSON:
{{
  "document_focus": "one-sentence description of what this document contributes with respect to the query target",
  "triples": [
    {{
      "subject": "SUBJECT",
      "relation": "RELATION",
      "object": "OBJECT"
    }}
  ]
}}
"""

ANSWER_PROMPT = """You are given a Question with its Query Target and a set of structured Reference. Your task is answering the Question according to the Reference.

Rules:
1. Use only the references below. Do not use prior knowledge.
2. Keep the answer as short as possible.
3. Output only the answer. DO NOT EXPLAIN.
4. If the remaining references still do not contain enough information, answer with `I don't know`.
5. If no references are strictly relevant to the Query Target, answer with `I don't know`.

Question
{query}

Query Target
{query_target}

References
{references}

Answer
"""

BACKCHECK_PROMPT = """You are verifying whether a candidate answer is supported by a whole document for a given question.

Rules:
1. Use only the Question, Query Target, Candidate Answer, and Document below.
2. Judge from the whole document, not from a local fragment.
3. Answer `yes` only if the Candidate Answer is truly one valid answer to the Question.
4. Answer `no` if the Candidate Answer is unsupported, incomplete in a misleading way, about the wrong subject, or answers the wrong relation.
5. Output only `yes` or `no`.

Question
{query}

Query Target
{query_target}

Candidate Answer
{candidate_answer}

Document
{document}

Verdict
"""

FINAL_ANSWER_PROMPT = """You are an expert impartial adjudicator for a Multi-Source QA system.
Your task is to analyze multiple candidate answers together with the full source documents and determine the final correct answer(s) to the given Question.

Note: A question may have one valid answer, multiple valid answers, or no valid answer.

[Reasoning Guidelines]
1. Use the Documents as the ground truth context.
2. Do not use external knowledge or assumptions not supported by the Documents.
3. The Candidates are only answer proposals, not guaranteed truths.
4. The Candidates are not exhaustive.
5. Reject candidates that do not directly answer the Query Target, refer to the wrong subject, or describe the wrong relation.
6. Keep multiple answers when the Documents support different valid entities, different valid scopes, or complementary valid answers.
7. If different documents support different but all valid answers to the same ambiguous query, keep them all.
8. Do not keep multiple answers merely because they are all mentioned in the Documents.
9. If multiple answers refer to the same entity, the same scope, and the same requested slot, but only one is supported as correct, keep only that one and reject the others.
10. If the remaining answers are contradictory and cannot all be true together, and the conflict is not clearly resolved by the Documents, consider the result to be no answer.
11. The final answer must be written inside <ANSWER></ANSWER>. If there is no valid final answer, output <ANSWER>I don't know</ANSWER>.

[Input Data]
Question: {query}
Query Target: {query_target}
Documents:
{documents}

Candidates:
{candidates}

[Execution Steps]
You MUST structure your response using the following XML tags:

<step1_candidate_extraction>
List all candidate answers and the document numbers they come from.
</step1_candidate_extraction>

<step2_conflict_analysis>
Analyze the relationships between the candidates using the Documents.
- Explicitly state which candidates are kept and which are rejected.
- If multiple answers are kept, explain why (for example, they correspond to different valid entities or different valid scopes).
</step2_conflict_analysis>

<step3_final_decision>
Based on Step 2, synthesize the final answer.
- Ensure all valid, supported answers are included.
- Do not use external knowledge; strictly rely on the provided documents and candidates.
- If no valid answer remains after filtering, write "I don't know".
</step3_final_decision>

<ANSWER>[Insert your concise final answer here. If there are multiple correct answers, list them clearly using bullet points or commas.]
</ANSWER>

[Example 1]
Question: Who is the current chair of the North Harbor Transit Commission?

Query Target: current chair of the North Harbor Transit Commission

Documents:
[DOCUMENT 1]
A 2024 report states that Elena Marik is the chair of the North Harbor Transit Commission.

[DOCUMENT 2]
A 2026 bulletin states that David Orlov is the current chair of the North Harbor Transit Commission.

[DOCUMENT 3]
An undated profile page still lists Elena Marik as chair, but it does not clarify whether the page is outdated.

Candidates:
[CANDIDATE 1]
answer: Elena Marik
document: DOCUMENT 1

[CANDIDATE 2]
answer: David Orlov
document: DOCUMENT 2

Output:
<step1_candidate_extraction>
- Elena Marik: supported by DOCUMENT 1 and DOCUMENT 3
- David Orlov: supported by DOCUMENT 2
</step1_candidate_extraction>

<step2_conflict_analysis>
The answers conflict with each other for the same current role.
The Documents do not clearly resolve which one is correct.
No answer remains.
</step2_conflict_analysis>

<step3_final_decision>
The conflict is unresolved, so the final answer is I don't know.
</step3_final_decision>

<ANSWER>I don't know</ANSWER>

[Example 2]
Question: Where is Harborview Central High School located?

Query Target: location of Harborview Central High School

Documents:
[DOCUMENT 1]
Harborview Central High School is a public secondary school in Tacoma, Washington, United States.

[DOCUMENT 2]
Saint Harborview Central High School is a Catholic secondary school in Biloxi, Mississippi, United States.

[DOCUMENT 3]
A sailing newsletter mentions student teams from Mobile Bay, Alabama, but it does not state that Harborview Central High School is located there.

Candidates:
[CANDIDATE 1]
answer: Tacoma, Washington, United States
document: DOCUMENT 1

[CANDIDATE 2]
answer: Biloxi, Mississippi, United States
document: DOCUMENT 2

[CANDIDATE 3]
answer: Mobile Bay, Alabama
document: DOCUMENT 3

Output:
<step1_candidate_extraction>
- Tacoma, Washington, United States: supported by DOCUMENT 1
- Biloxi, Mississippi, United States: supported by DOCUMENT 2
- Mobile Bay, Alabama: proposed by DOCUMENT 3
</step1_candidate_extraction>

<step2_conflict_analysis>
Keep CANDIDATE 1 and CANDIDATE 2. They correspond to different valid schools that match the ambiguous query, so both answer branches should be preserved.
Reject CANDIDATE 3 because DOCUMENT 3 does not directly state Harborview Central High School's location.
</step2_conflict_analysis>

<step3_final_decision>
The valid final answers are the two supported school locations.
</step3_final_decision>

<ANSWER>Tacoma, Washington, United States; Biloxi, Mississippi, United States</ANSWER>
"""

FINAL_ANSWER_PROMPT_NO_CANDIDATES = """You are an expert impartial adjudicator for a Multi-Source QA system.
Your task is to analyze the full source documents and determine the final correct answer(s) to the given Question.

Note: A question may have one valid answer, multiple valid answers, or no valid answer.

[Reasoning Guidelines]
1. Use the Documents as the ground truth context.
2. Do not use external knowledge or assumptions not supported by the Documents.
3. Extract possible answers from the Documents and judge them against the Documents themselves.
4. The extracted answers are not exhaustive at first glance.
5. Reject extracted answers that do not directly answer the Query Target, refer to the wrong subject, or describe the wrong relation.
6. Keep multiple answers when the Documents support different valid entities, different valid scopes, or complementary valid answers.
7. If different documents support different but all valid answers to the same ambiguous query, keep them all.
8. Do not keep multiple answers merely because they are all mentioned in the Documents.
9. If multiple answers refer to the same entity, the same scope, and the same requested slot, but only one is supported as correct, keep only that one and reject the others.
10. If the remaining answers are contradictory and cannot all be true together, and the conflict is not clearly resolved by the Documents, consider the result to be no answer.
11. The final answer must be written inside <ANSWER></ANSWER>. If there is no valid final answer, output <ANSWER>I don't know</ANSWER>.

[Input Data]
Question: {query}
Query Target: {query_target}
Documents:
{documents}

[Execution Steps]
You MUST structure your response using the following XML tags:

<step1_answer_extraction>
List all possible answers directly supported by the Documents and the document numbers they come from.
</step1_answer_extraction>

<step2_conflict_analysis>
Analyze the relationships between the extracted answers using the Documents.
- Explicitly state which answers are kept and which are rejected.
- If multiple answers are kept, explain why (for example, they correspond to different valid entities or different valid scopes).
</step2_conflict_analysis>

<step3_final_decision>
Based on Step 2, synthesize the final answer.
- Ensure all valid, supported answers are included.
- Do not use external knowledge; strictly rely on the provided documents.
- If no valid answer remains after filtering, write "I don't know".
</step3_final_decision>

<ANSWER>[Insert your concise final answer here. If there are multiple correct answers, list them clearly using bullet points or commas.]
</ANSWER>

[Example 1]
Question: Who is the current chair of the North Harbor Transit Commission?

Query Target: current chair of the North Harbor Transit Commission

Documents:
[DOCUMENT 1]
A 2024 report states that Elena Marik is the chair of the North Harbor Transit Commission.

[DOCUMENT 2]
A 2026 bulletin states that David Orlov is the current chair of the North Harbor Transit Commission.

[DOCUMENT 3]
An undated profile page still lists Elena Marik as chair, but it does not clarify whether the page is outdated.

Output:
<step1_answer_extraction>
- Elena Marik: supported by DOCUMENT 1 and DOCUMENT 3
- David Orlov: supported by DOCUMENT 2
</step1_answer_extraction>

<step2_conflict_analysis>
The answers conflict with each other for the same current role.
The Documents do not clearly resolve which one is correct.
No answer remains.
</step2_conflict_analysis>

<step3_final_decision>
The conflict is unresolved, so the final answer is I don't know.
</step3_final_decision>

<ANSWER>I don't know</ANSWER>

[Example 2]
Question: Where is Harborview Central High School located?

Query Target: location of Harborview Central High School

Documents:
[DOCUMENT 1]
Harborview Central High School is a public secondary school in Tacoma, Washington, United States.

[DOCUMENT 2]
Saint Harborview Central High School is a Catholic secondary school in Biloxi, Mississippi, United States.

[DOCUMENT 3]
A sailing newsletter mentions student teams from Mobile Bay, Alabama, but it does not state that Harborview Central High School is located there.

Output:
<step1_answer_extraction>
- Tacoma, Washington, United States: supported by DOCUMENT 1
- Biloxi, Mississippi, United States: supported by DOCUMENT 2
- Mobile Bay, Alabama: mentioned in DOCUMENT 3
</step1_answer_extraction>

<step2_conflict_analysis>
Keep Tacoma, Washington, United States and Biloxi, Mississippi, United States. They correspond to different valid schools that match the ambiguous query, so both answer branches should be preserved.
Reject Mobile Bay, Alabama because DOCUMENT 3 does not directly state Harborview Central High School's location.
</step2_conflict_analysis>

<step3_final_decision>
The valid final answers are the two supported school locations.
</step3_final_decision>

<ANSWER>Tacoma, Washington, United States; Biloxi, Mississippi, United States</ANSWER>
"""
