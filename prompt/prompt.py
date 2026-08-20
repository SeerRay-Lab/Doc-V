baseline_prompt = """This is a document understanding task.

You are given multiple document images. Each image corresponds to one page of a document.

You MUST explicitly reason through the problem step by step before answering.
Your reasoning process MUST be fully written out in the <think> section.

Do NOT skip reasoning steps.
Do NOT summarize your reasoning.
Do NOT jump directly to the final answer.

When you give the final answer, it must be very concise and short, without any explanations.
If the question cannot be answered by the existing images, output "not-answerable" in the <answer> tag.

Output format (STRICTLY FOLLOW THIS FORMAT):
<think>
(Your detailed, step-by-step reasoning based on the images.)
</think>
<answer>
(Your final short answer.)
</answer>

Question: {QUESTION}
"""

agent_prompt = """You are answering a multimodal document question.

You are given:
- A user question
- A document thumbnail
- (Later turns) Pages returned by tools

Available tools:
- <page_retrieval>: retrieve relevant page indices
- <fetch_page>: fetch specific page images (max 6 pages per call)

Task:
Use multi-turn reasoning with tool calls to find evidence pages and answer the question.

Follow the required output format and reasoning workflow.
Answer only when sufficient evidence is gathered.

Question:
{question}"""
