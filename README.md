# LangChain examples in Python

## Suggested order

1. [Chat models](1_chat_model) — compare a single request with conversation history.
2. [Prompt templates](2_prompt_templates) — separate the prompt from its inputs.
3. [Chains](3_chains) — try sequential, parallel and conditional execution.
4. [Retrieval](4_RAGS) — compare indexing and querying with and without metadata.

## Run the first example

Activate a fresh Python environment and set `OPENAI_API_KEY` in a local `.env` file. The example calls an external model and can incur usage charges.

```sh
python -m pip install langchain-openai python-dotenv
python 1_chat_model/1_chat_models_starter.py
```

The [starter](1_chat_model/1_chat_models_starter.py) prints a model response to a geography question. Later exercises use additional integrations. Review their imports and document paths before running them. Use only documents you are permitted to send to your chosen provider.
