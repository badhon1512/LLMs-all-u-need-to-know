# From Tokens to Agents

Everything you need to know to build LLMs from scratch and turn them into real AI applications.

The first milestone is a small GPT-style model we can train, evaluate, save, and use to generate text. We implement the tokenizer, models, and training logic ourselves. Each notebook starts with an example small enough to work through by hand, then runs an experiment that shows what changes.

## Roadmap

### Part 1. LLMs from scratch

| Step | Build | Experiment | Status |
| --- | --- | --- | --- |
| 1 | [Byte-level BPE](lessons/01-tokenization/tokenization.ipynb) | Trace two merge rules by hand, then [train English and mixed tokenizers](lessons/01-tokenization/train-on-wikitext.ipynb) and compare held-out token counts at the same vocabulary size. | Done |
| 2 | Count-based next-token predictor | Encode a corpus with our saved BPE tokenizer. Count token pairs, turn counts into probabilities with smoothing, and compare against a unigram baseline on held-out text. Sample one token at a time to generate text. | Next. The character version is ready. |
| 3 | Token embeddings and a one-token neural predictor | Look up a vector by token ID, turn it into scores for the next token, and follow one cross-entropy and gradient update by hand. Compare with the count-based predictor. | Planned |
| 4 | Fixed-window neural language model | Give the model embeddings for several previous tokens. Compare one-token and longer contexts on the same examples. Work through backpropagation and train on batches. | Planned |
| 5 | Decoder-only Transformer | Build causal self-attention, then add positions, multiple heads, residual connections, and normalization. Inspect the attention mask and check that changing future tokens leaves earlier predictions unchanged. | Planned |
| 6 | Train a small GPT end to end | Keep one tokenizer fixed. Prepare train and validation data, batch token sequences, train, save a checkpoint, reload, and generate text. Compare held-out loss against the fixed-window model. | Planned |
| 7 | Encoder-only and encoder-decoder Transformers | Build a bidirectional encoder with masked-token prediction and an encoder-decoder with cross-attention. Compare both with the GPT decoder on a small sequence-copying task and trace which input positions each can attend to. | Planned |
| 8 | Mixture of Experts (MoE) | Replace a dense feed-forward layer in GPT with several experts and a learned router. Start with top-1 routing, then try top-2. Track which expert gets each token, test a load-balancing loss, and compare total parameters, active parameters, and validation loss with the dense model. | Planned |
| 9 | Recurrent and state-space models | Build a small recurrent language model and a simple state-space layer. Compare both with GPT on the same tokenized text, then test how sequence length affects memory use and the ability to recall an earlier token. | Planned |
| 10 | Turn the base model into an assistant | Fine-tune on prompt and response pairs. Evaluate base and fine-tuned outputs on the same held-out instructions, then explore preference tuning. | Planned |
| 11 | Build an inference engine | Compare decoding settings, implement KV caching, verify cached and uncached generation, and measure the memory and quality trade-offs of quantization. | Planned |

Embeddings come in **Step 3**, right after the count-based bigram. By then we have seen what an ID can do as a key into a table of counts. The neural model uses the ID to select a vector that changes during training. Step 4 gives those vectors a second job by combining information from several positions.

The dense GPT from Step 6 is the baseline for the architecture experiments. Steps 7 through 9 change different parts of the model. Step 7 changes what each position can see. Step 8 changes which feed-forward network processes each token. Step 9 changes how the model carries information across positions.

### Part 2. AI engineering

Build a document assistant and use it to practice the full application lifecycle. For each major concept, start with a small Python implementation that exposes the mechanics. Then rebuild the same feature with a library, SDK, or framework. Run both versions on the same examples so we can see what the tool takes over.

| Step | Concept | Build the mechanics in Python | Use a library or framework |
| --- | --- | --- | --- |
| 1 | Model calls | Send an HTTP request, assemble messages, read the response, and measure latency. | Rebuild with a model SDK and compare a hosted model with a local model on the same prompts. |
| 2 | Prompts and structured outputs | Parse JSON, check required fields, and handle invalid output. | Use schema validation and a model's structured-output feature. Test both paths on malformed and ambiguous inputs. |
| 3 | Retrieval-augmented generation | Split documents, implement keyword search and cosine ranking, then pass retrieved passages to the model with source IDs. | Use a vector index and retrieval library. Compare which passages each approach retrieves for the same queries. |
| 4 | Tool use and ReAct agents | Build a fixed workflow, then write a ReAct-style loop that asks the model for a tool call or final answer, dispatches the tool, and feeds its result back. | Rebuild the loop as a LangGraph workflow. Compare tool calls, stopping behavior, latency, and cost on the same tasks. |
| 5 | Evaluation and regression testing | Write a runner that scores answer correctness, citation support, and tool success. | Run the same cases in an evaluation framework and add regression tests to CI. |
| 6 | Safety, privacy, and security | Enforce a tool allowlist and document access in code. Test that instructions found in documents cannot authorize tool calls. | Apply framework permissions and approval hooks, then rerun the same failure cases. |
| 7 | Deployment and operations | Add timeouts, retries, and structured logs. Measure failures and latency under load. | Deploy with a serving framework, add tracing and monitoring, and practice rollback. |
| 8 | Capstone | Connect retrieval, citations, a bounded tool workflow, and evaluation into one assistant. | Deploy the framework-backed version with a regression suite and a runbook. |

For the agent lesson, start with two read-only tools such as document search and a calculator. Follow one tool call end to end, then test invalid arguments, tool errors, and the step limit. Build the framework version once the Python loop makes sense. [ReAct paper](https://arxiv.org/abs/2210.03629) · [LangGraph documentation](https://reference.langchain.com/python/langgraph/overview)

## Lessons

## 1. Turn text into token IDs

Open the [tokenization notebook](lessons/01-tokenization/tokenization.ipynb) in JupyterLab or VS Code. The [tokenization walkthrough](lessons/01-tokenization/tokenization.md) includes the code and outputs for reading directly in the workspace.

### Run the notebook

From the repository root on macOS or Linux, create a local Python environment and install the notebook dependencies once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-notebooks.txt
```

Start JupyterLab with the lesson open in your browser.

```sh
.venv/bin/jupyter lab lessons/01-tokenization/tokenization.ipynb
```

In VS Code, install the recommended Python and Jupyter extensions, open the notebook, and choose `.venv/bin/python` under **Select Kernel**. Run the cells in order.

### Run the terminal example

Run from the repository root with Python 3. The lesson uses only the standard library.

```sh
python3 lessons/01-tokenization/tokenizer.py
```

A tokenizer gives the model a sequence of integer IDs. Our starting vocabulary has 256 entries, one per possible byte. UTF-8 represents `b` with the single byte 98 and `🍌` with four bytes, so a character can span several tokens.

Byte-pair encoding (BPE) starts with byte IDs and counts adjacent pairs in the training text. It assigns the most frequent pair a new ID, replaces its occurrences, then counts again. After training, encoding applies the learned merges in order. Decoding joins the bytes each ID represents and then reads the result as UTF-8.

In the default training text, both `an` and `na` appear six times. In a tie, this implementation picks the pair it encountered first, so `an` gets ID 256. After that merge, several pairs tie at three occurrences. The first is `b` followed by `an`, so `ban` gets ID 257. Now `banana` encodes as three IDs, `[257, 256, 97]`.

Try zero, one, and two merges. Count the IDs for `banana` and look at the four byte IDs for the emoji, which was absent from the training text.

```sh
python3 lessons/01-tokenization/tokenizer.py --merges 0
python3 lessons/01-tokenization/tokenizer.py --merges 1
python3 lessons/01-tokenization/tokenizer.py --merges 2
```

### Train on a real corpus

Open [Train a tokenizer on WikiText-103](lessons/01-tokenization/train-on-wikitext.ipynb) after the first notebook. It reads the full training split in batches by default, evaluates compression on held-out text, and saves the trained tokenizer as JSON. The second half adds Bengali Wikipedia, Chinese sentences, and Python source, then compares both tokenizers on held-out text. Set `MAX_TRAIN_ROWS = 20_000` for a quick trial. If you set up the kernel earlier, rerun the notebook requirements install to add the corpus reader.

## 2. Predict the next token

Start with the character bigram below. The next notebook will use the saved BPE vocabulary from Step 1 and compare a unigram model, which uses overall token frequencies, with a bigram model, which also uses the previous token.

### Character bigram warm-up

Run from the repository root with Python 3. The lesson uses only the standard library.

```sh
python3 lessons/02-bigram/bigram.py
```

A language model assigns probabilities to possible next tokens. Here each character is a token, and the model uses only the immediately preceding character. If the training data contains two transitions from `a` to `b` and one from `a` to `c`, the raw count estimate gives `b` probability 2/3 and `c` probability 1/3. The script adds one to each candidate's count so even unseen transitions get some probability.

The script trains on the first 80% of a tiny story and evaluates on the final 20%. Perplexity is the exponential of the average negative log probability of the validation characters. Lower is better on the same validation text and vocabulary. A uniform model has perplexity equal to the vocabulary size.

Use a one-character prompt and then a longer prompt ending in the same character, keeping the seed fixed.

```sh
python3 lessons/02-bigram/bigram.py --prompt 'e' --seed 7 --length 60
python3 lessons/02-bigram/bigram.py --prompt 'At the' --seed 7 --length 60
```

Compare the generated suffixes after the prompts. They should be identical because both prompts leave the model with the same preceding character. That limitation motivates giving the next model more context.
