# IanStJohncos487FinalProject
The final project for COS 487, Introduction to Information Retrieval, based off of the CLEF 2026 CheckThat! Lab, tasks 1 and 3
Overview
This project implements an information retrieval and evidence-grounded answer generation pipeline inspired by Tasks 1 and 3 of the CLEF 2026 CheckThat! Lab. ColBERTv2 retrieves scientific publications associated with social-media claims, Qwen2.5-3B-Instruct generates claim assessments, and DeBERTa evaluates the groundedness of generated assertions using natural language inference (NLI).
Requirements
Linux or a Bash-compatible environment
Conda environment named `colbert310`
Python 3.10, PyTorch 2.5.1, Transformers 4.44.2, ColBERT and the project's Python dependencies
CUDA-compatible NVIDIA GPU with sufficient available memory
Access to the CheckThat! publication corpus and query JSON files
Access to pretrained model checkpoints (internet access may be required on the first run)
The script assumes the Conda environment and dependencies have already been installed. It activates the environment before execution and deactivates it when finished. The original experiments used NVIDIA RTX A5000 GPUs.
Getting started
Run commands from the directory containing `run.sh` and the Python scripts (typically `dense/CheckThat`).
```bash
cd dense/CheckThat
chmod +x run.sh
./run.sh --help
nvidia-smi
```
Select an available GPU. GPU 3 is used in the examples below; change this number to match your machine.
Running the entire pipeline
Run the development pipeline using the default settings:
```bash
./run.sh
```
Specify a GPU:
```bash
./run.sh --gpu 3
```
Run the pipeline on a different raw query dataset:
```bash
./run.sh --gpu 3 --queries "../../dataset/CheckThat/final_en_test.json"
```
If the publication collection has already been preprocessed and indexed, reuse the existing index:
```bash
./run.sh --gpu 3 \
    --queries "../../dataset/CheckThat/final_en_test.json" \
    --reuse-index
```
This is recommended when switching between development and test queries that use the same publication corpus. Do not reuse an index if the passage collection or metadata has changed.
To customize the output filename prefix:
```bash
./run.sh --gpu 3 \
    --queries "../../dataset/CheckThat/final_en_test.json" \
    --run-name en_test --reuse-index
```
Global arguments
Argument	Description
`--gpu DEVICES`	Select CUDA-visible GPU devices.
`--queries FILE`	Raw JSON query dataset for the full pipeline.
`--run-name NAME`	Override the output filename prefix.
`--reuse-index`	Skip publication preprocessing and indexing.
`--skip-qrels`	Skip retrieval effectiveness evaluation when relevance judgments are unavailable. Query preprocessing must also support unlabeled queries.
`--help`	Display script usage.
Pipeline stages
Command	Python script	Purpose
`preprocess`	`preprocess.py`	Normalize publications and create overlapping passages.
`preprocess-queries`	`preprocess_queries.py`	Extract queries and relevance judgments.
`index`	`index.py`	Construct the ColBERTv2 index.
`search`	`search.py`	Retrieve and rank scientific publications.
`evaluate`	`evaluate.py`	Calculate MRR@5, Hit@1 and Hit@5.
`evidence`	`evidence.py`	Select evidence passages from distinct publications.
`generate`	`generate.py`	Generate verdicts, explanations and limitations.
`evaluate-generation`	`evaluate_generation.py`	Evaluate response structure and citation usage.
`evaluate-groundedness`	`evaluate_groundedness.py`	Evaluate assertion groundedness and citation support.
Running individual stages
The dispatcher forwards stage-specific arguments to the corresponding Python script. Use the stage's help menu for its complete argument list:
```bash
./run.sh search --help
./run.sh evidence --help
./run.sh generate --help
```
Preprocessing and indexing
```bash
./run.sh preprocess
./run.sh preprocess-queries
./run.sh --gpu 3 index
```
Retrieval and evaluation
```bash
./run.sh --gpu 3 search \
    --query_path "data/final_en_test_queries.json" \
    --query_maxlen 64 --candidate_k 50 --k 5 \
    --output_path "Retrieval Results/final_en_test_colbert.tsv"

./run.sh evaluate \
    --qrels "data/final_en_test_qrels.tsv" \
    --run "Retrieval Results/final_en_test_colbert.tsv"
```
Evidence selection and generation
```bash
./run.sh --gpu 3 evidence \
    --query_path "data/final_en_test_queries.json" \
    --candidate_k 50 --max_candidate_k 500 --k 5 \
    --output_path "Evidence Results/final_en_test_evidence.json"

./run.sh --gpu 3 generate \
    --evidence_path "Evidence Results/final_en_test_evidence.json" \
    --output_path "Generation Results/final_en_test_answers.json"
```
Generation and groundedness evaluation
```bash
./run.sh evaluate-generation \
    --answer_path "Generation Results/final_en_test_answers.json" \
    --output_path "Evaluation Results/final_en_test_evaluation.json"

./run.sh --gpu 3 evaluate-groundedness \
    --answer_path "Generation Results/final_en_test_answers.json" \
    --threshold 0.8 --max_length 512 \
    --output_path "Groundedness Results/final_en_test_groundedness.json"
```
Small integration test
Use an existing index to test evidence selection and generation on five development queries before processing an entire dataset:
```bash
./run.sh --gpu 3 evidence --sample_size 5 \
    --output_path "Evidence Results/en_dev_sample5.json"

./run.sh --gpu 3 generate \
    --evidence_path "Evidence Results/en_dev_sample5.json" \
    --output_path "Generation Results/en_dev_sample5.json"

./run.sh evaluate-generation \
    --answer_path "Generation Results/en_dev_sample5.json" \
    --output_path "Evaluation Results/en_dev_sample5.json"

./run.sh --gpu 3 evaluate-groundedness \
    --answer_path "Generation Results/en_dev_sample5.json" \
    --output_path "Groundedness Results/en_dev_sample5.json"
```
Default experimental configuration
Parameter	Value
Passage chunk size	150 tokens
Passage overlap	40 tokens
Passage stride	110 tokens
Document maximum length	256 tokens
Query maximum length	64 tokens
Initial candidate depth	50
Maximum adaptive candidate depth	500
Returned publications	5
Evidence passages	5
Requested answer length	Under 150 words
NLI confidence threshold	0.8
NLI maximum sequence length	512 tokens
Adaptive retrieval increases candidate depth when fewer than five distinct publications are found. The same strategy should be used for search and evidence selection.
Input and output files
Raw query records contain `index`, `text`, and (for labeled queries) `pubkey`. Publication records contain `pubkey`, `title`, and `abstract`, with additional metadata where available.
For a full run using `final_en_test.json`, the expected outputs are:
Output	Path
Passage collection	`data/collection.tsv`
Passage metadata	`data/metadata.jsonl`
Processed queries	`data/final_en_test_queries.json`
Relevance judgments	`data/final_en_test_qrels.tsv`
Retrieval rankings	`Retrieval Results/final_en_test_colbert.tsv`
Selected evidence	`Evidence Results/final_en_test_evidence.json`
Generated answers	`Generation Results/final_en_test_answers.json`
Generation metrics	`Evaluation Results/final_en_test_evaluation.json`
Groundedness metrics	`Groundedness Results/final_en_test_groundedness.json`
Use distinct run names or output paths to avoid overwriting previous experiments.
Reference results
Metric	Development	Test
Queries	3,905	6,076
MRR@5	0.5146	0.5099
Hit@1	0.4633	0.4579
Hit@5	0.5956	0.5910
Valid verdict rate	90.65%	91.36%
Micro groundedness support	38.47%	38.80%
Micro citation precision	13.27%	12.76%
Valid verdict rates measure format compliance, not verdict correctness. NLI support rates estimate evidence groundedness, not factual accuracy.
Troubleshooting
Permission denied: Run `chmod +x run.sh` or invoke `bash run.sh`.
Conda environment not found: Verify the environment exists using `conda env list` and that Conda is available on PATH.
CUDA out of memory: Inspect `nvidia-smi` and select a GPU with more available memory using `--gpu`. Do not terminate other users' processes.
Unexpected query IDs: Supply matching `--qrels` and `--run` files from the same dataset.
Collection and metadata length mismatch: Regenerate the collection and metadata together and rebuild the index. Verify the index name agrees across indexing, search and evidence selection.
Fewer than five publications: Ensure adaptive candidate retrieval is enabled in both retrieval stages and that their candidate limits agree.
Unrecognized arguments: Consult `./run.sh --help` and the individual stage's `--help` output. The examples assume the updated dispatcher interface.
If a stage fails, correct the error and resume from that stage using the existing intermediate files rather than rebuilding the entire pipeline unnecessarily.
Reference
CLEF 2026 CheckThat! Lab
Task 1: Source Retrieval for Scientific Web Claims
Task 3: Generating Full Fact-Checking Articles

AI disclosure:
AI, specifically ChatGPT, was used as a guide for the development of this project, most of the code was generated by AI but piece by piece and tested and debugged at each step to insure functionality. The only files that were 100% generated by AI was run.sh and the project description in this README file. AI was also used in the development of the report, the passages were written by me and then passed to AI to fix gramatical mistakes and any incorrect wording I might have about specific terms.