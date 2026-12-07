# Central receipt benchmarks

The integration worktree runs all three profiles from one application checkout. Each process listens on its own loopback port and uses a separate purchases database. The tagged architectures, historical results and the legacy runner remain in the original worktrees.

| Profile | Strategy | Port | Google model bindings |
| --- | --- | --- | --- |
| `Llm-One-Call-google` | `combined` | 8111 | Flash-Lite for the combined image request |
| `Llm-Two-Calls-google` | `split_structured` | 8112 | Flash-Lite for image extraction and Flash-Lite for structured text classification |
| `Llm-Decision-Call-google` | `split_choice` | 8113 | Flash-Lite for image extraction and Decision 1 for text classification |

The runner sends raw image bytes to `POST /api/photos` and checks the correlated image hash. It also checks the configured strategy, provider and model for each stage against startup metadata and provider traces. Reviewed annotations are used after the HTTP response. Snapshots retain the checkout commit, stage bindings, prompt hashes, catalog, dataset and prices.

## Set up the integration worktree

From the repository checkout, add the integration branch as a worktree if needed. Install the requirements in that checkout.

```powershell
$lab = Join-Path (Split-Path (git rev-parse --show-toplevel)) 'SmartPrint-lab'
git worktree add (Join-Path $lab 'provider-decoupling') integration/provider-decoupling
Set-Location (Join-Path $lab 'provider-decoupling')
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS use `.venv/bin/python`. The checkout must be clean when running managed services. Configure profiles in `config.yaml` or pass `--config` before the CLI command to use another file. The benchmark profile names combine the architecture and provider. Google profile configurations live in `Backend/ai/providers/google/profiles/`, with one YAML file per strategy. The `profile` entry accepts an inline mapping or a YAML path relative to the main configuration file. Each profile declares `strategy`, `image.provider` and `image.model`. Split profiles additionally declare `classification.provider` and `classification.model`. The launcher passes the resolved profile to the service as `SMARTPRINT_AI_PROFILE` and the runner derives the maximum calls from the configured stages.

Google, OpenAI and Anthropic are the installed adapters. Startup validates that every selected stage has an installed adapter with compatible capabilities. Google uses `GEMINI_API_KEY`. Rates can be keyed by `provider/model`. Existing unqualified Google rates remain supported.

## Import and review data

The default private dataset lives under `datasets/local`, with `images/`, `ground_truth/`, and `manifest.json`. Import copies the original files without rewriting them. Paired files use the same basename and a `.json` annotation. A valid annotation can include `purchase_date`, `purchase_location`, and `items` with `normalized_name`, optional `aliases`, `quantity`, `weight_kg`, `line_total`, optional `unit_price`, and a `subcategory_id` from the existing catalog. Legacy `name` is accepted when `normalized_name` is absent. Use `null` for missing values and intentionally unassigned categories. Use a manually verified empty `items` array for negative examples.

```powershell
$backup = Join-Path $env:USERPROFILE 'SmartPrint-respaldo-1067dd3f\benchmarks\local'
.\.venv\Scripts\python.exe -m benchmarks dataset import --source $backup --provenance 'local backup'
.\.venv\Scripts\python.exe -m benchmarks dataset list
.\.venv\Scripts\python.exe -m benchmarks dataset review --tickets TICKET_ID
```

`dataset review` is a declaration that the selected labels were checked against the images by a person. Ensure category IDs, decimals, units, and normalized names are correct before using it. Unreviewed samples can be measured for latency, usage, and reliability. Their accuracy is unavailable. Use `--reviewed` on import for already verified labels. Edit the manifest to add lighting, difficulty, source, supermarket, country, and currency. Dimensions, size, MIME, and SHA-256 are read from the image. The API currently expects euro totals and supports PNG, JPEG, and WebP.

Put development and test originals in separate imports using `--split development` and `--split test`. To attach normalized or robustness images, import a directory with `--variant normalized --of ORIGINAL_TICKET_ID --split test` using the original's split. The manifest rejects cross-split groups, orphan variants, and identical image bytes. Each variant can have its own manual annotation. The manifest, all annotation hashes, and the image hashes determine the version. An experiment records its selected samples and reviewed reference values for later reevaluation. Keep original image files for inspection in the dashboard.

## Run and inspect

Use the integration directory in each terminal. From PowerShell, add `--prompt-api-keys` to enter missing provider keys with hidden input. The launcher passes them to the relevant server processes for the session. Keys stay out of files and Windows user variables.

```powershell
.\.venv\Scripts\python.exe -m benchmarks serve --architectures all --prompt-api-keys
```

Use the same flag with `--config config.openai.yaml` or `--config config.anthropic.yaml`.

From a second terminal, preview request volume and cost, then run a sequential measurement or a separate load experiment.

```powershell
Set-Location (Join-Path $env:USERPROFILE 'SmartPrint-lab\provider-decoupling')
.\.venv\Scripts\python.exe -m benchmarks plan --architectures all --repetitions 5
.\.venv\Scripts\python.exe -m benchmarks run --architectures all --repetitions 5 --seed 42
.\.venv\Scripts\python.exe -m benchmarks run --architectures all --mode load --concurrency 10 --repetitions 5
```

Use `--architectures Llm-One-Call-google` to select a profile. Use `--tickets ID1 ID2`, `--split test`, or `--limit 1` to select tickets. The load levels are 1, 5, 10, 25 and 50. To reach the selected level, provide at least that many trials per architecture. No architectures share a load window. Sequential latency runs shuffle the architecture order separately for each ticket and repetition with the recorded seed. Trace reads happen outside the measured HTTP upload time.

Use the experiment ID printed by `run` to inspect progress, continue a partial experiment, recompute scores, or export. Retry limits apply per run. Previous attempts, including interrupted requests with unknown upstream outcomes, remain in the database. A resumed experiment skips completed runs and will reject changed inputs, commits, settings, or prices. A process killed during an upstream request may already have incurred a provider charge. Local result deduplication does not guarantee exactly-once billing.

```powershell
.\.venv\Scripts\python.exe -m benchmarks progress --experiment EXPERIMENT_ID
.\.venv\Scripts\python.exe -m benchmarks run --resume EXPERIMENT_ID
.\.venv\Scripts\python.exe -m benchmarks evaluate --experiment EXPERIMENT_ID
.\.venv\Scripts\python.exe -m benchmarks export --experiment EXPERIMENT_ID --format csv --table calls
.\.venv\Scripts\python.exe -m benchmarks export --experiment EXPERIMENT_ID --format json
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

SQLite results go to `storage/benchmark.sqlite3`. Central traces and outcomes are committed incrementally per attempt. Service logs, purchase drafts, and temporary trace files live in `storage/services/`. The private dataset and storage directories are ignored by Git. Exports can contain receipt data and should stay in a private location.

## Dashboard

Overview opens on real, completed runs. The sidebar can read multiple local benchmark databases and select a baseline. To view a database outside the discovered storage directories, enter its path in the SQLite field. Select a historical evaluation independently for each experiment. Custom reevaluations require the adjacent ground_truth.json snapshot. The dashboard verifies the plan, source attempts, evaluation version and image identities before attaching scores. It opens SQLite in read-only mode and invalidates its cache when a database, WAL or reference snapshot changes.

Performance separates final results, HTTP attempts, backend spans and provider calls. Accuracy separates complete, partial and legacy unclassified reference coverage. Economics displays estimated USD using the experiment rate card. The Experiment Explorer checks the image digest and shows the HTTP response preserved in SQLite, evaluation evidence and configuration. PNG and SVG are available in the Plotly toolbar, with CSVs next to the underlying data. Keep the server on loopback when inspecting private datasets.
## Run the OpenAI profiles

`config.openai.yaml` selects `Llm-One-Call-openai`, `Llm-Two-Calls-openai` and `Llm-Decision-Call-openai` on ports 8121–8123 and writes their results to `storage/benchmark-openai.sqlite3`. Their profile YAML files are in `Backend/ai/providers/openai/profiles/`. Google remains the default when you omit `--config`.

Set `OPENAI_API_KEY` in the service terminal. The `plan` command reads the benchmark configuration and the dataset locally. `serve` starts FastAPI and `run` sends the images for live processing. Normalized token usage is saved. The rate card includes GPT-5.4 mini and the GPT-6 Luna Decisions tariff.

```powershell
.\.venv\Scripts\python.exe -m benchmarks --config config.openai.yaml plan --architectures all --limit 1
.\.venv\Scripts\python.exe -m benchmarks --config config.openai.yaml serve --architectures all
# In a separate terminal, from the same directory:
.\.venv\Scripts\python.exe -m benchmarks --config config.openai.yaml run --architectures all --limit 1
```

Decisions supports up to 400 named product lines per request. Above the limit, the pipeline keeps the visual extraction and marks classification incomplete. The Responses profiles use strict Structured Outputs and `store: false`. [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Decisions request limits](https://developers.openai.com/api/reference/resources/decisions/methods/create)

## Run Claude and mixed-provider profiles

`config.anthropic.yaml` includes one profile per strategy for both `claude-haiku-5-5` and `claude-sonnet-5-5`. Their profile YAML files are in `Backend/ai/providers/anthropic/profiles/`. Set `ANTHROPIC_API_KEY` for the Claude service. The Enum strategy uses the same Messages endpoint as every other Claude stage and constrains `subcategory_id` to an assignable catalog ID or `null`.

Keep the strategy and change the provider and model of each binding in the profile. For example, this profile extracts with Haiku and classifies with Sonnet using Enum. Swapping the two model IDs reverses the order. Replacing either binding with a compatible Google or OpenAI binding mixes providers. A mixed process needs the credentials for both selected providers.

```yaml
strategy: split_choice
image: {provider: anthropic, model: claude-haiku-5-5}
classification: {provider: anthropic, model: claude-sonnet-5-5}
```

Reference the YAML from an architecture entry's `profile` in your benchmark config. Keep a distinct architecture name and loopback port for each profile being compared. The planner and runner reuse the existing tracing and evaluator.

```powershell
.\.venv\Scripts\python.exe -m benchmarks --config config.anthropic.yaml plan --architectures all --limit 1
```

Claude profiles use each model's default effort. The adapter sends the original image bytes and enforces Claude's 10 MB limit on the base64-encoded image, equivalent to 7,500,000 raw bytes. The benchmark records usage by call. The rate card includes Claude Sonnet 5.5 and short-context Claude Haiku 5.5. [Messages API](https://platform.claude.com/docs/en/api/messages/create) · [Claude structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Image limits](https://platform.claude.com/docs/en/build-with-claude/vision)

## Interpret results

- **Timing.** The client timer stops when it has read the response body. The backend timer runs from arrival in middleware to sending the last response body. Provider calls, JSON validation, API input encoding, decoding and local persistence are separate spans. The dashboard timeline uses measured offsets, including nested work. Browser rectification, normalization, and compression are outside this HTTP benchmark and are reported as unavailable. Startup is measured from managed process launch to readiness. The first benchmark upload handled by each process is counted as cold; restart services between experiments to sample new cold starts. CPU time and peak sampled RSS describe the independent benchmark process during a measurement window. Reported maximum throughput is the highest observed successful rate for measured batches.
- **Quality.** One-to-one matching uses normalized names, manually declared aliases and a configurable similarity threshold, with measured attributes as tie-breakers for duplicate names. Each attribute is scored independently. Global correctness includes every expected line. Conditional category accuracy uses only fully correct extracted lines. Category-level F1 uses observed catalog labels and confusion matrices preserve missing, extra and intentionally unassigned labels. Hallucination rate counts unmatched predictions. Perfect receipts require correct headers and all expected attributes and subcategories, with no extras. Repeat consistency compares normalized structured results pairwise for runs with predictions; failure rates are reported separately.
- **Cost.** `prices.yaml` is the versioned standard paid-tier rate card. The planner uses token budgets per model and request counts including configured retries. The budgets are planning estimates, not provider caps. Runtime estimates depend on usage returned by the provider. Missing billed token fields make a call unpriced. Per-ticket costs and volume projections state the number of fully priced samples. Costs attributed to retries are included when pricing is available. [Google Gemini API pricing](https://aistudio.google.com/docs/pricing)
- **Reliability.** HTTP response validity and schema compliance are separate from provider JSON and schema checks. A partial classification, timeout, malformed result, or unverified visual input is visible in the run status. The dashboard opens on live results; mock runs are labeled and appear under the separate `mock` selection.

## Verify the implementation

```powershell
.\.venv\Scripts\python.exe -m pytest benchmarks/tests -q
```

Unit tests exercise scoring, prices, matching and split rules. The integration test launches three real FastAPI services on loopback with isolated databases, substitutes a mock only at the Google HTTP transport, interrupts and resumes a sequential run, exercises a load run, and checks the Streamlit dashboard from the SQLite output. It does not use a Google credential, the real ticket directory, or the live results database.

## Six mixed-provider profiles on the 56 historical images

The six profiles in config.mixed.yaml use the original 56-image manifest from the benchmarking worktree. The classifier binding determines the strategy. GPT-6 Luna and Gemini Decision use closed choice, and Claude Sonnet uses structured classification. Start the managed services on ports 8141–8146 with the hidden API key prompt.

    python -m benchmarks --config config.mixed.yaml serve --prompt-api-keys

From another terminal, run one latency repetition per ticket. The new SQLite is stored in storage/mixed-56 and opens independently in the dashboard. Use the same verified ground truth snapshot from the historical replay with the offline evaluator to attach quality scores.

    python -m benchmarks --config config.mixed.yaml run --split test --mode latency --repetitions 1 --seed 42 --retries 0

The rate card stores standard USD estimates and sources for the OpenAI and Claude rates. Cached reads and writes have their own prices. OpenAI and Claude reasoning tokens are already part of their output token counts. GPT-6 Luna output tokens are free on Decisions. A call stays unpriced if the observed counters do not cover the required billing components or the configured context tier. Historical estimates remain as recorded.

## Independent offline reevaluation

The original Spanish receipt experiment is
`exp-53bdb7e9643040b7a01cbcf0883c66c4`. Local annotated tags record the exact architecture commits from its saved plan:

| Tag | Commit |
| --- | --- |
| `benchmark-baseline/2026-12-07/flash-single` | `cff47a8a666ddb75146572125971f14a07a218f5` |
| `benchmark-baseline/2026-12-07/flash-two-calls` | `599ffe1e41b3f85d80dc53d3a8207fbfc24cd33c` |
| `benchmark-baseline/2026-12-07/flash-decision` | `5b270f1a734fa578506924672cbf4357d0b8bd79` |

Run the historical replay from the original benchmarking worktree with a new output directory. It joins annotations by image SHA-256, opens the source benchmark database read-only, and requires one terminal attempt for every original run. It writes the per-ticket scores to a separate SQLite database and saves a JSON report plus an exact copy of the ground truth. The report identifies the source plan and attempts, the ground-truth version by content hash, and the evaluator by version, source hashes and runtime. The replay leaves the source SQLite unchanged. The dashboard can attach the independent scores directly.

```powershell
.\.venv\Scripts\python.exe -m benchmarks.replay `
  --database storage/benchmark.sqlite3 `
  --experiment exp-53bdb7e9643040b7a01cbcf0883c66c4 `
  --ground-truth ../../SmartPrint/benchmarks/receipt_ground_truth.json `
  --output storage/reevaluations/baseline-2026-12-07-replay `
  --review-status provisional
```

Evaluator 2.0.0 maximizes the number of one-to-one line matches, then favors exact normalized names and aliases, fuzzy name similarity and agreement in known numeric fields. Categories play no part in match selection. If equally optimal matches give different correctness outcomes for a field, that field is reported as ambiguous. Numeric spelling variants such as spacing around units and decimal separators are normalized. Different numeric contents are retained.

A null annotation field is treated as unverifiable for this dataset. Detection recall counts known annotated lines on both complete and partial receipts. Precision, F1, extra-line penalties and grouped totals use complete receipts. Unmatched predictions on partial receipts remain unjudged. The grouped metric compares sums over repeated normalized names or uniquely declared aliases and reports them separately from physical line matching. The date and seller denominators include only annotated values. Seller equality is based on normalized text and measures a different criterion from the original chain-alias and mention report. The visible ticket total and price per kilogram remain outside these metrics.

The Spanish reference snapshot is provisional until the labels are checked against the images. Keep the original annotations and all replay artifacts private. For a revised annotation set, run a new evaluation rather than replacing an old result. A classifier comparison with identical inputs is outside this replay.
