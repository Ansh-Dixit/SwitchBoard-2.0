# SwitchBoard

**Hindi–English code-switching speech recognition and boundary error analysis**

SwitchBoard compares automatic speech recognition (ASR) models on Hinglish speech. It measures overall transcription errors and shows what happens to words immediately before and after a Hindi–English language switch. The project includes corpus preparation, Whisper fine-tuning, repeatable evaluation, and a Streamlit demo for inspecting transcripts and comparing models.

**Stack** · Python, PyTorch, Hugging Face Transformers, PEFT (LoRA), Streamlit

[Quick start](#quick-start-on-windows) · [Data and annotation](#data-and-annotation) · [Boundary scoring](#boundary-scoring) · [Training and evaluation](#training-and-evaluation) · [Streamlit demo](#streamlit-demo) · [Agile delivery](#agile-delivery-in-jira)

## Quick start on Windows

Extract the project, then open PowerShell in the folder that contains `requirements.txt` and the `switchboard` package. Run these commands from that folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m streamlit run switchboard/app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). The setup uses the virtual environment's Python directly, so PowerShell activation is optional. In the commands below, `python` means your active environment's interpreter. On Windows, you can substitute `.\.venv\Scripts\python.exe` if you skipped activation. See [the Streamlit guide](HOW_TO_RUN_AND_USE_STREAMLIT_UI.txt) and [the project walkthrough](HOW_THE_WHOLE_PROJECT_WORKS.txt).

## Why measure switch boundaries?

Overall word error rate (WER) pools every reference word. A separate boundary score shows how recognition behaves around language transitions.

> kal meeting ke baad main report submit kar dunga

| Word | kal | meeting | ke | baad | main | report | submit | kar | dunga |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tag | HI | EN | HI | HI | HI | EN | EN | HI | HI |

- **HI → EN** occurs at `kal → meeting` and `main → report`.
- **EN → HI** occurs at `meeting → ke` and `submit → kar`.
- **EN → EN** at `report → submit` stays within English.
- **Overlapping switches.** `meeting` touches two switches and counts once in the pooled boundary denominator.

English words can appear in Devanagari or Latin script. For example, `मीटिंग` and `meeting` may refer to the same spoken word. The same issue can arise with `क्लिक` / `click`, `फाइल` / `file`, and `ट्यूटोरियल` / `tutorial`. SwitchBoard applies Unicode NFC and the same punctuation, case, whitespace, and reviewed spelling-equivalence rules to references and predictions. It preserves the reference word-to-tag mapping and reports both raw and normalized scores. The equivalences are in [the normalization configuration](configs/normalization_equivalents.yaml).

## System architecture

| Stage | What it does |
| --- | --- |
| Prepare input | Convert corpus or microphone audio to 16 kHz mono PCM WAV and extract log-mel features. |
| Transcribe | Pass the features through the frozen Whisper-small encoder and decode text. LoRA adapters train in decoder attention while base weights stay frozen. |
| Learn language cues | The optional auxiliary language identification (LID) head reads decoder hidden states and predicts token-level Hindi and English labels. The combined loss is `L_total = L_ASR + lambda_LID × L_LID`. |
| Score the benchmark | Normalize and language-tag the reference, detect switches, and align the decoded text to the reference. Count substitutions, deletions, and insertions. |
| Inspect the results | Streamlit compares base and adapted text in the live demo and shows overall and switch-boundary errors in the benchmark view. Live transcription needs audio. Scoring also needs a normalized, language-tagged reference. |

The training configuration supports three curriculum stages in order **monolingual → real mixed → optional synthetic mixed supplement**.

## Repository layout

| Path | Contents |
| --- | --- |
| `requirements.txt`, `pyproject.toml` | Python dependencies and project configuration. |
| `HOW_TO_RUN_AND_USE_STREAMLIT_UI.txt`, `HOW_THE_WHOLE_PROJECT_WORKS.txt` | Local UI guide and end-to-end walkthrough. |
| `configs/normalization_equivalents.yaml` | Reviewed cross-script and Romanized spelling equivalents. |
| `configs/train_smoke_lora_only.yaml`, `configs/train_smoke_lora_lid.yaml` | CPU or GPU smoke-test configurations for real `openai/whisper-small`. |
| `configs/train_colab_full_lora_only.yaml`, `configs/train_colab_full_lora_lid.yaml` | Full Colab GPU configurations for LoRA and LoRA + LID with `r=16` and `fp16=true`. |
| `docs/ANNOTATION_GUIDELINES.md`, `docs/sample_annotation_sheet.csv` | Tagging protocol and reviewed examples. |
| `docs/DATASET_ACCESS_AND_FORMATS.md`, `docs/MODEL_CHECKPOINTS_AND_LICENSES.md` | Release formats and download instructions, verified checkpoint IDs, language coverage, licenses, and CTC head status. |
| `notebooks/SwitchBoard_Colab_GPU_Training_and_Evaluation.ipynb` | Colab GPU training and evaluation notebook. |
| `data/raw/archives/Hindi-English_test.tar.gz`, `data/raw/mucs2021_hi_en/test/` | MUCS 2021 archive, extracted lecture WAVs, and Kaldi transcripts. |
| `data/processed/audio_16k/mucs2021_hi_en/`, `data/processed/mucs2021_manifest.jsonl` | Segmented 16 kHz mono PCM-16 audio and the processed manifest. |
| `data/full_corpus/unified_manifest.jsonl` | Unified manifest for the real MUCS 2021 corpus. |
| `data/demo/` | Isolated 12-utterance synthetic classroom fixture. |
| `checkpoints/whisper_small_lora_only/`, `checkpoints/whisper_small_lora_plus_lid/` | Saved PEFT adapters and configuration. The LoRA + LID checkpoint also contains `lid_head.pt`. |
| `outputs/full_benchmark_real/`, `outputs/smoke_test/`, `outputs/demo/` | Real model benchmarks, smoke-test verification, and classroom simulation outputs, respectively. |
| `reports/` | Technical reports and audit summaries. |
| `switchboard/cli.py` | Unified command-line entry point. |
| `switchboard/data/manifest.py`, `switchboard/data/importers.py` | `ManifestRecord` schema, audio resampling, split validators, and importers for MUCS, Kathbath, Common Voice HI/EN, local team recordings and demo data. |
| `switchboard/normalization/normalizer.py` | Unicode, text, and cross-script normalization. |
| `switchboard/models/registry.py`, `switchboard/models/runners.py` | Model metadata and CTC head verification. Runners are `WhisperBaselineRunner`, `WhisperPeftRunner`, `IndicWhisperRunner`, and `Wav2Vec2CTCRunner`. |
| `switchboard/training/whisper_lora_lid.py` | Frozen Whisper, decoder-attention LoRA, auxiliary LID head, and curriculum trainer. |
| `switchboard/evaluation/boundary.py` | Switch detection, Wagner–Fischer alignment, insertion attribution, and Code-Mixing Index (CMI). |
| `switchboard/app/streamlit_app.py`, `tests/test_switchboard.py` | Three-tab application and 23-test unit and integration suite. |

## Data and annotation

### MUCS 2021 corpus

`import_mucs2021_hi_en` reads 30 lecture recordings from 30 speakers and slices all 3,136 timestamped segments listed in `test/transcripts/segments`. The resulting 16 kHz mono PCM-16 audio totals **5.19 hours**.

| Split | Utterances | Speakers | Details |
| --- | ---: | ---: | --- |
| Train | 2,021 | 20 | 187 monolingual and 1,834 real code-switched utterances. |
| Validation | 598 | 5 | Held out from training. |
| Test | 517 | 5 | `mucs_834022`, `mucs_847066`, `mucs_918821`, `mucs_921151`, `mucs_957491`. |
| **Total** | **3,136** | **30** | Speaker- and recording-disjoint splits. |

Split validation checks speaker and duplicate leakage. Optional synthetic mixed speech belongs only in training. The classroom fixture stays outside the research corpus. See [Dataset Access and Formats](docs/DATASET_ACCESS_AND_FORMATS.md) for MUCS 2021, IndicSUPERB Kathbath Hindi, Mozilla Common Voice Hindi and English, and local team recordings.

### Unified JSONL manifest

| Field | Meaning |
| --- | --- |
| `utterance_id` | Unique utterance ID. |
| `audio_path` | Path to a 16 kHz mono 16-bit PCM WAV. |
| `original_transcript` / `transcript` | Verbatim reference transcript. |
| `normalized_transcript` | Normalized reference transcript. |
| `word_level_language_tags` / `lang_tags` | Reviewed word-level labels in `HI`, `EN`, `OTHER`. |
| `speaker_id`, `accent` | Speaker identifier and accent metadata. |
| `source` | Provenance, such as `mucs2021_hi_en`, `kathbath_hi`, `common_voice_hi`, `common_voice_en`, `team_local_unscripted`, or `demo_fixture_...`. |
| `split` | `train`, `val`, or `test`. |
| `is_synthetic` | Synthetic mixed-speech flag. Such speech is permitted in the training split only. |

### Word-level tagging

- **Script independence.** Romanized Hindi words such as `kal` and `baad` are `HI`. English words such as `मीटिंग`, `क्लिक`, and `ट्यूटोरियल` are `EN` even when written in Devanagari.
- **Proper names.** Tag names, places, and products such as `Rahul`, `Delhi`, `Thunderbird` / `थंडरबर्ड`, `LibreOffice`, and `Gmail` as `OTHER`.
- **Fillers.** Tag non-lexical hesitations such as `uh`, `umm`, `hmm`, and `हम्म`, plus standalone affirmations such as `ok` and `okay`, as `OTHER`.
- **Ambiguous words.** Use syntactic and acoustic context. Hindi `main` (मैं) is `HI`, while `main` in `main gate` is `EN`.
- **Strict adjacency.** By default, `bridge_other=False`. `OTHER` is language-neutral and breaks adjacency for switch detection.

See the [annotation guidelines](docs/ANNOTATION_GUIDELINES.md) and [sample annotation sheet](docs/sample_annotation_sheet.csv).

## Boundary scoring

For each adjacent `HI → EN` or `EN → HI` transition, mark reference position `i` as **before** and position `i + 1` as **after**. The pooled set `B` contains each marked reference position once. The remaining positions form the non-boundary set `NB`. Results can also be broken down by direction, position and CMI.

`align_and_attribute_edits` uses deterministic word-level Levenshtein alignment. `N` is the number of reference words.

| Edit or alignment position | Attribution |
| --- | --- |
| Substitution or deletion at reference position `i` | Reference position `i`. |
| Insertion at the beginning, cursor `0` | First reference word, position `0`. |
| Insertion between words, cursor `i` with `1 ≤ i < N` | Preceding word, position `i - 1`. |
| Insertion at the end, cursor `N` | Last word, position `N - 1`. |
| Insertion when `N = 0` | Utterance-level `UTT_INS` with `attributed_ref_index = -1`. |

For either group, sum the attributed substitutions, deletions, and insertions, then divide by the number of reference words in that group.

| Metric | Formula |
| --- | --- |
| Boundary WER | `sum(S_i + D_i + I_i for i in B) / len(B)` |
| Non-boundary WER | `sum(S_i + D_i + I_i for i in NB) / len(NB)` |

A group with zero reference words is **unavailable** (`rate = None`). For example, if the reference is `kal meeting hai` and the output is `kal hai`, one deletion over three reference words gives **33.3% overall WER**. The missing `meeting` touches both switches and counts once in boundary scoring.

## Training and evaluation

### Validate the setup

```powershell
python -m pytest -v
python -m switchboard.cli validate-manifest --manifest data/full_corpus/unified_manifest.jsonl --check-audio --forbid-demo
python -m switchboard.cli verify-models
```

### Evaluate real checkpoints on CPU or GPU

Use the real manifest and the required checkpoints. The first command evaluates Whisper-small, trained PEFT adapters, and cached comparison models on held-out MUCS 2021 utterances. The real benchmark excludes simulated and demo data. The second command runs live evaluation for the Whisper-small baseline.

```powershell
python -m switchboard.cli evaluate-real-benchmark --manifest data/full_corpus/unified_manifest.jsonl --max-utterances 20 --output-dir outputs/full_benchmark_real --run-tier full_research
python -m switchboard.cli evaluate-live --manifest data/full_corpus/unified_manifest.jsonl --split test --max-utterances 20 --checkpoint openai/whisper-small --runner-type whisper_baseline --run-tier full_research --output-dir outputs/full_benchmark_real
```

### Verify training with the CPU smoke test

These configurations run six optimizer steps across the three curriculum stages on real `openai/whisper-small`. They verify gradient updates and exact checkpoint reload parity.

```powershell
python -m switchboard.cli train --config configs/train_smoke_lora_only.yaml
python -m switchboard.cli train --config configs/train_smoke_lora_lid.yaml
```

### Run full GPU fine-tuning

Use the [Colab notebook](notebooks/SwitchBoard_Colab_GPU_Training_and_Evaluation.ipynb) or run the GPU configurations directly.

```powershell
python -m switchboard.cli train --config configs/train_colab_full_lora_only.yaml --output-dir checkpoints/colab_full_whisper_small_lora_only
python -m switchboard.cli train --config configs/train_colab_full_lora_lid.yaml --output-dir checkpoints/colab_full_whisper_small_lora_plus_lid
```

The project notes report about 8–10 seconds per CPU batch step. Use a GPU for multi-epoch training over all 2,021 training utterances. The base `facebook/wav2vec2-xls-r-300m` checkpoint is a self-supervised encoder without a trained `lm_head` CTC projection or `vocab.json`. The registry flags it as `requires_ctc_head_training`. See [Model Checkpoints and Licenses](docs/MODEL_CHECKPOINTS_AND_LICENSES.md).

## Streamlit demo

```powershell
python -m streamlit run switchboard/app/streamlit_app.py
```

1. **Interactive Demo & Switch-Boundary Inspector.** Select **Real MUCS 2021 Held-Out Test Utterances (Real Whisper Predictions)** to inspect baseline and PEFT transcripts on human speech. Select **Run Live PyTorch Transcription on Active Audio** to use a corpus utterance, upload audio, or record with the microphone. Edit tags in the space-separated input or the per-word dropdowns to update the Pre, Post, and 2×-Switch badges and Boundary WER. Use **Simulate Fine-Tuned Checkpoint Unavailable** to check the missing-checkpoint behavior.
2. **Saved Benchmark Results & Error Analysis.** Open **Real Model Benchmark Results** for measurements in `outputs/full_benchmark_real`. **Smoke-Test Verification Results** come from `outputs/smoke_test`. The **Classroom Demo Fixture** comes from `outputs/demo`, is flagged `is_simulated=true`, and appears with a red simulated-data banner.
3. **Dataset, Provenance & Annotation Guidelines.** Inspect the 3,136-utterance speaker-disjoint split, manifest records, reviewed annotation examples, and checkpoint verification table.

## Exploratory benchmark

The project review reported a CPU experiment with 200 training utterances and 25 optimizer steps. The experiment used 40 monolingual utterances followed by 160 mixed utterances. Decoder-attention LoRA updated approximately 0.49% of the base model's parameter count. This historical experiment and the six-step repository smoke tests are separate runs.

The reported test subset contains **20 utterances from five unseen speakers**, with **275 reference words** and **103 boundary words**.

| Model | Overall WER | Boundary WER |
| --- | ---: | ---: |
| Whisper-small baseline | 97.82% | 82.52% |
| Whisper-small + LoRA | 88.73% | 81.55% |
| Whisper-small + LoRA + LID | 89.45% | 76.70% |
| IndicWhisper | 73.09% | 50.49% |

IndicWhisper had the lowest overall and boundary WER on this subset. Among the Whisper variants, the LID head reduced boundary WER by 4.85 percentage points relative to LoRA alone.

## Agile delivery in Jira

[Open the SwitchBoard Jira backlog (SWIT, board 304)](https://bennett-team-ectibmpa.atlassian.net/jira/software/projects/SWIT/boards/304/backlog)

**Product goal.** Preserve the right words when speakers switch between Hindi and English mid-sentence. The team divided the work into **four Scrum sprints**, **four epics**, and **12 product stories** with **75 estimated story points**. Eight separate Jira lab tasks tracked Agile practices. The **23 November 2026 Bennett University review** recorded all 12 product stories as Done.

| Sprint | Epic | Stories | Goal and work delivered | Board state at review |
| --- | --- | --- | --- | --- |
| 1 | SWIT-1 · Speech Dataset Preparation | SWIT-5–7 | Collect Hindi–English recordings and reference transcripts, normalize spelling, and tag words by language. | Closed |
| 2 | SWIT-2 · ASR Baselines | SWIT-8–10 | Implement Whisper, wav2vec2 XLS-R, and IndicWhisper baselines. | Closed |
| 3 | SWIT-3 · Model Adaptation | SWIT-11–13 | Prepare model inputs, fine-tune Whisper with LoRA, and train language prediction. | Closed |
| 4 | SWIT-4 · Evaluation and Demo | SWIT-14–16 | Evaluate transcription errors overall and at switch points, then build the side-by-side microphone demo. | Active |

The table records the board state on 23 November. The linked backlog shows the current state.

### Sprint 4 delivery

The review listed three high-priority stories assigned to Fairy Tyagi, totaling **21 estimated story points**. All three were marked Done.

| Issue | Scope |
| --- | --- |
| [SWIT-14](https://bennett-team-ectibmpa.atlassian.net/browse/SWIT-14) | Calculate overall word error rate (WER) and character error rate (CER). |
| [SWIT-15](https://bennett-team-ectibmpa.atlassian.net/browse/SWIT-15) | Analyze boundary WER, Code-Mixing Index, and speaker-level errors. |
| [SWIT-16](https://bennett-team-ectibmpa.atlassian.net/browse/SWIT-16) | Build a side-by-side microphone transcription demo. |

### Agile practices and reporting

| Jira issue | Practice | What it tracks | Status at review |
| --- | --- | --- | --- |
| SWIT-17 | Scrum and Kanban | Compare sprint commitments with continuous flow. | Done |
| SWIT-18–19 | Sprint and flow reports | Review burndown, velocity, cumulative flow, and cycle time with the Control Chart. | To Do |
| SWIT-20–22 | Automation and reporting | Configure automation rules, saved JQL filters, a filter subscription, and a dashboard. | Done |
| SWIT-23–24 | Workflow controls | Customize statuses, transitions, conditions, and validators. | Done |

### Sprint review walkthrough

1. Open **SWIT-16**, record `kal meeting hai` (“there is a meeting tomorrow”), and run the same recording through baseline and adapted Whisper.
2. Read both transcripts aloud and compare them with the reference. Point out any word the model adds, replaces, or drops.
3. Open **SWIT-14** and **SWIT-15**. Show overall WER and CER, then compare models by boundary WER on the same held-out utterances.

**Definition of Done.** Meet the acceptance criteria, attach reproducible evidence, and record a commit or run reference.

**Project team.** Ansh Dixit, Fairy Tyagi, Bhoomi Chauhan, and Manas Nigam.

### Linking GitHub work to Jira

The README records the project history. Jira holds the live backlog, sprint reports, and issue status. After connecting the repository through GitHub for Atlassian, use the Jira key in branch names, commit messages, and pull request titles to link development activity to issues.

| GitHub item | Example |
| --- | --- |
| Branch | `SWIT-16-microphone-demo` |
| Commit | `SWIT-16 Add side-by-side microphone transcription` |
| Pull request | `SWIT-16 Add microphone comparison demo` |

[GitHub for Atlassian setup and issue linking](https://support.atlassian.com/jira-cloud-administration/docs/integrate-with-github/)

### Proposed follow-up sprint

- **Corpus coverage.** Target 3–5 hours of team-recorded and transcribed speech across accents. Consider Kathbath, IndicSUPERB, and Common Voice for additional coverage.
- **Training comparison.** On a Colab T4, compare the current curriculum with synthetic code-switched audio while keeping evaluation speakers fixed.
- **Demo readiness.** Compare errors by accent and CMI. Measure real-time factor as processing time divided by audio duration before exploring streaming.

## Research reference

Diwan et al. (2021). *MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages*. Interspeech 2021. The Hindi–English challenge recordings and reference transcripts support Sprint 1 corpus preparation and Sprint 4 held-out evaluation. [Read the paper](https://www.isca-archive.org/interspeech_2021/diwan21_interspeech.html)
