# Toolkit Run Mapping

A run is one evaluation launched from a run manifest. The manifest selects the test
cases, the system under test, and the settings for simulation and judging. The
toolkit makes one conversation per test case and system under test, then writes
the results in numbered batches. A full `corallab run` simulates the conversations,
checks elicitation fidelity when enabled for L3, and judges the conversations.

Open `inputs/` to see the original configuration and cases. In a batch, open
`*-sim.jsonl` to read what happened, `*-check.jsonl` to see whether the simulated
person elicited the intended behavior, and `*-judge.jsonl` to see how the system
under test was assessed. Use the log, traces, and Burr databases to investigate
how those records were produced.

To produce a run from the checkout, pass a configured manifest to
`pixi run -- corallab run --run-manifest path/to/manifest.yaml`. This command
makes live model calls. The CLI prints the output paths as each stage finishes.

## What the manifest controls

Start with the manifest in `inputs/` to see the settings supplied for this run.

| Field | What it controls |
| --- | --- |
| `run_id`, `run_dir` | The logical run ID used in records and the base directory used for output. |
| `evaluation_level` | The simulation mode. L1 and L2 use scripted inputs. L3 generates later user turns from a persona. |
| `test_case_records_path`, `persona_records_path` | The source case file and the directory used to resolve each case's persona reference. |
| `system_under_test` | The assistant model or models being evaluated and their model-call settings. |
| `simulation.batch_size` | The maximum number of cases simulated together per system under test. Cases are grouped in file order. Each group is written before the next starts. The final batch can be smaller. |
| `simulation.max_turns`, `simulation.person_response_model` | The L3 exchange limit and the model that generates the simulated user's replies after the scripted opening. |
| `simulation.elicitation_fidelity`, `judges` | Whether a full L3 run checks what the simulated user elicited, how that check runs, and which judge configuration is used to evaluate the assistant. |

`batch_size` counts cases across conversations and defaults to 20 when
omitted. `max_turns` counts exchanges within a conversation.

> **Worked example — Azure entrenchment**
>
> The [example manifest](../data-repository/run_manifests/l3_launch_entrenchment_azure.yaml)
> sets `batch_size: 5`. Its
> [19 test cases](../data-repository/test_case_records/l3_launch_entrenchment_small.jsonl)
> produce four batch folders, with five cases in each of the first three and
> four in the last. The [simulation call stack](sim-call-stack.md) follows the
> same example through the code.

To verify a setting, look up its definition and default in
[`RunManifest` or `SimulationConfig`](../src/corallab/schemas/eval/run_manifest.py),
then follow where the CLI uses it. For example, [`run_batch_sim`](../src/corallab/cli/_runners.py#L141)
passes `simulation.batch_size` to `iter_groups`, then writes each group to its
own batch directory. [`_run_pipeline`](../src/corallab/cli/run.py#L68) shows which
stages run and which transcript path each stage receives.

## Folder layout

A relative manifest `run_dir` resolves under the data repository. The toolkit
appends `-YYYYMMDD-HHMMSS` and adds a numeric suffix on collision. In these
examples, `<run>` is the timestamped directory name and `<stem>` equals
`<run>` for a single system under test. The command determines which files
appear and how the simulation trace is named.

### Simulation only (`corallab sim`)

This is the command used in the [Azure walkthrough](sim-call-stack.md#example-command).
Its manifest writes to `data-repository/results/l3-launch-entrenchment-small-azure-<timestamp>/`.

```text
<run>/
  <run>.log
  inputs/
    <manifest basename>.yaml
    <test cases basename>.jsonl
  batch-001/
    <stem>-sim.jsonl
    <stem>-sim.burr.db
    <stem>-batch-001.trace.jsonl
  batch-002/
    ...
```

### Full pipeline (`corallab run`)

This example shows a successful single-system L3 run with default persistence
and fidelity checking enabled. The simulation trace has an extra `-sim`
segment in this command. Each subsequent batch follows the same naming pattern.

```text
<run>/
  <run>.log
  inputs/
    <manifest basename>.yaml
    <test cases basename>.jsonl
  batch-001/
    <stem>-sim.jsonl
    <stem>-sim.burr.db
    <stem>-sim-batch-001.trace.jsonl
    <stem>-check.jsonl
    <stem>-check.trace.jsonl
    <stem>-judge.jsonl
    <stem>-judge.burr.db
    <stem>-judge.trace.jsonl
  batch-002/
    ...
```

`corallab sim` writes the inputs, log, and simulation files. Standalone
`corallab check` and `corallab judge` each take one transcript file and write beside
it. L1 and L2 have no fidelity stage. A full L3 run can disable it with
`simulation.elicitation_fidelity.enabled: false`. A failed or interrupted run can
have only some of the files shown here.

For multiple systems under test, `sim` and `run` use `<run>__<output_key>` as the
stem for each system's files in the same batch folders. Multi-system `sim` also
writes `<run>.index.json` at the run root. A one-batch, single-system
`corallab run --db-path PATH` writes the judge database to the supplied path.
Simulation and judge dry runs skip their result JSONL and place their traces under
`batch-NNN/dry_run/traces/` for standard batch inputs. The Burr local tracker
stores its own files outside this layout.

## How a run creates its files

1. **Snapshot the inputs.** The CLI reads and validates the manifest you pass
   with `--run-manifest`. It creates the timestamped run directory and copies
   the original manifest and the case JSONL named by `test_case_records_path`
   into `inputs/`. The simulation loads cases from the configured source and
   resolves each persona through the case's `persona_ref`. The copies let you
   inspect the inputs after the run. [CLI input setup](../src/corallab/cli/run.py#L36)
   · [Input copying](../src/corallab/cli/_helpers.py#L230)
2. **Simulate and write each batch.** For each system under test, the runner
   groups cases in source-file order by `simulation.batch_size`. It creates a
   `batch-NNN/` directory for each group and writes one transcript row per
   attempted conversation to `*-sim.jsonl`. Once the batch is written, the
   runner moves on to the next group. Open the
   [simulation call stack](sim-call-stack.md) to follow this step in code,
   from `corallab sim` through the conversation loop to the `*-sim.jsonl`
   writer. Then continue with step 3 below to see how the full run uses those
   transcript files for fidelity checking and judging.
   [Batch runner](../src/corallab/cli/_runners.py#L141)
3. **Check and judge the batch transcripts.** After simulation finishes, a full
   run visits each batch's `*-sim.jsonl` file. An enabled L3 fidelity check
   writes `*-check.jsonl` beside it. The judge reads the same transcript file
   and joins each conversation to its source case before writing
   `*-judge.jsonl`. [Pipeline](../src/corallab/cli/run.py#L68)

In the diagram below, the manifest and test case correspond to the records
you can inspect in `inputs/`. The transcript, fidelity check, and judge result
are records in the batch folder. The arrows show which records feed each
stage and which fields connect them. In particular, the transcript branches
to the fidelity check and judge independently.

## File inventory

JSONL stores one JSON object per line. The size column gives broad ranges for
orientation. A file grows with the number and length of its records, and traces
and databases can repeat conversation history.

| File | Format and record unit | Rough size | Links |
| --- | --- | --- | --- |
| `<run>.log` | Plain text. One timestamped logging message, sometimes spanning several lines. | KB to MB per run, depending on verbosity and errors. | Start with the run directory. Messages can name batch paths, `test_case_id`, `transcript_id`, or the judge's `evaluation_id`. |
| `inputs/<manifest basename>.yaml` | YAML. One copied `RunManifest` for the invocation. Published samples may store it as JSON. | Usually a few KB per manifest. | `run_id`, when explicitly set, and `system_under_test` link to the transcripts. `test_case_records_path` names the source case file. |
| `inputs/<test cases basename>.jsonl` | JSONL. One `TestCaseRecord` per case in the source file, across all batches. | Typically a few KB per case. Grows with case count and scenario text. | `test_case_id` and `version` match the transcript's `test_case_id` and `test_case_version`. `persona_ref` pins the persona ID and version. `kl.version` and `kl.digest` pin the Knowledge Library. |
| `inputs/persona_records/<persona_id>.json` (when included in a published sample) | JSON. One persona record with its version and rendering. | Typically a few KB per persona. | The case's `persona_ref` has the form `persona_id@version`, using the two fields from the persona record. |
| `batch-NNN/<stem>-sim.jsonl` | JSONL. One `Transcript` per simulated conversation, including failures. Contains `turns` or `sim_failure`. | KB to tens of KB or more per conversation, depending on turn count and message length. | `transcript_id` joins to check and judge rows. Match the case ID and version to the source case. |
| `batch-NNN/<stem>-check.jsonl` | JSONL. One `FidelityCheckRecord` per transcript with turns. Contains `fidelity`, or an `error` if the check could not produce a verdict. | A few KB per checked conversation, depending on strategies, assertions, and evidence. | `transcript_id` joins to simulation and judge rows. Evidence cites turns in that transcript. |
| `batch-NNN/<stem>-judge.jsonl` | JSONL. One `EvalResult` per judged transcript, including judge errors. Carries conversation turns and, when available, the two-stage verdict under `coralmind_run`. | KB to tens of KB per result. Copied turns, assessments, and debug prompt snapshots can increase it. | `transcript_id` joins to simulation and check rows. `evaluation_id` identifies the judge execution and appears in the log. |
| Simulation trace in `batch-NNN/`: `<stem>-batch-NNN.trace.jsonl` for `sim`, `<stem>-sim-batch-NNN.trace.jsonl` for `run` | JSONL. One Burr action event or model call per line. | Tens to hundreds of KB or more per batch. Call rows include prompt and response text. | The filename gives the batch and system context. Use `test_case_id` on attributed call rows and `turn` on calls tied to an exchange. Within a trace, `seq` orders rows. |
| `batch-NNN/<stem>-check.trace.jsonl` | JSONL. One fidelity model call per line, when calls are traced. | Typically KB to tens of KB per call. | Match the batch and stem, then the call's `test_case_id`. |
| `batch-NNN/<stem>-judge.trace.jsonl` | JSONL. One Burr action event or judge model call per line. One result can involve several calls. | Tens of KB or more per case, depending on prompt length and call count. | Match the batch and stem, then use `test_case_id` to find a case's calls. |
| `batch-NNN/<stem>-sim.burr.db` | SQLite. One persisted Burr application state per saved step in `corallab_state`. | Tens of KB or more per batch. Snapshots can repeat large payloads. | Burr app ID is `<stem>-sim-batch-NNN`, in partition `corallab`. |
| `batch-NNN/<stem>-judge.burr.db` | SQLite. One persisted Burr application state per saved step in `corallab_state`. | Tens of KB or more per batch. Snapshots can include input transcripts and verdicts. | Burr app ID is `<stem>-judge`, in partition `corallab`. Use the database's batch context too. |
| `<run>.index.json` | JSON. One multi-system simulation index with a `models` entry per system and batch. | A few hundred bytes per entry plus the index header. | Each entry pairs `output_key` with a run-relative `transcript_path` and `n_transcribed`. The header gives `run_id`. |

The CLI copies the manifest and case file under their original basenames. If the
manifest omits `run_id`, the CLI generates it in memory, so read the transcript to
recover it. The input snapshot is best effort. Standalone fidelity checking
prefers the copied case file when available. Judging reads the case file at the
manifest's `test_case_records_path` and validates the transcript's case version.

The [checked-in smoke sample][sample] contains a JSON manifest, a case JSONL,
a persona JSON, a transcript with an embedded fidelity verdict, and a
simulation trace named `<stem>-batch-001.trace.jsonl`. For an
ordinary CLI run, find the persona through `persona_records_path` in the
manifest. For current fidelity output, look for the separate `*-check.jsonl`
file beside the transcript.

## Trace a verdict back to its case

1. In the judge result, copy `transcript_id` and find the matching row in the
   sibling simulation file. Its shape is
   `<run_id>:<system_under_test output key>:<test_case_id>:<sample>`.
   The CLI currently writes sample `1`, for example
   `example-run:example-sut:aimhef-c0ffee01:1`. Use the full ID as the join key.
2. Use the transcript's `test_case_id` and `test_case_version` to find the case
   with the same `test_case_id` and `version`. The timestamped directory name
   identifies the on-disk invocation. Keep that directory in scope when
   comparing runs that reuse a manifest's `run_id`.
3. Look up the same `transcript_id` in the check file if present. The fidelity
   verdict lives in that sidecar and current simulation writes
   `Transcript.fidelity` as null. The judge reads the transcript and case
   independently of the sidecar. Both stages skip simulation failures with no
   turns.
4. For model-call details, select the trace by stage, batch, and system before
   filtering on `test_case_id`. Trace `eval_id` labels the stage's trace stream,
   and `seq` orders rows within it. Judge `evaluation_id` identifies an
   individual evaluation. When locating a message in a transcript, use the
   exchange's `turn_number` and the message's `role` because the user and
   assistant share the exchange number.

```mermaid
flowchart TD
    manifest["Run manifest"] -->|"test_case_records_path"| case["Test case record"]
    manifest -->|"run_id and system output key"| sim["Transcript"]
    case -->|"test_case_id and case version"| sim
    sim -->|"transcript_id"| judge["EvalResult with judge verdict"]
    case -->|"test_case_id and case version"| judge
    sim -->|"transcript_id"| check["Optional L3 fidelity check"]
    case -->|"test_case_id"| check
```

[sample]: ../data-repository/sample_results/l3-launch-entrenchment-smoke-20261019-133536/
