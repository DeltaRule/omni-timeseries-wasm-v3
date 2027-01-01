import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync, appendFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import {
  tempDir,
  writeFile,
  spawnCli,
  multiSeriesWorkflow,
  MULTI_SERIES_CSV,
} from './helpers.js';
import { main, readSettings } from '../src/cli.js';

function memoryIo(signal) {
  const io = {
    stdoutText: '',
    stderrText: '',
    signal,
    stdout: { write: (chunk) => { io.stdoutText += chunk; } },
    stderr: { write: (chunk) => { io.stderrText += chunk; } },
  };
  return io;
}

async function waitUntil(predicate, timeoutMs = 8000) {
  const started = Date.now();
  while (!predicate()) {
    if (Date.now() - started > timeoutMs) throw new Error('timed out waiting for condition');
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

function jsonLines(text) {
  return text
    .split('\n')
    .filter((line) => line.trim().startsWith('{'))
    .map((line) => JSON.parse(line));
}

function setup() {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  const input = writeFile(path.join(dir, 'data.csv'), MULTI_SERIES_CSV);
  return { dir, workflow, input };
}

test('run writes the documented output layout and JSON log lines', async () => {
  const { dir, workflow, input } = setup();
  const out = path.join(dir, 'out');
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    out,
    '--json',
  ]);
  assert.equal(result.status, 0, result.stderr);
  const logs = jsonLines(result.stdout);
  assert.ok(logs.some((entry) => entry.event === 'node_start' && entry.nodeType === 'input.timeseries'));
  assert.ok(logs.some((entry) => entry.event === 'run_complete' && entry.status === 'ok'));
  for (const port of ['n1/series.csv', 'n5/table.csv', 'n6/table.csv', 'n7/summary.json']) {
    assert.ok(existsSync(path.join(out, port)), `${port} was not written`);
  }
});

test('--port selects one port and --format all writes every format', async () => {
  const { dir, workflow, input } = setup();
  const out = path.join(dir, 'selected');
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    out,
    '--port',
    'n6:table',
    '--format',
    'all',
  ]);
  assert.equal(result.status, 0, result.stderr);
  assert.deepEqual(readdirSync(out).sort(), ['table.csv', 'table.json', 'table.tsv']);
  assert.match(readFileSync(path.join(out, 'table.tsv'), 'utf8'), /\t/);
});

test('--input name=- reads the dataset from stdin', async () => {
  const { dir, workflow } = setup();
  const out = path.join(dir, 'stdin-out');
  const result = await spawnCli(
    ['run', '--workflow', workflow, '--input', 'raw0=-', '--out', out, '--port', 'n5:table', '--json'],
    { stdin: MULTI_SERIES_CSV },
  );
  assert.equal(result.status, 0, result.stderr);
  assert.ok(existsSync(path.join(out, 'table.csv')));
});

test('stdin can only be consumed once', async () => {
  const { dir, workflow } = setup();
  const both = await spawnCli(
    ['run', '--workflow', '-', '--input', 'raw0=-', '--out', path.join(dir, 'stdin-both'), '--json'],
    { stdin: JSON.stringify(multiSeriesWorkflow()) },
  );
  assert.equal(both.status, 1);
  assert.equal(jsonLines(both.stdout).at(-1).code, 'CLI_USAGE_ERROR');

  const settingsAndInput = await spawnCli(
    ['run', '--workflow', workflow, '--settings', '-', '--input', 'raw0=-', '--json'],
    { stdin: '{}' },
  );
  assert.equal(settingsAndInput.status, 1);
  assert.equal(jsonLines(settingsAndInput.stdout).at(-1).code, 'CLI_USAGE_ERROR');
});

test('--input reads TSV written by --format tsv', async () => {
  const { dir, workflow, input } = setup();
  const tsvOut = path.join(dir, 'tsv-out');
  const first = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    tsvOut,
    '--port',
    'n1:series',
    '--format',
    'tsv',
  ]);
  assert.equal(first.status, 0, first.stderr);
  const tsv = path.join(tsvOut, 'series.tsv');
  assert.ok(existsSync(tsv));

  const out = path.join(dir, 'tsv-in');
  const second = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${tsv}`,
    '--out',
    out,
    '--port',
    'n1:series',
    '--format',
    'csv',
  ]);
  assert.equal(second.status, 0, second.stderr);
  assert.ok(existsSync(path.join(out, 'series.csv')));
});

test('validate reports schema errors with exit code 1', async () => {
  const dir = tempDir();
  const good = writeFile(path.join(dir, 'good.json'), JSON.stringify(multiSeriesWorkflow()));
  const ok = await spawnCli(['validate', '--workflow', good, '--json']);
  assert.equal(ok.status, 0);
  assert.deepEqual(JSON.parse(ok.stdout), { valid: true, errors: [] });

  const broken = multiSeriesWorkflow();
  broken.nodes[0].kind = 'does.not.exist';
  const bad = writeFile(path.join(dir, 'bad.json'), JSON.stringify(broken));
  const failed = await spawnCli(['validate', '--workflow', bad, '--json']);
  assert.equal(failed.status, 1);
  const report = JSON.parse(failed.stdout);
  assert.equal(report.valid, false);
  assert.equal(report.errors[0].code, 'UNKNOWN_NODE_TYPE');
});

test('nodes list supports --category, --search and --json', async () => {
  const all = await spawnCli(['nodes', 'list', '--json']);
  assert.equal(all.status, 0);
  const allNodes = JSON.parse(all.stdout);
  const curated = allNodes.filter((n) => n.source?.kind === 'Curated');
  const raw = allNodes.filter((n) => n.source?.kind === 'RawWasm');
  assert.equal(curated.length, 40);
  assert.equal(raw.length, 91, 'raw WASM export nodes are listed');
  assert.equal(allNodes.length, curated.length + raw.length);
  const filtered = await spawnCli(['nodes', 'list', '--category', 'Transform', '--search', 'rolling', '--json']);
  assert.deepEqual(
    JSON.parse(filtered.stdout).map((item) => item.name),
    ['transform.rolling_lag', 'transform.rolling_mean'],
  );
  const human = await spawnCli(['nodes', 'list', '--search', 'autoregressive']);
  assert.equal(human.status, 0);
  assert.match(human.stdout, /model\.ar/);
});

test('exit codes: usage 1, missing input 3, missing input file 3', async () => {
  const usage = await spawnCli(['run', '--nope', 'x']);
  assert.equal(usage.status, 1);
  assert.match(usage.stderr, /CLI_USAGE_ERROR/);

  const { workflow } = setup();
  const missing = await spawnCli(['run', '--workflow', workflow, '--json']);
  assert.equal(missing.status, 3);
  const lines = jsonLines(missing.stdout);
  assert.equal(lines.at(-1).code, 'INPUT_NOT_FOUND');

  const missingFile = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    'raw0=/definitely/not/here.csv',
    '--json',
  ]);
  assert.equal(missingFile.status, 3);
});

test('a runtime node failure exits 2', async () => {
  const dir = tempDir();
  const workflow = writeFile(
    path.join(dir, 'workflow.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      nodes: [{ id: 'n0', kind: 'transform.difference', params: { order: 1 }, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  const result = await spawnCli(['run', '--workflow', workflow, '--json']);
  assert.equal(result.status, 2);
  const logs = jsonLines(result.stdout);
  assert.ok(logs.some((entry) => entry.code === 'NODE_EXECUTION_FAILED'));
  // The engine's internal NODE_FAILED spelling never leaks into the
  // documented JSON log contract.
  assert.ok(logs.every((entry) => entry.code !== 'NODE_FAILED'), JSON.stringify(logs));
});

test('--workflow is required and reported as a usage error', async () => {
  for (const command of ['run', 'validate', 'watch']) {
    const result = await spawnCli([command, '--json']);
    assert.equal(result.status, 1, `${command} should exit 1`);
    const lines = jsonLines(result.stdout);
    assert.equal(lines.at(-1).code, 'CLI_USAGE_ERROR', `${command} should report CLI_USAGE_ERROR`);
  }
});

test('usage errors inside run keep CLI_USAGE_ERROR and exit 1', async () => {
  const { dir, workflow, input } = setup();
  const badFormat = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    path.join(dir, 'never'),
    '--format',
    'xml',
    '--json',
  ]);
  assert.equal(badFormat.status, 1);
  assert.equal(jsonLines(badFormat.stdout).at(-1).code, 'CLI_USAGE_ERROR');
  assert.equal(existsSync(path.join(dir, 'never')), false);

  const badInput = await spawnCli(['run', '--workflow', workflow, '--input', 'broken', '--json']);
  assert.equal(badInput.status, 1);
  assert.equal(jsonLines(badInput.stdout).at(-1).code, 'CLI_USAGE_ERROR');
});

test('--settings is loaded and invalid or missing settings report their codes', async () => {
  const { dir, workflow, input } = setup();
  const settings = writeFile(
    path.join(dir, 'settings.json'),
    JSON.stringify({ backend: 'inline', max_workers: 1 }),
  );
  const ok = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    path.join(dir, 'settings-out'),
    '--settings',
    settings,
    '--json',
  ]);
  assert.equal(ok.status, 0, ok.stderr);

  const broken = writeFile(path.join(dir, 'broken.json'), '{');
  const badJson = await spawnCli(['run', '--workflow', workflow, '--settings', broken, '--json']);
  assert.equal(badJson.status, 1);
  assert.equal(jsonLines(badJson.stdout).at(-1).code, 'CLI_USAGE_ERROR');

  const missing = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--settings',
    path.join(dir, 'absent.json'),
    '--json',
  ]);
  assert.equal(missing.status, 3);
  assert.equal(jsonLines(missing.stdout).at(-1).code, 'INPUT_NOT_FOUND');

  // A misspelled setting is rejected instead of silently ignored.
  const unknown = writeFile(path.join(dir, 'unknown-setting.json'), JSON.stringify({ max_worker: 1 }));
  const rejected = await spawnCli(['run', '--workflow', workflow, '--settings', unknown, '--json']);
  assert.equal(rejected.status, 1);
  assert.match(jsonLines(rejected.stdout).at(-1).message, /unknown setting max_worker/);
});

test('--settings keeps u64 seeds exact instead of rounding through JSON.parse', async () => {
  const { dir, workflow, input } = setup();
  const settings = writeFile(
    path.join(dir, 'u64-settings.json'),
    '{"seed":18446744073709551615,"backend":"inline"}',
  );
  assert.equal(readSettings(settings).seed, 2n ** 64n - 1n);
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    path.join(dir, 'u64-out'),
    '--settings',
    settings,
    '--port',
    'n5:table',
  ]);
  assert.equal(result.status, 0, result.stderr);
});

test('--settings work_budget is enforced with exit code 2', async () => {
  const { dir, workflow, input } = setup();
  const tight = writeFile(path.join(dir, 'budget-tight.json'), JSON.stringify({ backend: 'inline', work_budget: 1 }));
  const failed = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    path.join(dir, 'budget-out'),
    '--settings',
    tight,
    '--json',
  ]);
  assert.equal(failed.status, 2, failed.stderr);
  assert.equal(jsonLines(failed.stdout).at(-1).code, 'NODE_EXECUTION_FAILED');

  const loose = writeFile(path.join(dir, 'budget-loose.json'), JSON.stringify({ backend: 'inline', work_budget: 100 }));
  const ok = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    path.join(dir, 'budget-ok-out'),
    '--settings',
    loose,
    '--port',
    'n5:table',
  ]);
  assert.equal(ok.status, 0, ok.stderr);
});

test('--format csv/tsv/json and a bare --port name select the documented files', async () => {
  const { dir, workflow, input } = setup();
  for (const format of ['csv', 'tsv', 'json']) {
    const out = path.join(dir, `format-${format}`);
    const result = await spawnCli([
      'run',
      '--workflow',
      workflow,
      '--input',
      `raw0=${input}`,
      '--out',
      out,
      '--port',
      'n5:table',
      '--format',
      format,
    ]);
    assert.equal(result.status, 0, result.stderr);
    assert.deepEqual(readdirSync(out), [`table.${format}`]);
  }
  const selected = path.join(dir, 'bare-port');
  const bare = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${input}`,
    '--out',
    selected,
    '--port',
    'summary',
  ]);
  assert.equal(bare.status, 0, bare.stderr);
  assert.deepEqual(readdirSync(selected), ['summary.json']);
});

test('--out defaults to omni-out in the working directory and --workflow - reads stdin', async () => {
  const { dir, workflow, input } = setup();
  const defaults = await spawnCli(['run', '--workflow', workflow, '--input', `raw0=${input}`], {
    cwd: dir,
  });
  assert.equal(defaults.status, 0, defaults.stderr);
  assert.ok(existsSync(path.join(dir, 'omni-out', 'n1', 'series.csv')));

  const out = path.join(dir, 'stdin-workflow');
  const piped = await spawnCli(
    ['run', '--workflow', '-', '--input', `raw0=${input}`, '--out', out, '--port', 'n5:table'],
    { stdin: readFileSync(workflow) },
  );
  assert.equal(piped.status, 0, piped.stderr);
  assert.ok(existsSync(path.join(out, 'table.csv')));
});

test('--help, human validate output and an empty nodes search behave', async () => {
  const help = await spawnCli(['--help']);
  assert.equal(help.status, 0);
  assert.match(help.stdout, /omni-timeseries-workflow <command>/);

  const commandHelp = await spawnCli(['run', '--help']);
  assert.equal(commandHelp.status, 0);
  assert.match(commandHelp.stdout, /Commands:/);

  const { workflow } = setup();
  const human = await spawnCli(['validate', '--workflow', workflow]);
  assert.equal(human.status, 0);
  assert.equal(human.stdout.trim(), 'workflow is valid');

  const empty = await spawnCli(['nodes', 'list', '--search', 'definitely-no-such-node']);
  assert.equal(empty.status, 0);
  assert.equal(empty.stdout.trim(), 'no nodes matched');
});

test('output paths cannot escape --out through a dot-dot node id', async () => {
  const dir = tempDir();
  const out = path.join(dir, 'out');
  const workflow = writeFile(
    path.join(dir, 'workflow.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      id: 'wf_paths',
      nodes: [{ id: '..', kind: 'meta.constant', params: { value: 1 }, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  const result = await spawnCli(['run', '--workflow', workflow, '--out', out, '--json']);
  assert.equal(result.status, 0, result.stderr);
  assert.ok(existsSync(path.join(out, '%2E%2E', 'value.json')));
  assert.equal(existsSync(path.join(dir, 'value.json')), false);
});

test('a closed stdout is not a crash', async () => {
  const io = memoryIo();
  io.stdout = {
    write() {
      const error = new Error('broken pipe');
      error.code = 'EPIPE';
      throw error;
    },
  };
  assert.equal(await main(['nodes', 'list'], io), 0);
});

test('watch fails fast for missing or invalid workflows', async () => {
  const dir = tempDir();
  const missing = memoryIo();
  assert.equal(await main(['watch', '--workflow', path.join(dir, 'absent.json'), '--json'], missing), 3);
  assert.match(missing.stdoutText, /INPUT_NOT_FOUND/);

  const invalidFile = writeFile(path.join(dir, 'invalid.json'), '{');
  const invalid = memoryIo();
  assert.equal(await main(['watch', '--workflow', invalidFile, '--json'], invalid), 1);

  const badDebounce = memoryIo();
  assert.equal(
    await main(['watch', '--workflow', invalidFile, '--debounce', 'nope', '--json'], badDebounce),
    1,
  );
  assert.match(badDebounce.stdoutText, /CLI_USAGE_ERROR/);
});

test('watch rejects malformed --debounce values before numeric coercion', async () => {
  const { workflow } = setup();
  for (const value of ['', '  ', 'nope', '1e3', '10.5', '-1', '0x10']) {
    const io = memoryIo();
    assert.equal(
      await main(['watch', '--workflow', workflow, '--debounce', value, '--json'], io),
      1,
      `--debounce ${JSON.stringify(value)}`,
    );
    assert.match(io.stdoutText, /CLI_USAGE_ERROR/);
  }
  // Zero is a valid non-negative integer; an already-aborted signal means
  // the watch exits immediately without waiting for changes.
  const controller = new AbortController();
  controller.abort();
  assert.equal(
    await main(['watch', '--workflow', workflow, '--debounce', '0', '--json'], memoryIo(controller.signal)),
    0,
  );
});

test('watch rejects stdin inputs and settings because reruns would see EOF', async () => {
  const { workflow } = setup();
  const stdinInput = memoryIo();
  assert.equal(await main(['watch', '--workflow', workflow, '--input', 'raw0=-', '--json'], stdinInput), 1);
  assert.match(stdinInput.stdoutText, /CLI_USAGE_ERROR/);
  assert.match(stdinInput.stdoutText, /stdin/);

  const stdinSettings = memoryIo();
  assert.equal(await main(['watch', '--workflow', workflow, '--settings', '-', '--json'], stdinSettings), 1);
  assert.match(stdinSettings.stdoutText, /CLI_USAGE_ERROR/);
});

test('watch returns the documented exit code when the initial run fails', { timeout: 15000 }, async () => {
  const { dir, workflow } = setup();
  // A missing input file is an I/O failure (3), not an endless watch.
  const missingInput = memoryIo();
  assert.equal(
    await main(['watch', '--workflow', workflow, '--input', 'raw0=/definitely/not/here.csv', '--json'], missingInput),
    3,
  );
  assert.match(missingInput.stdoutText, /INPUT_NOT_FOUND/);

  // A node that fails at runtime is a runtime failure (2).
  const runtimeWorkflow = writeFile(
    path.join(dir, 'runtime.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      nodes: [{ id: 'n0', kind: 'transform.difference', params: { order: 1 }, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  const runtime = memoryIo();
  assert.equal(await main(['watch', '--workflow', runtimeWorkflow, '--json'], runtime), 2);
  assert.match(runtime.stdoutText, /NODE_EXECUTION_FAILED/);
});

test('watch reruns after a debounced workflow change', { timeout: 15000 }, async () => {
  const { dir, workflow, input } = setup();
  const out = path.join(dir, 'watch-out');
  const controller = new AbortController();
  const io = memoryIo(controller.signal);
  const runComplete = () => (io.stdoutText.match(/"event":"run_complete"/g) ?? []).length;
  const pending = main(
    ['watch', '--workflow', workflow, '--input', `raw0=${input}`, '--out', out, '--debounce', '50', '--json'],
    io,
  );
  await waitUntil(() => runComplete() >= 1);
  appendFileSync(workflow, '\n');
  await waitUntil(() => runComplete() >= 2);
  controller.abort();
  assert.equal(await pending, 0);
  assert.ok(existsSync(path.join(out, 'n1', 'series.csv')));
});

test('watch watches --settings and uses its debounce', { timeout: 15000 }, async () => {
  const { dir, workflow, input } = setup();
  const out = path.join(dir, 'watch-settings-out');
  const settings = writeFile(
    path.join(dir, 'watch-settings.json'),
    JSON.stringify({ backend: 'inline', debounce_ms: 50 }),
  );
  const controller = new AbortController();
  const io = memoryIo(controller.signal);
  const runComplete = () => (io.stdoutText.match(/"event":"run_complete"/g) ?? []).length;
  // No --debounce: the 50 ms default comes from the settings file.
  const pending = main(
    ['watch', '--workflow', workflow, '--input', `raw0=${input}`, '--out', out, '--settings', settings, '--json'],
    io,
  );
  await waitUntil(() => runComplete() >= 1);
  appendFileSync(settings, '\n');
  await waitUntil(() => runComplete() >= 2);
  controller.abort();
  assert.equal(await pending, 0);
  assert.ok(existsSync(path.join(out, 'n1', 'series.csv')));
});

test('a malformed --input file reports INPUT_PARSE_ERROR with exit code 1', async () => {
  const { dir, workflow } = setup();
  const broken = writeFile(
    path.join(dir, 'broken.csv'),
    'timestamp,series_id,value\n0,alpha\n',
  );
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${broken}`,
    '--json',
  ]);
  assert.equal(result.status, 1, result.stderr);
  const logs = jsonLines(result.stdout);
  assert.ok(
    logs.some((entry) => entry.code === 'INPUT_PARSE_ERROR'),
    result.stdout,
  );
});

test('a malformed raw JSON input also exits 1 with INPUT_PARSE_ERROR', async () => {
  const dir = tempDir();
  const workflow = writeFile(
    path.join(dir, 'raw.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      id: 'wf_raw_bad',
      nodes: [{ id: 'r0', kind: 'input.raw', params: { reference: 'raw0' }, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  const broken = writeFile(path.join(dir, 'broken.json'), '{not json');
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${broken}`,
    '--json',
  ]);
  assert.equal(result.status, 1, result.stderr);
  assert.ok(
    jsonLines(result.stdout).some((entry) => entry.code === 'INPUT_PARSE_ERROR'),
    result.stdout,
  );
});

test('a malformed dataset JSON input exits 1 with INPUT_PARSE_ERROR, not WORKFLOW_INVALID', async () => {
  const dir = tempDir();
  const workflow = writeFile(
    path.join(dir, 'dataset.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      id: 'wf_dataset_bad',
      nodes: [{ id: 'd0', kind: 'input.dataset', params: {}, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  // The shared core rejects the unknown metadata field with INVALID_SCHEMA;
  // the input node must report it as an input problem.
  const malformed = writeFile(
    path.join(dir, 'malformed-dataset.json'),
    JSON.stringify({
      dataset: { timezone: null, frequency: null, source: null, labels: {}, bogus: 1 },
      series: [],
    }),
  );
  const result = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${malformed}`,
    '--out',
    path.join(dir, 'out'),
    '--json',
  ]);
  assert.equal(result.status, 1, result.stderr);
  const logs = jsonLines(result.stdout);
  assert.ok(logs.some((entry) => entry.code === 'INPUT_PARSE_ERROR'), result.stdout);
  assert.ok(logs.every((entry) => entry.code !== 'WORKFLOW_INVALID'), result.stdout);
});

test('--port prefers an exact node id containing a colon over the node:port split', async () => {
  const dir = tempDir();
  const workflow = writeFile(
    path.join(dir, 'colon.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      id: 'wf_colon',
      nodes: [{ id: 'a:b', kind: 'meta.constant', params: { value: 7 }, position: null }],
      edges: [],
      outputs: [],
    }),
  );
  const exact = path.join(dir, 'exact');
  const byId = await spawnCli(['run', '--workflow', workflow, '--out', exact, '--port', 'a:b', '--json']);
  assert.equal(byId.status, 0, byId.stderr);
  assert.deepEqual(readdirSync(exact), ['value.json']);
  // The explicit node:port form still works for the same node.
  const split = path.join(dir, 'split');
  const bySelector = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--out',
    split,
    '--port',
    'a:b:value',
    '--json',
  ]);
  assert.equal(bySelector.status, 0, bySelector.stderr);
  assert.deepEqual(readdirSync(split), ['value.json']);
});

test('output path segments are encoded for Windows-unsafe ids', async () => {
  const dir = tempDir();
  const out = path.join(dir, 'out');
  const workflow = writeFile(
    path.join(dir, 'segments.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      id: 'wf_segments',
      nodes: [
        { id: 'a:b', kind: 'meta.constant', params: { value: 1 }, position: null },
        { id: 'CON', kind: 'meta.constant', params: { value: 2 }, position: null },
        { id: 'dot.', kind: 'meta.constant', params: { value: 3 }, position: null },
      ],
      edges: [],
      outputs: [],
    }),
  );
  const result = await spawnCli(['run', '--workflow', workflow, '--out', out, '--json']);
  assert.equal(result.status, 0, result.stderr);
  // ':' is invalid on Windows, CON is a device name and a trailing dot is
  // stripped there; all three are percent-encoded deterministically.
  assert.deepEqual(readdirSync(out).sort(), ['%43ON', 'a%3Ab', 'dot%2E']);
  for (const segment of ['%43ON', 'a%3Ab', 'dot%2E']) {
    assert.ok(existsSync(path.join(out, segment, 'value.json')), segment);
  }
});

test('invalid UTF-8 in workflow, settings or input is rejected', async () => {
  const { dir, workflow } = setup();
  const badWorkflow = path.join(dir, 'bad-utf8-workflow.json');
  writeFileSync(
    badWorkflow,
    Buffer.concat([Buffer.from('{"schema_version":1,"id":"wf_'), Buffer.from([0xff]), Buffer.from('"}')]),
  );
  const invalidWorkflow = await spawnCli(['validate', '--workflow', badWorkflow, '--json']);
  assert.equal(invalidWorkflow.status, 1);
  const report = JSON.parse(invalidWorkflow.stdout);
  assert.equal(report.valid, false);
  assert.match(report.errors[0].message, /not valid UTF-8/);

  const badSettings = path.join(dir, 'bad-utf8-settings.json');
  writeFileSync(badSettings, Buffer.from([0x7b, 0xff, 0x7d]));
  const invalidSettings = await spawnCli(['run', '--workflow', workflow, '--settings', badSettings, '--json']);
  assert.equal(invalidSettings.status, 1);
  assert.equal(jsonLines(invalidSettings.stdout).at(-1).code, 'CLI_USAGE_ERROR');

  const badInput = path.join(dir, 'bad-utf8-input.csv');
  writeFileSync(
    badInput,
    Buffer.from([...Buffer.from('timestamp,value\n0,'), 0xff, 0x0a]),
  );
  const invalidInput = await spawnCli([
    'run',
    '--workflow',
    workflow,
    '--input',
    `raw0=${badInput}`,
    '--out',
    path.join(dir, 'bad-input-out'),
    '--json',
  ]);
  assert.equal(invalidInput.status, 1, invalidInput.stderr);
  assert.ok(
    jsonLines(invalidInput.stdout).some((entry) => entry.code === 'INPUT_PARSE_ERROR'),
    invalidInput.stdout,
  );
});

test('watch reports the same documented error codes as run', { timeout: 15000 }, async () => {
  const { dir, workflow } = setup();
  const broken = writeFile(
    path.join(dir, 'broken-workflow.json'),
    JSON.stringify({
      ...multiSeriesWorkflow(),
      nodes: [{ id: 'n0', kind: 'does.not.exist', params: {}, position: null }],
      edges: [],
    }),
  );
  const invalidIo = memoryIo();
  assert.equal(await main(['watch', '--workflow', broken, '--json'], invalidIo), 1);
  assert.match(invalidIo.stdoutText, /WORKFLOW_INVALID/);
  assert.doesNotMatch(invalidIo.stdoutText, /UNKNOWN_NODE_TYPE/);

  const badInput = writeFile(path.join(dir, 'bad.csv'), 'timestamp,series_id,value\n0,alpha\n');
  const parseIo = memoryIo();
  assert.equal(
    await main(['watch', '--workflow', workflow, '--input', `raw0=${badInput}`, '--json'], parseIo),
    1,
  );
  assert.match(parseIo.stdoutText, /INPUT_PARSE_ERROR/);
});

test('output sink values are written to <out>/<nodeId>/value.json', async () => {
  const dir = tempDir();
  const workflow = writeFile(
    path.join(dir, 'sink.json'),
    JSON.stringify({
      schema_version: 1,
      id: 'wf_sink',
      name: 'sink',
      seed: 0,
      created_at_ms: 0,
      nodes: [
        { id: 'c0', kind: 'meta.constant', params: { value: { answer: 42 } }, position: null },
        { id: 'o0', kind: 'output.download', params: { filename: 'out.json' }, position: null },
      ],
      edges: [{ id: 'e0', from: { node: 'c0', port: 'value' }, to: { node: 'o0', port: 'json' } }],
      outputs: [],
      raw_input: null,
      metadata: {},
    }),
  );
  const out = path.join(dir, 'out');
  const result = await spawnCli(['run', '--workflow', workflow, '--out', out, '--json']);
  assert.equal(result.status, 0, result.stderr);
  // Download node writes a download envelope (format/json, includes content).
  const files = readdirSync(path.join(out, 'o0')).sort();
  // Must not double-write the same download as both a named sink file and a
  // generic port output (e.g. download.json).
  assert.deepEqual(files, ['out.json']);
  const file = path.join(out, 'o0', 'out.json');
  const written = JSON.parse(readFileSync(file, 'utf8'));
  // Either legacy raw value or download envelope with the content.
  if (written && written.kind === 'Download') {
    assert.equal(written.format, 'json');
    assert.equal(written.fileName, 'out.json');
    assert.match(written.content, /"answer"\s*:\s*42/);
  } else {
    assert.deepEqual(written, { answer: 42 });
  }
  const logs = jsonLines(result.stdout);
  assert.ok(logs.some((entry) => entry.event === 'run_result' && entry.outputs.length >= 0));
});
