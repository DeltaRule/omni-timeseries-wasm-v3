#!/usr/bin/env node
// Thin executable wrapper: the CLI is importable and testable via
// src/cli.js; this file only wires process streams and the exit code.

import { main } from '../src/cli.js';

// A closed pipe (`omni-timeseries-workflow nodes list | head`) emits an
// asynchronous EPIPE on the stream; treat it as the end of output
// instead of an unhandled error.
const endOnEpipe = (error) => {
  if (error?.code === 'EPIPE') process.exit(0);
  throw error;
};
process.stdout.on('error', endOnEpipe);
process.stderr.on('error', endOnEpipe);

process.exitCode = await main(process.argv.slice(2));
