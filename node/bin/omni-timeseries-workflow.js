#!/usr/bin/env node
// Thin executable wrapper: the CLI is importable and testable via
// src/cli.js; this file only wires process streams and the exit code.

import { main } from '../src/cli.js';

process.exitCode = await main(process.argv.slice(2));
