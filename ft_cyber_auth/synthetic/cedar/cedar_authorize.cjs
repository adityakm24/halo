// The Cedar engine behind `ft_cyber_auth.synthetic.cedar.oracle`: the only thing that labels a Cedar task.
//
//   node cedar_authorize.cjs <path to the @cedar-policy/cedar-wasm package>
//
// Reads one JSON object per line on stdin:
//   {"id": <any>, "policies": {"policy0": "<cedar text>"}, "entities": [...], "requests": [...]}
// Writes one JSON object per line on stdout, in the same order:
//   {"id": <any>, "ok": true, "results": [{"request", "decision", "determining", "errors"}]}
//   {"id": <any>, "ok": false, "error": "<message>"}
//
// `determining` is the engine's own `diagnostics.reason` and `errors` the policy ids in
// `diagnostics.errors`, each sorted lexicographically, which is what the task asks for. No
// schema is passed, because the task states that none is applied.

'use strict';

const path = require('path');
const readline = require('readline');

const packageRoot = process.argv[2];
if (!packageRoot) {
  process.stderr.write('usage: node cedar_authorize.cjs <path to @cedar-policy/cedar-wasm>\n');
  process.exit(2);
}

let cedar;
try {
  cedar = require(path.join(packageRoot, 'nodejs', 'cedar_wasm.js'));
} catch (error) {
  process.stderr.write(`cannot load cedar-wasm from ${packageRoot}: ${error.message}\n`);
  process.exit(2);
}

function authorize(policies, entities, request) {
  const { request: label, ...env } = request;
  const answer = cedar.isAuthorized({
    principal: env.principal,
    action: env.action,
    resource: env.resource,
    context: env.context === undefined ? {} : env.context,
    policies: { staticPolicies: policies },
    entities: entities,
  });
  if (answer.type !== 'success') {
    const detail = (answer.errors || []).map((item) => item.message || JSON.stringify(item)).join('; ');
    throw new Error(`the engine refused the call: ${detail}`);
  }
  const diagnostics = answer.response.diagnostics;
  const errored = [...new Set((diagnostics.errors || []).map((item) => item.policyId))];
  return {
    request: label,
    decision: answer.response.decision,
    determining: [...diagnostics.reason].sort(),
    errors: errored.sort(),
  };
}

const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
lines.on('line', (line) => {
  if (!line.trim()) return;
  let call;
  try {
    call = JSON.parse(line);
  } catch (error) {
    process.stdout.write(JSON.stringify({ id: null, ok: false, error: `unparseable call: ${error.message}` }) + '\n');
    return;
  }
  try {
    const results = call.requests.map((request) => authorize(call.policies, call.entities, request));
    process.stdout.write(JSON.stringify({ id: call.id, ok: true, results }) + '\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({ id: call.id, ok: false, error: error.message }) + '\n');
  }
});
