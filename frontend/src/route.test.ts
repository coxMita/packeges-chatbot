/**
 * Routing: plain package specs take the fast path (/api/analyze, no LLM);
 * everything else goes to the agent (/api/agent).
 *
 *   npm test      (Node's built-in runner; strips the types itself)
 */
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { route } from './route.ts'

const analyze: Array<[string, string]> = [
  ['flask', 'flask'],
  ['requests==2.31.0', 'requests==2.31.0'],
  ['requests 2.31.0', 'requests 2.31.0'],
  ['  python-dateutil  ', 'python-dateutil'],
  ['check flask', 'flask'],
  ['analyse flask==3.0.0', 'flask==3.0.0'],
  ['analyze flask', 'flask'],
  ['pip install flask', 'flask'],
  ['scan package numpy', 'numpy'],
  ['is flask safe?', 'flask'],
  ['is flaskk malicious', 'flaskk'],
  ['what about flask?', 'flask'],
  ['and urllib3?', 'urllib3'],
  ['zope.interface==5.4.0', 'zope.interface==5.4.0'],
]

const agent = [
  'compare flask and flaskk',
  'check dependencies of requests',
  'check the dependencies of requests',
  'check dependencies',
  'did 1.2 get worse than 1.1?',
  'did flask 3.0.0 get worse than 2.3.3?',
  'is requests a typosquat of something?',
  'why',
  'why not',
  'is it safe?',
  'what about this?',
  'explain',
  'what does install_net_at_toplevel mean?',
  'how old is flask and who maintains it',
  'compare',
  'versions',
  'thanks',
]

test('plain package specs take the fast path', () => {
  for (const [input, spec] of analyze) {
    assert.deepEqual(route(input), { kind: 'analyze', spec }, input)
  }
})

test('everything else goes to the agent', () => {
  for (const input of agent) {
    assert.equal(route(input).kind, 'question', input)
  }
})
